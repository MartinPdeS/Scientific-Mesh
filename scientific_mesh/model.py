"""SI tetrahedra with compact connectivity and region labels."""

import numpy as np


class TetrahedralMesh:
    """Borrow contiguous SI vertex coordinates and zero-based tetrahedra.

    Parameters
    ----------
    points : array_like, shape (N, 3)
        Real coordinates in metres.
    cells : integer array_like, shape (M, 4) or (M, 10)
        Corners first, then optional edge nodes 01, 12, 20, 03, 13, 23.
    labels : integer array_like, shape (M,), optional
        Region index per cell.
    names : sequence of str
        Name of each region, indexed from zero.
    """

    def __init__(self, *, points, cells, labels=None, names=("background",)):
        xyz = np.asarray(points)
        indices = np.asarray(cells)
        if xyz.dtype.kind not in "iuf" or xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("Expected finite real (N,3) coordinates in metres.")
        if indices.ndim != 2 or indices.shape[1] not in (4, 10) or not len(indices) or indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(xyz):
            raise ValueError("Invalid tetrahedral connectivity.")
        regions = np.zeros(len(indices), np.int32) if labels is None else np.asarray(labels)
        if regions.shape != (len(indices),) or regions.dtype.kind not in "iu" or regions.min() < 0 or regions.max() >= len(names):
            raise ValueError("Assign one valid region per element.")
        self.points = np.ascontiguousarray(xyz, dtype=float)
        self.cells = np.ascontiguousarray(indices, dtype=np.int64)
        self.labels = np.ascontiguousarray(regions, dtype=np.int32)
        self.names = tuple(names)

    def audit(self, *, threshold=0.1, batch=32768):
        """Measure corner volumes (m³), orientation and mean ratio in bounded batches.

        Negative orientation depends on the input ordering. Zero volume is
        degenerate. An equilateral tetrahedron has mean ratio one.
        """
        if not 0 <= threshold <= 1 or type(batch) is not int or batch < 1:
            raise ValueError("Expected a quality threshold in [0,1] and positive batch size.")
        volume = 0.0
        negative = degenerate = poor = 0
        minimum = 1.0
        for start in range(0, len(self.cells), batch):
            vertices = self.points[self.cells[start : start + batch, :4]]
            edges = vertices[:, 1:] - vertices[:, :1]
            signed = np.einsum("ij,ij->i", edges[:, 0], np.cross(edges[:, 1], edges[:, 2])) / 6
            squared = sum(np.sum((vertices[:, i] - vertices[:, j]) ** 2, axis=1) for i in range(4) for j in range(i))
            magnitude = abs(signed)
            quality = np.divide(12 * np.cbrt(3 * magnitude) ** 2, squared, out=np.zeros_like(signed), where=squared > 0)
            volume += float(magnitude.sum())
            negative += int((signed < 0).sum())
            degenerate += int((signed == 0).sum())
            poor += int((quality < threshold).sum())
            minimum = min(minimum, float(quality.min()))
        return dict(volume_m3=volume, minimum_ratio=minimum, poor=poor, negative=negative, degenerate=degenerate, bytes=self.points.nbytes + self.cells.nbytes + self.labels.nbytes)

    def mark(self, *, residual, adjoint, fraction=0.5):
        """Mark cells covering a fraction of absolute local dual-weighted indicators.

        Both inputs are cell vectors of length M. Supply the residual and
        an independent adjoint error estimate, not the primal solution.
        The returned indices are ordered by decreasing contribution.
        """
        if not 0 < fraction <= 1 or any(np.shape(field) != (len(self.cells),) for field in (residual, adjoint)):
            raise ValueError("Expected one residual and adjoint weight per cell and a fraction in (0,1].")
        weights = np.abs(np.asarray(residual, dtype=complex) * np.asarray(adjoint, dtype=complex))
        if not np.all(np.isfinite(weights)):
            raise ValueError("Expected finite indicators.")
        order = np.argsort(-weights, kind="stable")
        cumulative = np.cumsum(weights[order])
        return order[: np.searchsorted(cumulative, fraction * cumulative[-1]) + 1] if cumulative[-1] else order[:0]

    @classmethod
    def from_gmsh(cls, *, model, scale=1.0):
        """Snapshot a linear or quadratic Gmsh model in metres per model unit."""
        if not 0 < scale < np.inf:
            raise ValueError("Expected positive scale")
        tags, coordinates, _ = model.mesh.getNodes()
        names = ["background"]
        groups = {}
        blocks = []
        labels = []
        for _, volume in model.getEntities(3):
            kinds, _, nodes = model.mesh.getElements(3, volume)
            memberships = model.getPhysicalGroupsForEntity(3, volume)
            if len(memberships) > 1:
                raise ValueError("Ambiguous material groups")
            label = 0
            if len(memberships):
                group = int(memberships[0])
                if group not in groups:
                    groups[group] = len(names)
                    names.append(model.getPhysicalName(3, group) or f"volume_{group}")
                label = groups[group]
            for kind, block in zip(kinds, nodes):
                if kind not in (4, 11):
                    raise ValueError("Expected linear or quadratic Gmsh tetrahedra")
                width = 4 if kind == 4 else 10
                if blocks and blocks[0].shape[1] != width:
                    raise ValueError("Mixed tetrahedron orders are unsupported")
                blocks.append(np.asarray(block).reshape(-1, width))
                labels.append(np.full(len(block) // width, label, dtype=np.int32))
        if not blocks:
            raise ValueError("No tetrahedra in Gmsh model")
        connectivity = np.concatenate(blocks)
        used, inverse = np.unique(connectivity, return_inverse=True)
        order = np.argsort(tags)
        selected = order[np.searchsorted(np.asarray(tags)[order], used)]
        points = np.asarray(coordinates).reshape(-1, 3)[selected] * scale
        cells = inverse.reshape(connectivity.shape)
        if cells.shape[1] == 10:
            cells[:, [8, 9]] = cells[:, [9, 8]]
        return cls(points=points, cells=cells, labels=np.concatenate(labels), names=names)
