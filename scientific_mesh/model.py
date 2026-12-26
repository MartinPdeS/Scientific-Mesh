"""SI tetrahedra with compact connectivity and region labels."""

from itertools import combinations, combinations_with_replacement, permutations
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

    def topology(self):
        """Check tetrahedral connectivity and shared interfaces before assembly.

        Returns
        -------
        dict
            Face and cell counts, plus consistency of quadratic edge nodes.
            Uses a sorted face table with four rows per cell. Coincident
            surfaces with independent node IDs and geometric foldovers
            require separate geometric checks.
        """
        corners = self.cells[:, :4]
        repeats = np.any(np.diff(np.sort(self.cells, axis=1), axis=1) == 0, axis=1)
        duplicates = len(corners) - len(np.unique(np.sort(corners, axis=1), axis=0))
        faces = np.sort(corners[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3), axis=1)
        order = np.lexsort(faces.T)
        starts = np.r_[0, np.flatnonzero(np.any(np.diff(faces[order], axis=0), axis=1)) + 1]
        counts = np.diff(np.r_[starts, len(order)])
        paired = starts[counts == 2]
        first, second = order[paired], order[paired + 1]
        interfaces = np.count_nonzero(self.labels[first // 4] != self.labels[second // 4])
        # Opposite corners must lie on different sides even if local node
        # orientation differs between neighbouring tetrahedra.
        a, b, c = self.points[faces[first]].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        sides = [np.sign(np.einsum("ij,ij->i", normals, self.points[corners[row // 4, row % 4]] - a)) for row in (first, second)]
        overlaps = np.count_nonzero(sides[0] * sides[1] >= 0)
        inconsistent = False
        if self.cells.shape[1] == 10:
            edges = np.sort(corners[:, [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]].reshape(-1, 2), axis=1)
            mids = self.cells[:, 4:].ravel()
            pairs = len(np.unique(np.column_stack((edges, mids)), axis=0))
            inconsistent = pairs != len(np.unique(edges, axis=0)) or pairs != len(np.unique(mids)) or np.intersect1d(corners, mids).size > 0
        nonmanifold = int(np.count_nonzero(counts > 2))
        return dict(
            valid=not (np.any(repeats) or duplicates or nonmanifold or overlaps or inconsistent),
            boundary_faces=int(np.count_nonzero(counts == 1)),
            interfaces=int(interfaces),
            nonmanifold=nonmanifold,
            duplicates=duplicates,
            repeated_nodes=int(repeats.sum()),
            overlapping_neighbors=int(overlaps),
            inconsistent_edges=bool(inconsistent),
        )

    def remesh_edit(self, *, nodes, positions, max_cells=None):
        """Refine the incident stars after a small piecewise-linear shape edit.

        Parameters
        ----------
        nodes : integer array_like
            Distinct existing node IDs to move, including any affected interface nodes.
        positions : array_like
            New coordinates in metres, shape (len(nodes), 3).
        max_cells : int, optional
            Hard output limit.

        Returns
        -------
        tuple
            New mesh, parent element IDs and split edge pairs as in refine().
            Rejects local inversions. Check distant surfaces separately for collisions.
        """
        nodes = np.asarray(nodes)
        xyz = np.asarray(positions, dtype=float)
        if self.cells.shape[1] != 4 or nodes.ndim != 1 or not nodes.size or nodes.dtype.kind not in "iu" or nodes.min() < 0 or nodes.max() >= len(self.points) or len(np.unique(nodes)) != len(nodes):
            raise ValueError("Select distinct linear mesh vertices.")
        if xyz.shape != (len(nodes), 3) or not np.isfinite(xyz).all():
            raise ValueError("Supply finite replacement positions.")
        points = self.points.copy()
        points[nodes] = xyz
        affected = np.flatnonzero(np.isin(self.cells, nodes).any(1))
        if not len(affected):
            raise ValueError("No incident elements.")
        corners = points[self.cells[affected]]
        if np.any(np.linalg.det(corners[:, 1:] - corners[:, :1]) <= 0):
            raise ValueError("Edit folds an element. Rebuild the mesh.")
        edited = type(self)(points=points, cells=self.cells, labels=self.labels, names=self.names)
        if not edited.topology()["valid"]:
            raise ValueError("Edit invalidates a shared face.")
        return edited.refine(marked=affected, max_cells=max_cells)

    def jacobian_bounds(self, *, batch=1024):
        """Bound each quadratic Jacobian determinant in m³ on the whole simplex.

        Returns
        -------
        ndarray
            Lower and upper cubic Bernstein bounds per element. A nonpositive
            lower bound is inconclusive, even when all sampled values are positive.
        """
        if self.cells.shape[1] != 10 or type(batch) is not int or batch < 1:
            raise ValueError("Use ten-node tetrahedra and a positive batch size.")
        gradients = np.vstack((-np.ones(3), np.eye(3)))
        weights = np.eye(4)
        i, j = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]).T
        derivatives = np.concatenate(((4 * weights[:, :, None] - 1) * gradients, 4 * (weights[:, i, None] * gradients[j] + weights[:, j, None] * gradients[i])), axis=1)
        bounds = np.empty((len(self.cells), 2))
        # The three Jacobian columns are affine. Symmetrize their mixed
        # determinants to obtain the 20 control coefficients of the cubic.
        triples = list(combinations_with_replacement(range(4), 3))
        for start in range(0, len(self.cells), batch):
            vertices = self.points[self.cells[start : start + batch]]
            jac = np.einsum("vij,bik->bvjk", derivatives, vertices - vertices[:, :1])
            coefficients = []
            for triple in triples:
                terms = set(permutations(triple))
                coefficients.append(sum(np.einsum("bi,bi->b", jac[:, a, 0], np.cross(jac[:, b, 1], jac[:, c, 2])) for a, b, c in terms) / len(terms))
            bounds[start : start + len(vertices)] = np.stack((np.min(coefficients, axis=0), np.max(coefficients, axis=0)), axis=1)
        if not np.isfinite(bounds).all():
            raise ValueError("Nonfinite Jacobian bounds.")
        return bounds

    def repair_curvature(self, *, max_shift):
        """Relax shared edge nodes toward straight chords within max_shift metres.

        Returns
        -------
        TetrahedralMesh
            A copy with positive Jacobian lower bounds. Changes the curved
            geometry, so recheck CAD deviations before accepting the mesh.
        """
        if self.cells.shape[1] != 10 or not 0 <= max_shift < np.inf or not self.topology()["valid"]:
            raise ValueError("Use consistent quadratic connectivity and a finite displacement budget.")
        points = self.points.copy()
        result = type(self)(points=points, cells=self.cells, labels=self.labels, names=self.names)
        pairs = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
        for step in range(14):
            flagged = self.cells[result.jacobian_bounds()[:, 0] <= 0]
            if not len(flagged):
                return result
            corners = points[flagged[:, :4]]
            if np.any(np.linalg.det(corners[:, 1:] - corners[:, :1]) <= 0):
                raise ValueError("Repair linear corners first.")
            ids = flagged[:, 4:]
            target = corners[:, pairs].mean(axis=2)
            points[ids] = target if step == 12 else (points[ids] + target) / 2
            if np.max(np.linalg.norm(points[ids] - self.points[ids], axis=2)) > max_shift:
                raise ValueError("Curvature repair exceeds displacement budget.")
        raise ValueError("Rebuild the curved mesh.")

    def repaired(self, *, weld=False):
        """Return a compact, positively oriented linear tetrahedral mesh.

        Parameters
        ----------
        weld : bool
            Merge exactly coincident vertices across elements. Enable
            only for continuous interfaces, never for contact or cracks.

        Returns
        -------
        TetrahedralMesh
            Drops unused points and identical cells of the same region.
            Conflicting labels, collapsed cells and invalid shared faces
            raise ValueError. Rebuild node and element selections after
            renumbering. This does not detect nonadjacent intersections.
        """
        if self.cells.shape[1] != 4 or type(weld) is not bool:
            raise ValueError("Repair requires linear cells and a Boolean weld option.")
        points, cells = self.points, self.cells
        if weld:
            points, mapping = np.unique(points, axis=0, return_inverse=True)
            cells = mapping.reshape(-1)[cells]
        _, first, groups = np.unique(np.sort(cells, axis=1), axis=0, return_index=True, return_inverse=True)
        if np.any(self.labels[first[groups.reshape(-1)]] != self.labels):
            raise ValueError("Duplicate tetrahedra have conflicting labels.")
        first.sort()
        vertices, mapping = np.unique(cells[first], return_inverse=True)
        cells = mapping.reshape(-1, 4)
        points = points[vertices]
        corners = points[cells]
        signed = np.linalg.det(corners[:, 1:] - corners[:, :1])
        if not np.isfinite(signed).all() or np.any(signed == 0):
            raise ValueError("Cannot repair collapsed or nonfinite tetrahedra.")
        negative = signed < 0
        cells[negative, :2] = cells[negative, 1::-1]
        repaired = TetrahedralMesh(points=points, cells=cells, labels=self.labels[first], names=self.names)
        if not repaired.topology()["valid"]:
            raise ValueError("Repair leaves inconsistent shared faces.")
        return repaired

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

    def refine(self, *, marked, lengths=None, metric=None, max_cells=None):
        """Bisect chosen edges across their full incident stars.

        Parameters
        ----------
        marked : integer array_like
            Indices of cells to refine, for example from mark().
        lengths : array_like, optional
            Three positive target lengths in metres along x, y and z.
            The longest edge in this scaled metric is selected per marker.
        metric : array_like, optional
            A positive definite symmetric tensor (3,3) or one per marked
            cell in input order, in inverse square metres. Excludes lengths.
        max_cells : int, optional
            Abort before creating more cells than this limit.

        Returns
        -------
        mesh : TetrahedralMesh
            Refined linear mesh. Input must already be conforming.
        parent : ndarray
            Original cell index for each output cell.
        endpoints : ndarray
            Pairs of input nodes for appended midpoints. Transfer P1 fields
            with values[endpoints].mean(axis=1). No surface projection.
        """
        markers = np.asarray(marked)
        scale = np.ones(3) if lengths is None else np.asarray(lengths, dtype=float)
        if self.cells.shape[1] != 4 or markers.ndim != 1 or (markers.size and (markers.dtype.kind not in "iu" or markers.min() < 0 or markers.max() >= len(self.cells))):
            raise ValueError("Provide linear tetrahedra and valid cell indices.")
        if scale.shape != (3,) or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("Provide three finite positive target lengths.")
        if max_cells is not None and (type(max_cells) is not int or max_cells < len(self.cells)):
            raise ValueError("Invalid cell budget.")
        local = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        candidates = np.sort(self.cells[np.unique(markers.astype(np.int64))][:, local], axis=2)
        delta = (self.points[candidates[:, :, 0]] - self.points[candidates[:, :, 1]]) / scale
        if metric is None:
            scores = np.einsum("ijk,ijk->ij", delta, delta)
        else:
            tensors = np.asarray(metric)
            if lengths is not None or len(markers) != len(candidates) or tensors.dtype.kind not in "iuf" or tensors.shape not in ((3, 3), (len(markers), 3, 3)):
                raise ValueError("Use distinct marked cells and one metric per marker or a common tensor.")
            tensors = np.broadcast_to(tensors, (len(markers), 3, 3))[np.argsort(markers)]
            if not np.isfinite(tensors).all() or not np.allclose(tensors, tensors.transpose(0, 2, 1), rtol=1e-12, atol=0) or np.any(np.linalg.eigvalsh(tensors) <= 0):
                raise ValueError("Expected symmetric positive definite metrics.")
            scores = np.einsum("nei,nij,nej->ne", delta, tensors, delta)
        longest = np.argmax(scores, axis=1)
        endpoints = np.unique(candidates[np.arange(len(longest)), longest], axis=0)
        cells = self.cells.copy()
        parent = np.arange(len(cells))
        if not len(endpoints):
            return type(self)(points=self.points.copy(), cells=cells, labels=self.labels.copy(), names=self.names), parent, endpoints
        midpoints = self.points[endpoints].mean(axis=1)
        base = len(self.points) + len(midpoints)
        keys = endpoints[:, 0] * base + endpoints[:, 1]
        # Every face sees its marked edges in the same global order,
        # including faces where a neighboring cell selected a different edge.
        for _ in range(6):
            edge_id = np.full(len(cells), len(keys))
            for left, right in local:
                start, stop = np.sort(cells[:, [left, right]], axis=1).T
                code = start * base + stop
                index = np.minimum(np.searchsorted(keys, code), len(keys) - 1)
                np.minimum(edge_id, index, out=edge_id, where=keys[index] == code)
            rows = np.flatnonzero(edge_id < len(keys))
            if not len(rows):
                break
            if max_cells is not None and len(cells) + len(rows) > max_cells:
                raise ValueError("Conforming refinement exceeds the cell budget.")
            chosen = edge_id[rows]
            first, second = endpoints[chosen].T
            children = cells[rows]
            cells[rows, np.argmax(children == first[:, None], axis=1)] = len(self.points) + chosen
            children[np.arange(len(rows)), np.argmax(children == second[:, None], axis=1)] = len(self.points) + chosen
            cells = np.vstack((cells, children))
            parent = np.concatenate((parent, parent[rows]))
        mesh = type(self)(points=np.vstack((self.points, midpoints)), cells=cells, labels=self.labels[parent], names=self.names)
        return mesh, parent, endpoints

    def adapt(self, *, metric, max_cells, rounds=4):
        """Refine edges longer than one in a piecewise constant sizing field.

        Parameters
        ----------
        metric : array_like, shape (M,3,3)
            Symmetric positive definite element tensors in inverse square metres.
        max_cells : int
            Hard tetrahedron budget including conformity splits.
        rounds : int
            Maximum bisection rounds. Recheck sizes after the last round.

        Returns
        -------
        mesh, parent : TetrahedralMesh, ndarray
            Mesh and original parent index per tetrahedron. Children inherit
            the parent tensor. Existing short edges are retained.
        """
        tensors = np.asarray(metric)
        if type(rounds) is not int or not 1 <= rounds <= 32 or self.cells.shape[1] != 4 or type(max_cells) is not int or max_cells < len(self.cells):
            raise ValueError("Check linear connectivity, budget and round count.")
        if tensors.shape != (len(self.cells), 3, 3) or tensors.dtype.kind not in "iuf" or not np.isfinite(tensors).all() or not np.allclose(tensors, tensors.transpose(0, 2, 1), atol=0, rtol=1e-12) or np.any(np.linalg.eigvalsh(tensors) <= 0):
            raise ValueError("Expected one positive definite symmetric metric per cell.")
        current = self
        parent = np.arange(len(self.cells))
        for _ in range(rounds):
            oversized = np.zeros(len(parent), dtype=bool)
            for i in range(4):
                for j in range(i):
                    delta = current.points[current.cells[:, i]] - current.points[current.cells[:, j]]
                    oversized |= np.einsum("ni,nij,nj->n", delta, tensors[parent], delta) > 1 + 1e-12
            if not oversized.any():
                break
            current, previous, _ = current.refine(marked=np.flatnonzero(oversized), metric=tensors[parent[oversized]], max_cells=max_cells)
            parent = parent[previous]
        return current, parent

    def coarsen(self, *, nodes):
        """Remove independent interior vertices with four tetrahedral neighbors.

        Parameters
        ----------
        nodes : integer array_like
            Node indices. Boundary, mixed-material, overlapping or non-convex
            stars are skipped.

        Returns
        -------
        mesh, retained : TetrahedralMesh, ndarray
            Compact mesh and its input node indices. This is the inverse
            of an interior one-to-four insertion, not general decimation.
        """
        selected = np.asarray(nodes)
        if self.cells.shape[1] != 4 or selected.ndim != 1 or selected.dtype.kind not in "iu" or np.any(selected >= len(self.points)) or np.any(selected < 0):
            raise ValueError("Provide valid linear mesh nodes.")
        stars = {int(i): [] for i in selected}
        for index, cell in enumerate(self.cells):
            for node in cell:
                if node in stars:
                    stars[node].append(index)
        keep = np.ones(len(self.cells), bool)
        cells = self.cells.copy()
        for node, rows in stars.items():
            if len(rows) != 4 or not keep[rows].all() or len(set(self.labels[rows])) != 1 or not np.array_equal(cells[rows], self.cells[rows]):
                continue
            faces = {tuple(sorted(v for v in cell if v != node)) for cell in cells[rows]}
            corners = sorted(set(cells[rows].ravel()) - {node})
            if len(corners) != 4 or faces != set(combinations(corners, 3)):
                continue
            vectors = self.points[corners[1:]] - self.points[corners[0]]
            weights = np.linalg.solve(vectors.T, self.points[node] - self.points[corners[0]])
            if weights.min() <= 0 or weights.sum() >= 1:
                continue
            if np.linalg.det(vectors) < 0:
                corners[0], corners[1] = corners[1], corners[0]
            cells[rows[0]] = corners
            keep[rows[1:]] = False
        retained, inverse = np.unique(cells[keep], return_inverse=True)
        return type(self)(points=self.points[retained], cells=inverse.reshape(-1, 4), labels=self.labels[keep], names=self.names), retained

    @classmethod
    def wall_layers(cls, *, points, triangles, offsets, labels=None, names=("background",)):
        """Grow conforming layers along area-weighted normals of an oriented surface.

        Parameters
        ----------
        points, triangles : array_like
            Surface coordinates (N,3) in metres and oriented triangle IDs (M,3).
        offsets : array_like
            Increasing cumulative distances in metres, starting at zero.
        labels, names : optional
            Material index per triangle and corresponding names.

        Returns
        -------
        TetrahedralMesh
            Linear layer volume. Rejects local inversion. Check for remote
            self-intersections before use on concave or nearby surfaces.
        """
        xyz, base, levels = map(np.asarray, (points, triangles, offsets))
        if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in "iuf" or not np.isfinite(xyz).all() or base.ndim != 2 or base.shape[1] != 3 or base.dtype.kind not in "iu" or not len(base) or base.min() < 0 or base.max() >= len(xyz):
            raise ValueError("Expected a finite oriented surface.")
        if levels.ndim != 1 or len(levels) < 2 or levels.dtype.kind not in "iuf" or not np.isfinite(levels).all() or levels[0] != 0 or not np.all(np.diff(levels.astype(float)) > 0):
            raise ValueError("Expected increasing offsets from zero.")
        xyz = xyz.astype(float)
        base = base.astype(np.int64)
        vertices = xyz[base]
        normal = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        directions = np.zeros_like(xyz)
        for column in base.T:
            np.add.at(directions, column, normal)
        lengths = np.linalg.norm(directions, axis=1)
        if np.any(lengths == 0):
            raise ValueError("Ambiguous wall normals or unused vertices.")
        count = len(xyz)
        nodes = (xyz[None] + levels[:, None, None] * (directions / lengths[:, None])[None]).reshape(-1, 3)
        a, b, c = np.sort(base, axis=1).T
        pattern = np.stack([[a, b, c, c + count], [a, b, c + count, b + count], [a, a + count, b + count, c + count]]).transpose(2, 0, 1)
        reverse = np.einsum("ij,ij->i", np.cross(xyz[b] - xyz[a], xyz[c] - xyz[a]), normal) < 0
        pattern[reverse] = pattern[reverse][:, :, [1, 0, 2, 3]]
        cells = (pattern[None] + np.arange(len(levels) - 1)[:, None, None, None] * count).reshape(-1, 4)
        regions = None if labels is None else np.tile(np.repeat(labels, 3), len(levels) - 1)
        mesh = cls(points=nodes, cells=cells, labels=regions, names=names)
        report = mesh.audit()
        if report["negative"] or report["degenerate"] or not mesh.topology()["valid"]:
            raise ValueError("Wall layer inversion or inconsistent input winding.")
        return mesh

    @classmethod
    def extrude(cls, *, points, triangles, heights, labels=None, names=("background",)):
        """Build conforming tetrahedral layers on a planar triangulation.

        Parameters
        ----------
        points : array_like, shape (N, 2)
            Planar vertex coordinates in metres.
        triangles : integer array_like, shape (T, 3)
            Conforming, nonoverlapping triangle connectivity. Holes are allowed.
        heights : array_like, shape (L + 1,)
            Strictly increasing z planes in metres, including both ends.
            Use smaller increments near walls to resolve boundary layers.
        labels : integer array_like, optional
            Region per triangle or an array of shape (L, T) for a stack.
        names : sequence of str
            Region names indexed by labels.

        Returns
        -------
        TetrahedralMesh
            Three positive tetrahedra per prism, ordered by layer and triangle.
            Slender layers can reduce element quality. Check audit() before use.
        """
        xy = np.asarray(points)
        planes = np.asarray(heights)
        base = np.asarray(triangles)
        if xy.ndim != 2 or xy.shape[1] != 2 or xy.dtype.kind not in "iuf" or not np.isfinite(xy).all():
            raise ValueError("Provide finite planar points.")
        if planes.ndim != 1 or len(planes) < 2 or planes.dtype.kind not in "iuf" or not np.isfinite(planes).all() or np.any(np.diff(planes.astype(float)) <= 0):
            raise ValueError("Use increasing finite layer heights.")
        if base.ndim != 2 or base.shape[1] != 3 or not len(base) or base.dtype.kind not in "iu" or base.min() < 0 or base.max() >= len(xy):
            raise ValueError("Invalid triangle connectivity.")
        count = len(xy)
        xyz = np.empty((len(planes), count, 3))
        xyz[:, :, :2] = xy
        xyz[:, :, 2] = planes[:, None]
        # The lower-index endpoint always connects to the upper copy of
        # the higher-index endpoint, independently of local winding.
        a, b, c = np.sort(base.astype(np.int64), axis=1).T
        vectors = xyz[0, b] - xyz[0, a]
        areas = np.cross(vectors, xyz[0, c] - xyz[0, a])[:, 2]
        if np.any(areas == 0):
            raise ValueError("Zero area base triangle.")
        template = np.stack([[a, b, c, c + count], [a, b, c + count, b + count], [a, a + count, b + count, c + count]]).transpose(2, 0, 1)
        template[areas < 0] = template[areas < 0][:, :, [1, 0, 2, 3]]
        layers = len(planes) - 1
        cells = template[None] + np.arange(layers)[:, None, None, None] * count
        regions = None
        if labels is not None:
            regions = np.repeat(np.broadcast_to(labels, (layers, len(base))).ravel(), 3)
        return cls(points=xyz.reshape(-1, 3), cells=cells.reshape(-1, 4), labels=regions, names=names)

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
