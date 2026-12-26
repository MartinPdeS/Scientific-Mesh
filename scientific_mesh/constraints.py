"""Recovery of facets on a three-dimensional point set."""

from itertools import combinations
import numpy as np
from .delaunay import delaunay
from .model import TetrahedralMesh
from .planar import _partition, _constraints


def tetrahedralize(*, points, facets, regions, recovery_steps=12, sliver_passes=8, max_cells=2_000_000):
    """Recover triangular constraints in a 3D conforming Delaunay mesh.

    Parameters
    ----------
    points : array_like, shape (N, 3)
        Unique input coordinates in metres, including interior sizing points.
    facets : integer array_like, shape (F, 3)
        Non-intersecting triangles sharing complete edges where they touch.
    regions : dict
        Names mapped to interior seeds in metres. Leave voids unseeded.
    recovery_steps : int
        Maximum midpoint insertion rounds. This bounded recovery may fail
        on intersecting, acute or closely spaced surfaces.
    sliver_passes : int
        Up to eight attempts at interior point insertion. Accept only if
        constrained faces and region volumes survive and quality improves.
    max_cells : int
        Budget including the convex hull before clipping.

    Returns
    -------
    TetrahedralMesh
        Seeded components with shared facets. Unused points are removed.
        A missing constrained face raises ValueError before extraction.
    """
    if type(recovery_steps) is not int or not 0 <= recovery_steps <= 12:
        raise ValueError("Choose zero to twelve recovery rounds.")
    if type(sliver_passes) is not int or not 0 <= sliver_passes <= 8:
        raise ValueError("Choose zero to eight sliver passes.")
    vertices = np.asarray(points)
    faces = _constraints(data=facets, size=3, count=len(vertices))
    for step in range(recovery_steps + 1):
        mesh = delaunay(points=vertices, max_cells=max_cells)
        vertices = mesh.points
        present = {face for cell in mesh.cells for face in combinations(sorted(cell), 3)}
        missing = [tuple(face) for face in faces if tuple(face) not in present]
        if not missing:
            break
        if step == recovery_steps:
            raise ValueError(f"Unable to recover {len(missing)} constrained facets.")
        # Split the same edge in every incident triangle, including triangles
        # that were already present. This prevents hanging boundary nodes.
        existing = {edge for face in present for edge in combinations(face, 2)}
        edges = {max(combinations(face, 2), key=lambda e: (e not in existing, np.linalg.norm(vertices[e[1]] - vertices[e[0]]), e)) for face in missing}
        ids = {tuple(point): index for index, point in enumerate(vertices)}
        extra = []
        triangles = list(map(tuple, faces))
        for a, b in sorted(edges):
            middle = tuple(0.5 * (vertices[a] + vertices[b]))
            if middle not in ids:
                ids[middle] = len(ids)
                extra.append(middle)
            node = ids[middle]
            if node in (a, b):
                raise ValueError("Cannot represent a constraint midpoint.")
            for i in range(len(triangles)):
                face = triangles[i]
                if a in face and b in face:
                    triangles[i] = tuple(sorted(node if j == a else j for j in face))
                    triangles.append(tuple(sorted(node if j == b else j for j in face)))
            if len(triangles) > 4 * max_cells or len(ids) > min(1_000_000, 4 * max_cells):
                raise ValueError("Surface recovery exceeds the cell budget.")
        faces = _constraints(data=triangles, size=3, count=len(ids))
        if extra:
            vertices = np.vstack((vertices, extra))
    cells, labels = _partition(points=vertices, cells=mesh.cells, constraints=faces, regions=regions)
    for attempt in range(sliver_passes):
        corners = vertices[cells]
        delta = corners[:, 1:] - corners[:, :1]
        volumes = np.einsum("ij,ij->i", delta[:, 0], np.cross(delta[:, 1], delta[:, 2])) / 6
        squared = sum(np.sum((corners[:, i] - corners[:, j]) ** 2, axis=1) for i in range(4) for j in range(i))
        quality = 12 * np.cbrt(3 * abs(volumes)) ** 2 / squared
        poor = np.flatnonzero(quality < 0.1)
        if not len(poor):
            break
        # A near-planar sliver has a large empty circumsphere. Inserting a
        # point near its center retriangulates the cavity around it.
        stars = corners[poor[np.argsort(quality[poor])[:128]]]
        # Insert a separated interior point. For nearly flat elements
        # prefer a neighboring cell center over an almost coplanar split.
        locations = stars.mean(axis=1)
        if attempt:
            near = vertices[cells].mean(axis=1)
            for i, point in enumerate(locations):
                distances = np.linalg.norm(near - point, axis=1)
                rank = min(attempt, len(distances) - 1)
                locations[i] = near[np.argpartition(distances, rank)[rank]]
        try:
            candidate = tetrahedralize(points=np.vstack((vertices, np.unique(locations, axis=0))), facets=faces, regions=regions, recovery_steps=recovery_steps, sliver_passes=0, max_cells=max_cells)
        except ValueError:
            continue
        report = candidate.audit()
        if report["poor"] >= len(poor) or report["minimum_ratio"] < quality.min() or report["negative"] or report["degenerate"]:
            continue
        trial_points = candidate.points[candidate.cells]
        trial_volume = np.linalg.det(trial_points[:, 1:] - trial_points[:, :1]) / 6
        if not np.allclose(np.bincount(labels, weights=volumes), np.bincount(candidate.labels, weights=trial_volume), rtol=1e-10, atol=0):
            continue
        return candidate
    used, inverse = np.unique(cells, return_inverse=True)
    result = TetrahedralMesh(points=vertices[used], cells=inverse.reshape(-1, 4), labels=labels, names=tuple(regions))
    if not result.topology()["valid"]:
        raise ValueError("Nonconforming volume mesh.")
    return result
