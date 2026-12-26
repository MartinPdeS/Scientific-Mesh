"""Constrained simplices with seed-based domain and material selection."""

from functools import cache
from itertools import combinations
import numpy as np
from . import _native


def _constraints(*, data, size, count):
    """Check facet indices before narrowing to native integers."""
    indices = np.asarray(data)
    if indices.ndim != 2 or indices.shape[1] != size or indices.dtype.kind not in "iu" or not len(indices) or indices.min() < 0 or indices.max() >= count:
        raise ValueError("Invalid constraint indices.")
    faces = np.sort(indices.astype(np.int64), axis=1)
    if np.any(np.diff(faces, axis=1) == 0) or len(np.unique(faces, axis=0)) != len(faces):
        raise ValueError("Repeated constraint or node.")
    return faces


def _partition(*, points, cells, constraints, regions):
    """Cross unconstrained faces from material seeds and leave voids unselected."""
    barriers = set(map(tuple, constraints))
    neighbors = [[] for _ in cells]
    owners = {}
    for index, cell in enumerate(cells):
        for face in combinations(sorted(cell), len(cell) - 1):
            if face in barriers:
                continue
            if face in owners:
                other = owners[face]
                neighbors[index].append(other)
                neighbors[other].append(index)
            else:
                owners[face] = index
    if not regions or any(not isinstance(name, str) or not name.strip() for name in regions):
        raise ValueError("Provide named interior seeds.")
    labels = np.full(len(cells), -1, dtype=int)
    verts = points[cells]
    low, high = verts.min(axis=1), verts.max(axis=1)
    for label, seed in enumerate(regions.values()):
        seed = np.asarray(seed, dtype=float)
        if seed.shape != (points.shape[1],) or not np.isfinite(seed).all():
            raise ValueError("Expected one finite coordinate per axis.")
        nearby = np.flatnonzero(((low <= seed) & (seed <= high)).all(axis=1))
        local = verts[nearby]
        matrix = (local[:, 1:] - local[:, :1]).transpose(0, 2, 1)
        try:
            weights = np.linalg.solve(matrix, (seed - local[:, 0])[..., None])[..., 0]
        except np.linalg.LinAlgError as error:
            raise ValueError("Numerically degenerate cells near the region seed.") from error
        hits = nearby[(weights.min(axis=1) >= -1e-12) & (weights.sum(axis=1) <= 1 + 1e-12)]
        if not len(hits):
            raise ValueError("Seed outside hull.")
        pending = [int(hits[0])]
        while pending:
            index = pending.pop()
            if labels[index] == label:
                continue
            if labels[index] != -1:
                raise ValueError("Two seeds in the same connected region.")
            labels[index] = label
            pending.extend(neighbors[index])
        if np.any(labels[hits] != label):
            raise ValueError("Seed lies on a constraint.")
    keep = labels >= 0
    return cells[keep], labels[keep]


def triangulate(*, points, segments=(), regions=None, max_cells=2_000_000):
    """Construct a constrained Delaunay triangulation of planar points.

    Parameters
    ----------
    points : array_like, shape (N, 2)
        Unique coordinates in metres.
    segments : integer array_like, shape (S, 2)
        Noncrossing vertex pairs, already split at intermediate vertices.
    regions : dict, optional
        Region names mapped to interior seed coordinates in metres. Only
        seeded components survive. Omit to keep the entire convex hull.
    max_cells : int
        Triangle budget before region extraction.

    Returns
    -------
    cells, labels : ndarray, ndarray
        Counterclockwise triangles indexing the input and zero-based region
        IDs in seed order. Unrecoverable constraints raise ValueError.
    """
    coords = np.asarray(points)
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype.kind not in "iuf" or not 3 <= len(coords) <= 1_000_000 or type(max_cells) is not int or not 1 <= max_cells <= 100_000_000:
        raise ValueError("Expected planar points and positive triangle budget.")
    coords = np.array(coords, dtype=float, copy=True)
    if not np.isfinite(coords).all() or len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError("Expected distinct finite points.")
    edges = _constraints(data=segments, size=2, count=len(coords)) if len(segments) else np.empty((0, 2), dtype=int)

    @cache
    def integer(i):
        """Use a shared binary exponent for exact orientation and circle tests."""
        return tuple(n << (1075 - d.bit_length()) for n, d in (float(x).as_integer_ratio() for x in coords[i]))

    def exact(a, b, c, d):
        """Resolve near-collinear and cocircular decisions over binary64 inputs."""
        ox, oy = integer(c if d < 0 else d)
        (x, y), (u, v), (r, s) = [(integer(i)[0] - ox, integer(i)[1] - oy) for i in (a, b, c)]
        value = x * v - y * u
        if d >= 0:
            value = value * (r * r + s * s) + (u * s - v * r) * (x * x + y * y) + (r * y - s * x) * (u * u + v * v)
        return (value > 0) - (value < 0)

    cells = np.asarray(_native.planar(coords, edges, max_cells, exact), dtype=np.int64)
    if regions is None:
        return cells, np.zeros(len(cells), dtype=int)
    return _partition(points=coords, cells=cells, constraints=edges, regions=regions)


def fill_planar(*, points, segments, spacing, regions=None, growth=1.4, rounds=10, max_cells=2_000_000):
    """Fill a constrained cross section with a graded triangular mesh.

    Parameters
    ----------
    points, segments : array_like
        Planar coordinates (N,2) in metres and noncrossing segments (S,2).
        Subdivide long boundary segments before calling this routine.
    spacing : float or array_like
        Positive target in metres, uniform or one per input vertex.
    regions : dict, optional
        Interior seeds as for triangulate. Omit to keep the convex hull.
    growth : float
        Target may increase by growth minus one per metre of distance.
    rounds, max_cells : int
        Insertion round and triangle budgets. The target is approximate.

    Returns
    -------
    points, triangles, labels : ndarray
        SI coordinates, oriented triangles and seed indices. Original IDs
        stay fixed. Protected segments are never bisected. Narrow gaps can
        prevent insertion and leave oversized cells.
    """
    coords = np.array(points, dtype=float, copy=True)
    sizes = np.broadcast_to(np.asarray(spacing, dtype=float), (len(coords),)).copy()
    if not np.all(np.isfinite(sizes) & (sizes > 0)) or not 1 <= growth < np.inf or type(rounds) is not int or not 0 <= rounds <= 32:
        raise ValueError("Check positive spacing, growth and insertion rounds.")
    protected = {tuple(sorted(edge)) for edge in segments}
    for iteration in range(rounds + 1):
        cells, labels = triangulate(points=coords, segments=segments, regions=regions, max_cells=max_cells)
        if iteration == rounds:
            break
        edges = np.unique(np.sort(cells[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1), axis=0)
        left, right = edges.T
        length = np.linalg.norm(coords[left] - coords[right], axis=1)
        # Propagate small targets across neighbors before placing new nodes.
        for _ in range(32):
            old = sizes.copy()
            np.minimum.at(sizes, left, old[right] + (growth - 1) * length)
            np.minimum.at(sizes, right, old[left] + (growth - 1) * length)
            if np.array_equal(old, sizes):
                break
        target = np.minimum(np.max(sizes), np.minimum(sizes[left], sizes[right]) + 0.5 * (growth - 1) * length)
        candidates = np.flatnonzero(length > 1.45 * target)
        if not len(candidates):
            break
        # A maximal set of separated insertions. Index existing and proposed
        # vertices together to avoid creating pairs of nearly coincident nodes.
        bucket = float(np.max(sizes))
        origin = coords.min(axis=0)
        bins = {}
        for i, key in enumerate(np.floor((coords - origin) / bucket).astype(np.int64)):
            bins.setdefault(tuple(key), []).append(coords[i])
        extra = []
        values = []
        for i in candidates[np.argsort(-length[candidates] / target[candidates], kind="stable")]:
            if tuple(edges[i]) in protected:
                continue
            midpoint = coords[edges[i]].mean(axis=0)
            x, y = np.floor((midpoint - origin) / bucket).astype(np.int64)
            clearance = (0.58 * target[i]) ** 2
            if any((v[0] - midpoint[0]) ** 2 + (v[1] - midpoint[1]) ** 2 < clearance for a in range(x - 1, x + 2) for b in range(y - 1, y + 2) for v in bins.get((a, b), ())):
                continue
            bins.setdefault((x, y), []).append(midpoint)
            extra.append(midpoint)
            values.append(target[i])
            if len(cells) + len(extra) > max_cells:
                raise ValueError("Triangle budget exceeded")
        if not extra:
            break
        coords = np.vstack((coords, extra))
        sizes = np.concatenate((sizes, values))
    return coords, cells, labels
