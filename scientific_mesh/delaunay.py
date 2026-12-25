"""Unconstrained tetrahedralization of small point clouds."""

from functools import cache
import numpy as np
from . import _native
from .model import TetrahedralMesh


def _determinant(a, b, c):
    """Return a scalar triple product using arbitrary precision integers."""
    return a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def delaunay(*, points, max_cells=2_000_000):
    """Tetrahedralize the convex hull of a point cloud.

    Parameters
    ----------
    points : real array_like, shape (N,3)
        Unique, noncoplanar vertices in metres, converted to float64.
    max_cells : int
        Maximum intermediate or final tetrahedron count.

    Returns
    -------
    TetrahedralMesh
        Positively oriented linear cells using input indices. Cospherical
        ties retain existing tetrahedra. This incremental algorithm scans
        all cells per insertion. Use for small clouds without holes or
        prescribed facets. It cannot recover arbitrary CAD boundaries.
    """
    data = np.asarray(points)
    if data.dtype.kind not in "iuf" or data.ndim != 2 or data.shape[1] != 3 or not 4 <= len(data) <= 1_000_000 or type(max_cells) is not int or not 1 <= max_cells <= 100_000_000:
        raise ValueError("Check (N,3) coordinates and cell budget.")
    xyz = np.array(data, dtype=float, order="C", copy=True)
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("Expected distinct finite points.")

    @cache
    def integer(index):
        """Scale all binary64 coordinates by the same exact power of two."""
        result = []
        for value in xyz[index]:
            numerator, denominator = float(value).as_integer_ratio()
            result.append(numerator << (1075 - denominator.bit_length()))
        return tuple(result)

    def exact(tet, query):
        """Return the orientation or in-sphere sign for a filtered predicate."""
        origin = integer(tet[0] if query < 0 else query)
        a, b, c, d = [[x - y for x, y in zip(integer(i), origin)] for i in tet]
        if query < 0:
            determinant = _determinant(b, c, d)
        else:
            aa, bb, cc, dd = [sum(v * v for v in row) for row in (a, b, c, d)]
            determinant = dd * _determinant(a, b, c) - cc * _determinant(a, b, d) + bb * _determinant(a, c, d) - aa * _determinant(b, c, d)
        return (determinant > 0) - (determinant < 0)

    direction = [x - y for x, y in zip(integer(1), integer(0))]
    for third in range(2, len(xyz)):
        delta = [x - y for x, y in zip(integer(third), integer(0))]
        if any(direction[i] * delta[i - 1] != direction[i - 1] * delta[i] for i in range(3)):
            break
    else:
        raise ValueError("Collinear points.")
    for fourth in range(third + 1, len(xyz)):
        seed = (0, 1, third, fourth)
        if exact(seed, -1):
            break
    else:
        raise ValueError("Coplanar points.")
    cells = _native.delaunay(xyz, seed, max_cells, exact)
    return TetrahedralMesh(points=xyz, cells=cells)
