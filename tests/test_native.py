"""Analytical checks on the native meshing path."""

import numpy as np
import pytest
from scientific_mesh import LevelSet, delaunay, generate


def test_sphere_convergence():
    """Check volume convergence including nearly coincident surface nodes."""
    sphere = LevelSet(bounds=((-1,) * 3, (1,) * 3), function=lambda p: np.linalg.norm(p, axis=1) - 1)
    errors = []
    for n in (6, 12, 24):
        mesh = generate(regions={"sphere": sphere}, spacing=2 / n)
        audit = mesh.audit()
        assert mesh.topology()["valid"]
        assert not audit["negative"] and not audit["degenerate"]
        errors.append(abs(audit["volume_m3"] / (4 * np.pi / 3) - 1))
    assert errors[2] < 0.004 and errors[2] < errors[1] / 3 < errors[0] / 9


def test_parallel_and_quality():
    """Parallel grids preserve connectivity and smoothing preserves volume."""
    region = LevelSet(bounds=((0,) * 3, (1,) * 3), function=lambda p: -np.ones(len(p)))
    settings = dict(regions={"domain": region}, spacing=(0.2, 0.25, 0.25), planes=([0.01], [], []))
    base = generate(**settings)
    parallel = generate(**settings, workers=3)
    np.testing.assert_array_equal(base.cells, parallel.cells)
    fitted = generate(**settings, optimize=2)
    assert fitted.audit()["minimum_ratio"] >= base.audit()["minimum_ratio"] - 1e-14
    assert fitted.audit()["volume_m3"] == pytest.approx(1)
    assert fitted.topology()["valid"]
    with pytest.raises(ValueError, match="quality"):
        generate(**settings, minimum_quality=0.99)


def test_invalid():
    """Reject over-budget grids and malformed fields."""
    shape = LevelSet(bounds=((0,) * 3, (1,) * 3), function=lambda p: p[:, 0] - 0.25)
    for kwargs in (dict(spacing=0.01, max_cells=6), dict(spacing=1, max_cells=6), dict(spacing=0), dict(spacing=1, workers=0)):
        with pytest.raises(ValueError):
            generate(regions={"domain": shape}, **kwargs)
    for function in (lambda p: p, lambda p: np.full(len(p), np.nan), lambda p: np.ones(len(p))):
        with pytest.raises(ValueError):
            generate(regions={"invalid": LevelSet(bounds=shape.bounds, function=function)}, spacing=0.5)


def test_cospherical():
    """Grid vertices exercise exact coplanar and cospherical decisions."""
    points = np.indices((3, 3, 3)).reshape(3, -1).T
    for data in (points, points[::-1], np.random.default_rng(42).permutation(points)):
        mesh = delaunay(points=data)
        assert mesh.topology()["valid"]
        assert len(np.unique(mesh.cells)) == 27
        assert mesh.audit()["volume_m3"] == pytest.approx(8)
        assert mesh.audit()["negative"] == 0


def test_empty_spheres():
    """Verify Delaunay empty circumspheres independently with linear solves."""
    points = np.random.default_rng(345).random((40, 3)) * 1e-6
    mesh = delaunay(points=points)
    for tet in mesh.cells:
        edges = points[tet[1:]] - points[tet[0]]
        center = np.linalg.solve(2 * edges, (edges**2).sum(axis=1)) + points[tet[0]]
        distances = np.linalg.norm(points - center, axis=1)
        assert distances.min() >= distances[tet[0]] - 1e-18
    with pytest.raises(ValueError, match="budget"):
        delaunay(points=points, max_cells=1)
    for bad in (points[:3], np.zeros((4, 3)), np.arange(12).reshape(4, 3), [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]):
        with pytest.raises(ValueError):
            delaunay(points=bad)


def test_clearance():
    """Compare the two electrodes with the exact volumes in cubic micrometres."""
    cad = pytest.importorskip("scientific_cad")
    if not hasattr(cad, "box"):
        pytest.skip("Requires the native Scientific-CAD checkout")
    oxide = cad.box(origin=(0, 0, 0), size=(2e-6, 1e-6, 1e-6))
    left = cad.box(origin=(0.2e-6, 0.25e-6, 0.25e-6), size=(0.7e-6, 0.5e-6, 0.5e-6))
    right = left.translated(offset=(0.9e-6, 0, 0))
    mesh = generate(regions={"oxide": oxide, "bias": left, "ground": right}, spacing=0.25e-6, gap_intervals=3)
    vertices = mesh.points[mesh.cells] * 1e6
    volumes = np.linalg.det(vertices[:, 1:] - vertices[:, :1]) / 6
    np.testing.assert_allclose(np.bincount(mesh.labels, weights=volumes), [1.65, 0.175, 0.175], atol=1e-13, rtol=0)
    coords = np.unique(mesh.points[:, 0]) * 1e6
    np.testing.assert_allclose(coords[(coords > 0.89) & (coords < 1.11)], np.linspace(0.9, 1.1, 4))
    assert mesh.topology()["interfaces"] > 0 and mesh.topology()["valid"]


def test_graded_layers():
    """Resolve opposing wall layers and retain conforming unit volume."""
    cube = LevelSet(bounds=((0,) * 3, (1,) * 3), function=lambda points: -np.ones(len(points)))
    settings = dict(regions={"cube": cube}, spacing=0.5)
    mesh = generate(**settings, layers={"z_min": (0.01, 2, 3), "z_max": (0.02, 1, 2)})
    assert np.allclose(np.unique(mesh.points[:, 2]), [0, 0.01, 0.03, 0.07, 0.515, 0.96, 0.98, 1])
    assert mesh.audit()["volume_m3"] == pytest.approx(1)
    with pytest.raises(ValueError, match="overlap"):
        generate(**settings, layers={"x_min": (0.3, 2, 2), "x_max": (0.2, 1, 1)})
    with pytest.raises(ValueError, match="CAD"):
        generate(**settings, chord_error=0.01)


def test_cad_curvature_convergence():
    """Compare fitted volumes with an independent analytical sphere."""
    cad = pytest.importorskip("scientific_cad")
    if not hasattr(cad.Solid, "sizing_windows"):
        pytest.skip("Requires the curvature window API.")
    radius = 1e-6
    bead = cad.sphere(center=(0, 0, 0), radius=radius)
    errors = []
    for tolerance in (40e-9, 10e-9, 2.5e-9):
        mesh = generate(regions={"bead": bead}, spacing=radius/2, chord_error=tolerance)
        assert mesh.topology()["valid"]
        errors.append(abs(mesh.audit()["volume_m3"]/(4*np.pi*radius**3/3)-1))
    assert errors[2] < 0.004 and errors[2] < errors[1]/3 < errors[0]/9
