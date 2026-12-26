"""Constrained meshing, directional adaptation and geometry invariants."""

from itertools import combinations
import numpy as np
import pytest
from scientific_mesh import LevelSet, TetrahedralMesh, delaunay, fill_planar, generate, tetrahedralize, triangulate


def test_hole_and_materials():
    """Recover a square void and then fill the same component with a second material."""
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]])
    edges = [[4, 5], [5, 6], [6, 7], [7, 4]]
    for scale in [1e-9, 1, 1e6]:
        cells, labels = triangulate(points=points * scale, segments=edges, regions={"body": np.array([0.1, 0.2]) * scale, "core": np.array([0.51, 0.5]) * scale})
        p = points[cells]
        area = np.linalg.det(p[:, 1:] - p[:, :1]) / 2
        assert np.all(area > 0)
        np.testing.assert_allclose(np.bincount(labels, weights=area), [0.84, 0.16])
    nodes, cells, _ = fill_planar(points=points, segments=edges, regions={"body": [0.1, 0.2]}, spacing=0.09)
    v = nodes[cells]
    assert np.linalg.det(v[:, 1:] - v[:, :1]).sum() / 2 == pytest.approx(0.84)
    assert len(nodes) > len(points)
    with pytest.raises(ValueError):
        triangulate(points=points[:4], segments=[[0, 2], [1, 3]])
    with pytest.raises(ValueError):
        triangulate(points=points, segments=edges, regions={"a": [0.05, 0.05], "b": [0.95, 0.95]})
    with pytest.raises(ValueError):
        triangulate(points=points, segments=edges, regions={"a": [0.3, 0.5]})
    with pytest.raises(ValueError):
        fill_planar(points=points, segments=edges, spacing=0.01, max_cells=10)


def test_delaunay_predicates_and_walking():
    """Check exact ties on a grid and independent empty circles on random data."""
    grid = np.indices((6, 7)).reshape(2, -1).T
    cells, _ = triangulate(points=grid)
    assert len(cells) == 60 and len(np.unique(cells)) == 42
    rng = np.random.default_rng(413)
    xy = rng.random((64, 2))
    cells, _ = triangulate(points=xy)
    for cell in cells:
        offsets = xy[cell[1:]] - xy[cell[0]]
        center = xy[cell[0]] + np.linalg.solve(2 * offsets, (offsets**2).sum(axis=1))
        radii = np.linalg.norm(xy - center, axis=1)
        assert radii.min() >= radii[cell[0]] - 1e-12
    cloud = np.vstack((np.indices((2, 2, 2)).reshape(3, -1).T, rng.random((300, 3))))
    for data in (cloud, cloud[::-1]):
        mesh = delaunay(points=data)
        assert mesh.topology()["valid"] and len(np.unique(mesh.cells)) == len(cloud)
        assert mesh.audit()["volume_m3"] == pytest.approx(1.0)


def test_volume_barrier_and_recovery():
    """Partition a bipyramid exactly and recover a prescribed cube-face diagonal."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]])
    faces = sorted({face for tip in (3, 4) for face in combinations([0, 1, 2, tip], 3)})
    mesh = tetrahedralize(points=points, facets=faces, regions={"top": [0.1, 0.1, 0.2], "bottom": [0.1, 0.1, -0.2]})
    assert mesh.topology()["interfaces"] == 1
    assert mesh.audit()["volume_m3"] == pytest.approx(1 / 3)
    half = tetrahedralize(points=points, facets=faces, regions={"top": [0.1, 0.1, 0.2]})
    assert half.audit()["volume_m3"] == pytest.approx(1 / 6)
    box = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [0, 1, 4], [1, 4, 5], [1, 2, 6], [1, 5, 6], [2, 3, 7], [2, 6, 7], [3, 0, 7], [0, 4, 7]]
    with pytest.raises(ValueError, match="recover"):
        tetrahedralize(points=box, facets=faces, regions={"box": [0.5] * 3}, recovery_steps=0)
    mesh = tetrahedralize(points=box, facets=faces, regions={"box": [0.5] * 3})
    assert mesh.audit()["volume_m3"] == pytest.approx(1)
    assert mesh.audit()["minimum_ratio"] > 0.1


def test_metric_and_vertex_removal():
    """A rotated target splits the diagonal normal to the interface."""
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    mesh = TetrahedralMesh(points=vertices, cells=[[0, 1, 2, 3]])
    metric = np.eye(3) + np.outer([0, 2, -2], [0, 2, -2])
    fine, parents, edges = mesh.refine(marked=[0], metric=metric)
    assert edges.tolist() == [[2, 3]] and parents.tolist() == [0, 0]
    assert fine.topology()["valid"]
    adapted, previous = mesh.adapt(metric=metric[None], max_cells=200)
    assert len(previous) > 2 and adapted.audit()["volume_m3"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        mesh.adapt(metric=metric[None], max_cells=1)
    for invalid in [np.zeros((3, 3)), np.diag([-1, 1, 1]), np.ones((2, 3)), metric + np.triu(np.ones((3, 3)))]:
        with pytest.raises(ValueError):
            mesh.refine(marked=[0], metric=invalid)
    split = TetrahedralMesh(points=np.vstack((vertices, vertices.mean(axis=0))), cells=[[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
    coarse, kept = split.coarsen(nodes=[4])
    assert kept.tolist() == [0, 1, 2, 3] and coarse.audit()["volume_m3"] == pytest.approx(1 / 6)


def test_normal_layers_and_parallel_repair():
    """Verify a tilted wall and identical coordinates across worker counts."""
    points = [[0, 0, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0]]
    mesh = TetrahedralMesh.wall_layers(points=points, triangles=[[0, 1, 2], [0, 2, 3]], offsets=[0, 0.01, 0.03, 0.07])
    assert mesh.topology()["valid"]
    assert mesh.audit()["volume_m3"] == pytest.approx(0.07 * np.sqrt(2))
    with pytest.raises(ValueError):
        TetrahedralMesh.wall_layers(points=points, triangles=[[0, 1, 2], [0, 3, 2]], offsets=[0, 0.01])
    domain = LevelSet(bounds=((0,) * 3, (1,) * 3), function=lambda p: -np.ones(len(p)))
    settings = dict(regions={"box": domain}, spacing=0.0625, planes=([0.04], [], []), optimize=2)
    a = generate(**settings, workers=1)
    b = generate(**settings, workers=3)
    np.testing.assert_array_equal(a.points, b.points)
