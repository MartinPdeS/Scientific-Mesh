"""Independent geometry and indicator checks."""

import numpy as np
import pytest
from scientific_mesh import TetrahedralMesh


def test_regular_tetrahedra():
    """Verify signed orientation, SI volume, chunking and goal marking."""
    points = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]], float) * 1e-6
    mesh = TetrahedralMesh(points=points, cells=[[0, 1, 2, 3], [0, 2, 1, 3]])
    assert np.shares_memory(mesh.points, points)
    report = mesh.audit(batch=1)
    assert report["minimum_ratio"] == pytest.approx(1)
    assert report["negative"] == 1
    assert report["volume_m3"] == pytest.approx(2e-18 / 3, abs=1e-30)
    assert mesh.mark(residual=[1, 4], adjoint=[5j, 0.2]).tolist() == [0]
    assert not mesh.mark(residual=[0, 0], adjoint=[5, 4]).size
    with pytest.raises(ValueError):
        TetrahedralMesh(points=points, cells=[[0, 1, 2, -1]])


def test_interfaces():
    """A two-material bipyramid has six exterior faces and one interface."""
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [0, 0, 2]]
    cells = [[0, 1, 2, 3], [2, 1, 0, 4]]
    topology = TetrahedralMesh(points=points, cells=cells, names=["a", "b"], labels=[0, 1]).topology()
    assert topology["valid"] and topology["boundary_faces"] == 6 and topology["interfaces"] == 1
    assert TetrahedralMesh(points=points, cells=cells + [[0, 1, 2, 5]]).topology()["nonmanifold"] == 1
    assert TetrahedralMesh(points=points, cells=[cells[0], [0, 1, 2, 5]]).topology()["overlapping_neighbors"] == 1
    assert TetrahedralMesh(points=points, cells=cells + [cells[0]]).topology()["duplicates"] == 1
    quadratic = [[0, 1, 2, 3, 6, 7, 8, 9, 10, 11], [0, 1, 2, 4, 6, 7, 8, 12, 13, 14]]
    points += [[0, 0, 0]] * 10
    assert TetrahedralMesh(points=points, cells=quadratic).topology()["valid"]
    quadratic[1][4] = 15
    assert TetrahedralMesh(points=points, cells=quadratic).topology()["inconsistent_edges"]


def test_goal_refinement():
    """A marker on one side also splits the adjacent material on the shared edge."""
    points = np.array([[0, 0, 0], [3, 0, 0], [1, 1, 0], [1, 0, 1], [1, 0, -1]], float)
    mesh = TetrahedralMesh(points=points, cells=[[0, 1, 2, 3], [1, 0, 2, 4]], labels=[0, 1], names=("a", "b"))
    marked = mesh.mark(residual=[10, 1], adjoint=[1, 1])
    refined, parent, edges = mesh.refine(marked=marked)
    assert refined.topology()["interfaces"] == 2
    assert refined.topology()["valid"] and refined.audit()["negative"] == 0
    assert refined.audit()["volume_m3"] == pytest.approx(mesh.audit()["volume_m3"])
    np.testing.assert_array_equal(refined.labels, mesh.labels[parent])
    np.testing.assert_array_equal(edges, [[0, 1]])
    gradient = np.array([3, -2, 1])
    np.testing.assert_allclose((points @ gradient)[edges].mean(axis=1), refined.points[len(points) :] @ gradient)
    with pytest.raises(ValueError, match="budget"):
        mesh.refine(marked=marked, max_cells=3)
    _, _, anisotropic = mesh.refine(marked=marked, lengths=[1, 1, 0.1])
    assert 3 in anisotropic[0]


def test_simultaneous_interface_edges():
    """Equal longest edges chosen in different local orders share the same face split."""
    points = [[0, 0, 0], [1, 1, 0], [1, 0, 1], [0.5, 0.5, 0.5], [0.75, 0.25, 0.25]]
    mesh = TetrahedralMesh(points=points, cells=[[0, 1, 2, 3], [2, 1, 0, 4]], labels=[0, 1], names=("a", "b"))
    refined, parent, edges = mesh.refine(marked=[0, 1, 0])
    assert len(edges) == 2
    assert refined.topology()["interfaces"] == 3
    assert refined.topology()["valid"]
    assert refined.audit()["volume_m3"] == pytest.approx(mesh.audit()["volume_m3"])
    np.testing.assert_array_equal(np.bincount(parent), [3, 3])


def test_boundary_layers():
    """Reversed input winding and a material transition preserve all shared faces."""
    options = dict(points=[[0, 0], [1, 0], [1, 2], [0, 2]], triangles=[[0, 1, 2], [3, 2, 0]])
    mesh = TetrahedralMesh.extrude(**options, heights=[0, 0.01, 0.1, 1], labels=[[0, 0], [1, 1], [1, 1]], names=("coat", "core"))
    assert mesh.audit()["volume_m3"] == pytest.approx(2)
    assert mesh.audit()["negative"] == 0
    assert mesh.topology()["valid"] and mesh.topology()["interfaces"] == 2
    assert mesh.topology()["boundary_faces"] == 28
    with pytest.raises(ValueError):
        TetrahedralMesh.extrude(**options, heights=[0, 1, 1])


def test_repair_shared_interface():
    """Reconnect coincident faces without silently merging contact surfaces."""
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [0, 0, 0], [9, 9, 9]]
    cells = [[0, 2, 1, 3], [0, 1, 2, 3], [5, 1, 2, 4]]
    mesh = TetrahedralMesh(points=points, cells=cells, labels=[0, 0, 1], names=("a", "b"))
    assert mesh.repaired().topology()["interfaces"] == 0
    repaired = mesh.repaired(weld=True)
    assert len(repaired.points) == 5 and len(repaired.cells) == 2
    assert repaired.topology()["interfaces"] == 1
    assert repaired.audit()["volume_m3"] == pytest.approx(1 / 3)
    assert not repaired.audit()["negative"]
    assert mesh.topology()["duplicates"] == 1
    with pytest.raises(ValueError, match="conflicting"):
        TetrahedralMesh(points=points, cells=cells, labels=[0, 1, 1], names=("a", "b")).repaired()
    with pytest.raises(ValueError, match="collapsed"):
        TetrahedralMesh(points=points, cells=[[0, 1, 2, 5]]).repaired(weld=True)


def test_quadratic_certificate_and_repair():
    vertices = np.vstack((np.zeros(3), np.eye(3)))
    pairs = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
    points = np.vstack((vertices, vertices[pairs].mean(1)))
    grid = TetrahedralMesh(points=points, cells=[np.arange(10)])
    np.testing.assert_allclose(grid.jacobian_bounds(), 1)
    points[4, 0] = 0.1
    np.testing.assert_allclose(grid.jacobian_bounds(), [[-0.6, 2.6]])
    with pytest.raises(ValueError):
        grid.repair_curvature(max_shift=0.01)
    fixed = grid.repair_curvature(max_shift=0.21)
    assert fixed.jacobian_bounds().min() > 0 and grid.points[4, 0] == 0.1


def test_remesh_local():
    tetra = np.vstack((np.zeros(3), np.eye(3)))
    grid = TetrahedralMesh(points=np.vstack((tetra, tetra + 3)), cells=[[0, 1, 2, 3], [4, 5, 6, 7]])
    changed, parent, _ = grid.remesh_edit(nodes=[1], positions=[[1.5, 0, 0]])
    assert (parent == 1).sum() == 1
    assert changed.audit()["volume_m3"] == pytest.approx(2.5 / 6)
    with pytest.raises(ValueError):
        grid.remesh_edit(nodes=[1], positions=[[-1, 0, 0]])
