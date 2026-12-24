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
