"""Verify installed distribution metadata and imports."""

from importlib.metadata import version
import scientific_mesh

assert scientific_mesh.__version__ == version("Scientific-Mesh")
assert scientific_mesh.TetrahedralMesh
assert scientific_mesh.delaunay(points=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]).audit()["negative"] == 0
