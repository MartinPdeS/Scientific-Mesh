Scientific Mesh
===============

Exchange and audit conforming tetrahedral meshes in SI units.

Pass SI coordinates and zero-based connectivity. Quadratic cells use edge order 01, 12, 20, 03, 13, 23. Quality and volume use corner geometry only. The audit cannot certify curved elements or detect arbitrary self-intersections.

.. code-block:: python

   import numpy as np
   from scientific_mesh import TetrahedralMesh

   points = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]]) * 1e-6
   mesh = TetrahedralMesh(points=points, cells=[[0,1,2,3]])
   print(mesh.audit())
