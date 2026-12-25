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

Checking imported connectivity
------------------------------

Run ``mesh.topology()`` before assembly. Inspect the returned counts for
duplicate cells, repeated vertices, interfaces, nonmanifold faces and
neighbors on the same side of a face. Quadratic edges must agree on
their midpoint node. This requires a sorted table of four faces per cell.
Check ``mesh.audit()`` separately for small volumes and low quality.
Coincident boundaries with distinct node IDs can escape these checks.

Use mesh.refine(marked=mesh.mark(residual=r, adjoint=z)) to bisect selected edges across material interfaces. Supply lengths in metres to favor an axis. The result contains the refined mesh, parent cell indices and the two endpoints of each added node. Only conforming linear inputs are supported. Refine the original geometry separately for curved interfaces.

Layered solids
--------------

Use TetrahedralMesh.extrude with planar points, triangles and increasing
heights in metres. For a 100 µm channel, heights of 0, 1, 5, 20, 50, 80,
95, 99 and 100 µm refine both walls. Each triangle becomes three tetrahedra
per interval. Keep the lateral spacing small enough for acceptable aspect
ratios. Supply labels per interval and triangle for thin coatings.
