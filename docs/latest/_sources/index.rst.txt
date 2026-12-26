Scientific Mesh
===============

Generate, refine and audit linear tetrahedra in C++20 with NumPy. Exchange linear or quadratic meshes in metres.

Mesh a sphere of radius 1 µm from a signed field. Compare its volume
with the analytical result and halve the spacing to assess convergence.

.. code-block:: python

   import numpy as np
   from scientific_mesh import LevelSet, generate

   radius = 1e-6
   bead = LevelSet(bounds=((-radius,) * 3, (radius,) * 3),
                   function=lambda p: np.linalg.norm(p, axis=1) - radius)
   for intervals in (6, 12, 24):
       mesh = generate(regions={"bead": bead}, spacing=2 * radius / intervals)
       volume = mesh.audit()["volume_m3"]
       print(intervals, abs(volume / (4 * np.pi * radius**3 / 3) - 1))

For a point cloud, ``delaunay(points=xyz)`` fills the convex hull.
It scans all cells per insertion and suits small clouds. Holes, material
boundaries and prescribed facets require a different representation.
Use ``generate`` with named solids for material interfaces.

Resolving a 200 nm electrode clearance
--------------------------------------

Install the native Scientific-CAD package alongside Scientific-Mesh.
Both libraries use SI coordinates. Later solids replace earlier materials.
The oxide should occupy 1.65 µm³ and each electrode 0.175 µm³.

.. literalinclude:: ../../examples/clearance.py
   :language: python

Pass the resulting mesh to ``OptiFEM.from_tetrahedra(mesh=mesh, check_topology=True)``
when using OptiFEM. No Gmsh session is needed.

Axis-aligned box faces are inserted as grid planes. The gap setting
subdivides separations between bounding boxes that overlap transversely.
These planes span the domain, so a small gap can increase the total cost.
Set ``max_cells`` to limit intermediate cells, including empty space.
A three-component spacing sets separate axis limits. Extra planes can
resolve a boundary layer, for example ``planes=((), (), (5e-9, 15e-9))``.
Use ``workers`` for parallel grid slabs. Optional ``optimize`` passes smooth
interior vertices while holding exterior and material interfaces fixed.
Other planes may move. Set ``minimum_quality`` to reject a low mean ratio.

Curved boundaries use linear interpolation at shared edge crossings.
The sphere example gives about 5.68%, 1.40% and 0.35% relative volume
error. Thin features without sign changes can disappear. Refine and
check material volumes and solution convergence for each model.

Imported meshes
---------------

Pass SI coordinates and zero-based connectivity to ``TetrahedralMesh``.
Quadratic cells use edge order 01, 12, 20, 03, 13, 23. Quality and volume
use corner geometry only. The audit cannot certify curved elements or
detect arbitrary self-intersections.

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


Geometry edits
--------------

Use remesh_edit for local linear changes and jacobian_bounds to certify curved tetrahedra. repair_curvature limits midpoint motion in metres.
