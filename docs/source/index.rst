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
Use ``triangulate`` for planar constraints and ``fill_planar`` for graded
interior sizing. Use ``tetrahedralize`` for prescribed triangular surfaces
and seed-based material regions. Recovery is bounded and may fail.
Use ``generate`` with named solids for implicit material interfaces.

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

Unstructured sections
---------------------

The segment indices below isolate a square channel. The seed retains
the surrounding material. To fill both regions, add a second named
seed inside the channel.

.. code-block:: python

   import numpy as np
   from scientific_mesh import fill_planar, TetrahedralMesh

   xy = np.array([[0,0],[1,0],[1,1],[0,1],[.3,.3],[.7,.3],[.7,.7],[.3,.7]]) * 1e-3
   loop = [[4,5],[5,6],[6,7],[7,4]]
   points, triangles, labels = fill_planar(
       points=xy, segments=loop, spacing=90e-6,
       regions={"wall": [0.1e-3,0.2e-3]},
   )
   mesh = TetrahedralMesh.extrude(
       points=points, triangles=triangles, labels=labels,
       names=("wall",), heights=np.linspace(0, 0.5e-3, 7),
   )
   print(mesh.audit()["volume_m3"])  # 4.2e-10

Supply straight noncrossing segments, split at every junction. For
unstructured volumes pass a closed triangular surface, interior sizing
points and one seed per connected material to ``tetrahedralize``. The
mesher attempts to recover missing faces by shared edge insertion,
then retries poor cavities with extra interior points. Both steps have
finite budgets. Exact predicate fallbacks apply to Delaunay decisions.
Seed location, midpoint coordinates and quality use floating point.
Check topology, component volume and minimum ratio before solving.

For a linear mesh with M elements, ``adapt`` takes an (M,3,3) positive
definite metric in inverse square metres. Use eigenvectors for the
desired directions and inverse squared target lengths as eigenvalues.
Each round splits overlong edges across their whole star. Children
inherit the original tensor. Recompute the field between solves.
``coarsen`` can remove a four-cell interior star in a single material.
``wall_layers`` sweeps a consistently wound surface along averaged normals.
It rejects local foldover. Check distant surface collisions separately.

Acceptance studies
------------------

Run these commands from the Scientific-Mesh checkout. External mesher
bindings are optional and used only by the selected comparison.
The STEP study uses the ten synthetic files from a sibling
OptiFEM-Benchmarks checkout and writes ten additional assemblies in
a temporary directory. Gmsh imports STEP and samples edges. Scientific-Mesh
triangulates the shared profile and generates the volume.

.. code-block:: console

   python tools/compare_meshers.py native --output native.csv
   python tools/compare_meshers.py recovery --output recovery.csv
   python tools/compare_meshers.py tetgen --output tetgen.csv
   python tools/compare_meshers.py gmsh --output gmsh.csv
   python tools/compare_meshers.py netgen --output netgen.csv
   python tools/assembly_studies.py --output assembly.csv

Each backend sees ten profile families at ten aspect ratios.
The native sweep uses the common end triangulation. Recovery starts
from the surface triangles. The other generators have different
policies for adding nodes. Times exclude initial profile construction
and final audits. Peak RSS includes previous cases and imports.
These results do not predict performance on arbitrary assemblies.
In the OptiFEM checkout run ``python validation/mesh_physics.py``
for ten analytical studies at three resolutions.

Interpreting the measurements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A local development run on Apple Silicon with CPython 3.13 produced
the following results. Each timing is the median across 100 small
profiles from ten families, with one run per profile. All five paths
passed the relative volume tolerance of 1e-8 with no cells below a
mean ratio of 0.1.

.. list-table::
   :header-rows: 1

   * - Volume generation
     - Median time (ms)
   * - Scientific-Mesh sweep
     - 0.049
   * - Scientific-Mesh facet recovery
     - 3.839
   * - Gmsh 4.15.2
     - 0.886
   * - TetGen Python binding 0.8.4
     - 0.155
   * - Netgen 6.2.2608
     - 3.610

The sweep benefits from a known axis and a prepared triangulation.
Facet recovery took longer than all three comparison generators on
these inputs. Repeat measurements on your own model before choosing
a generation strategy.

For the 20 STEP stacks, finer sampling of circular edges reduced the
worst relative volume error from 0.2853% to 0.0685%. The total cell
count rose from 1,689,480 to 3,213,768. The current script requires
relative volume error below 0.1%, the expected number of shared
interface triangles, valid topology, positive cells and fewer than
0.01% of cells below a mean ratio of 0.1. Volume agreement alone
cannot establish local boundary accuracy or field convergence.
