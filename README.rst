Scientific-Mesh
===============

|mps-pypi| |mps-downloads| |mps-pypi-release|

|mps-conda| |mps-conda-downloads| |mps-conda-release|

Generate, refine and audit linear tetrahedra in C++20 with NumPy. Exchange linear or quadratic meshes in metres.
Pass ``layers={"z_min": (1e-8, 1.3, 5)}`` to grade five wall layers
from 10 nm. For compatible Scientific-CAD solids, ``chord_error`` in metres
also refines coordinate slabs across spherical and cylindrical features.
Use remesh_edit for local linear changes and jacobian_bounds to certify curved tetrahedra. repair_curvature limits midpoint motion in metres.

|mps-docs| |mps-python|

Installation
------------

Requires Python ``>=3.12``.

**PyPI**

.. code-block:: bash

   python -m pip install Scientific-Mesh

**Conda · martinpdes channel**

.. code-block:: bash

   conda install -c martinpdes scientific-mesh

Documentation
-------------

Use the `Scientific-Mesh documentation <https://martinpdes.github.io/Scientific-Mesh/docs/latest/>`__ to work through
examples and look up the inputs and return values of individual functions.

Getting started
---------------

.. code-block:: console

   python -m pip install Scientific-Mesh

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

See ``examples/clearance.py`` for a 200 nm electrode gap using the native Scientific-CAD package.

On imported linear meshes, ``clean = mesh.repaired()`` removes identical
cells and unused nodes and corrects inverted corner ordering.
Use ``weld=True`` only for continuous interfaces. Coincident contact
nodes must stay independent. Rebuild selections after renumbering.

Contributing
------------

|mps-ci| |mps-coverage|

For an editable source installation:

.. code-block:: bash

   git clone https://github.com/MartinPdeS/Scientific-Mesh.git
   cd Scientific-Mesh
   python -m pip install -e .

For development setup, tests, and pull requests, see the `contributing guide <https://github.com/MartinPdeS/Scientific-Mesh/blob/HEAD/CONTRIBUTING.md>`__.

Contact
-------

For questions, contact Martin Poinsinet de Sivry-Houle.

License
-------

Scientific-Mesh is licensed under `MIT <https://github.com/MartinPdeS/Scientific-Mesh/blob/HEAD/LICENSE>`__.

.. |mps-python| image:: https://img.shields.io/pypi/pyversions/scientific-mesh.svg?style=flat&labelColor=282D35&logoColor=white&label=Python&logo=python&color=505E70
   :height: 22px
   :alt: Supported Python versions
   :target: https://pypi.org/project/scientific-mesh/

.. |mps-pypi| image:: https://img.shields.io/pypi/v/scientific-mesh.svg?style=flat&labelColor=282D35&logoColor=white&label=PyPI&logo=pypi&color=23679C
   :width: 110px
   :height: 22px
   :alt: PyPI version
   :target: https://pypi.org/project/scientific-mesh/

.. |mps-downloads| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fpepy.tech%2Fbadge%2Fscientific-mesh&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Total+downloads&logo=simpleanalytics&color=23679C
   :width: 165px
   :height: 22px
   :alt: Total PyPI downloads
   :target: https://pepy.tech/projects/scientific-mesh

.. |mps-pypi-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fpypi.org%2Frss%2Fproject%2Fscientific-mesh%2Freleases.xml&query=substring%28%2Frss%2Fchannel%2Fitem%5B1%5D%2FpubDate%2C+6%2C+11%29&style=flat&labelColor=282D35&logoColor=white&label=Released&logo=pypi&color=23679C
   :width: 167px
   :height: 22px
   :alt: Latest PyPI release date
   :target: https://pypi.org/project/scientific-mesh/#history

.. |mps-docs| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/Scientific-Mesh/deploy_documentation.yml?style=flat&labelColor=282D35&logoColor=white&label=Docs&logo=readthedocs
   :height: 22px
   :alt: Documentation
   :target: https://martinpdes.github.io/Scientific-Mesh/docs/latest/

.. |mps-ci| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/Scientific-Mesh/tests.yml?style=flat&labelColor=282D35&logoColor=white&label=Tests&logo=githubactions
   :height: 22px
   :alt: Tests
   :target: https://github.com/MartinPdeS/Scientific-Mesh/actions/workflows/tests.yml

.. |mps-coverage| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FScientific-Mesh%2Fpython-coverage-comment-action-data%2Fbadge.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Coverage&logo=codecov&color=505E70
   :height: 22px
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/Scientific-Mesh/blob/python-coverage-comment-action-data/htmlcov/index.html

.. |mps-conda| image:: https://img.shields.io/conda/vn/martinpdes/scientific-mesh?style=flat&labelColor=282D35&logoColor=white&label=Conda&logo=anaconda&color=286A50
   :width: 110px
   :height: 22px
   :alt: Conda version
   :target: https://anaconda.org/martinpdes/scientific-mesh

.. |mps-conda-downloads| image:: https://img.shields.io/conda/dn/martinpdes/scientific-mesh?style=flat&labelColor=282D35&logoColor=white&label=Total+downloads&logo=simpleanalytics&color=286A50
   :width: 165px
   :height: 22px
   :alt: Total Conda downloads
   :target: https://anaconda.org/martinpdes/scientific-mesh

.. |mps-conda-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fanaconda.org%2Fmartinpdes%2Fscientific-mesh%2Fbadges%2Flatest_release_date.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Released&logo=anaconda&color=286A50
   :width: 167px
   :height: 22px
   :alt: Latest Conda release date
   :target: https://anaconda.org/martinpdes/scientific-mesh
