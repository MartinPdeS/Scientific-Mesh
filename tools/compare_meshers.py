"""Measure four volume generators on the same 100 extruded profiles.

Run one backend per fresh process. Times exclude common input creation and
audit. RSS is the process high-water mark including imports and previous
cases. The methods have different refinement policies; compare cell counts
and shape errors with timings. No external mesher is a runtime dependency.
"""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from scientific_mesh import TetrahedralMesh, triangulate, tetrahedralize

if sys.platform != "win32":
    import resource

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("backend", choices=["native", "tetgen", "netgen", "gmsh", "recovery"])
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--count", type=int, default=100)
args = parser.parse_args()
if args.backend == "tetgen":
    import tetgen
elif args.backend == "netgen":
    from netgen.meshing import Mesh, MeshPoint, FaceDescriptor, Pnt, Element2D
elif args.backend == "gmsh":
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)

failed = 0
with args.output.open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["case", "backend", "cells", "seconds", "process_peak_mib", "relative_volume_error", "minimum_ratio", "below_0.1", "invalid", "status"])
    for case in range(args.count):
        variant, family = divmod(case, 10)
        name = ("flange", "elbow", "fork", "taper", "fin", "cross", "gear", "housing", "wedge", "notch")[family]
        theta = np.arange(16) * np.pi / 8
        radius = np.where(np.arange(16) % 2, 0.64, 1.0)
        profiles = [
            np.column_stack((np.cos(theta), np.sin(theta))),
            [[0, 0], [2, 0], [2, 0.45], [0.5, 0.45], [0.5, 2], [0, 2]],
            [[0, 0], [2, 0], [2, 2], [1.55, 2], [1.55, 0.6], [0.45, 0.6], [0.45, 2], [0, 2]],
            [[0, 0], [1, 0.35], [2, 0.35], [2, 0.65], [1, 0.65], [0, 1]],
            [[0, 0], [2, 0], [2, 0.3], [1.3, 0.3], [1.3, 1.7], [0.7, 1.7], [0.7, 0.3], [0, 0.3]],
            [[0.6, 0], [1.4, 0], [1.4, 0.6], [2, 0.6], [2, 1.4], [1.4, 1.4], [1.4, 2], [0.6, 2], [0.6, 1.4], [0, 1.4], [0, 0.6], [0.6, 0.6]],
            np.column_stack((radius * np.cos(theta), radius * np.sin(theta))),
            [[0, 0.4], [0.4, 0], [1.6, 0], [2, 0.4], [2, 1.6], [1.6, 2], [0.4, 2], [0, 1.6]],
            [[0, 0], [2, 0], [0, 1]],
            [[0, 0], [2, 0], [2, 1], [1.25, 1], [1, 0.55], [0.75, 1], [0, 1]],
        ]
        xy = np.array(profiles[family], float) * [1, 0.7 + 0.07 * variant]
        height = 0.25 + 0.08 * variant
        end = np.roll(xy, -1, axis=0)
        exact = height * 0.5 * np.sum(xy[:, 0] * end[:, 1] - xy[:, 1] * end[:, 0])
        n = len(xy)
        segments = np.column_stack((np.arange(n), np.roll(np.arange(n), -1)))
        center = (xy[0] + end[0]) * 0.5
        normal = np.array([xy[0, 1] - end[0, 1], end[0, 0] - xy[0, 0]])
        seed = center + 0.01 * normal
        key = f"{name}-{variant + 1:02d}"
        try:
            triangles, _ = triangulate(points=xy, segments=segments, regions={"body": seed})
            points = np.vstack([np.column_stack((xy, np.full(n, z))) for z in [0, height]])
            faces = list(triangles[:, ::-1]) + list(triangles + n)
            for a, b in segments:
                if a < b:
                    faces.extend([[a, b, b + n], [a, b + n, a + n]])
                else:
                    faces.extend([[a, b, a + n], [b, b + n, a + n]])
            faces = np.asarray(faces, dtype=np.int32)
            start = perf_counter()
            if args.backend == "native":
                mesh = TetrahedralMesh.extrude(points=xy, triangles=triangles, heights=[0, height])
            elif args.backend == "recovery":
                mesh = tetrahedralize(points=points, facets=faces, regions={"body": [*seed, 0.45 * height]}, max_cells=4000)
            elif args.backend == "tetgen":
                nodes, cells, *_ = tetgen.TetGen(points, faces).tetrahedralize(quiet=True, quality=False, nobisect=True)
                mesh = TetrahedralMesh(points=nodes, cells=cells)
            elif args.backend == "netgen":
                volume = Mesh(dim=3)
                boundary = volume.Add(FaceDescriptor(surfnr=1, domin=1, domout=0, bc=1))
                ids = [volume.Add(MeshPoint(Pnt(*point))) for point in points]
                for face in faces:
                    volume.Add(Element2D(boundary, [ids[node] for node in face]))
                volume.GenerateVolumeMesh(maxh=3.0)
                nodes = np.asarray([node.p for node in volume.Points()])
                cells = np.asarray([[v.nr - 1 for v in element.vertices] for element in volume.Elements3D()])
                mesh = TetrahedralMesh(points=nodes, cells=cells)
            else:
                gmsh.clear()
                gmsh.model.add("profile")
                surface = gmsh.model.addDiscreteEntity(2)
                gmsh.model.mesh.addNodes(2, surface, np.arange(len(points)) + 1, points.ravel())
                gmsh.model.mesh.addElementsByType(surface, 2, [], faces.ravel() + 1)
                gmsh.model.geo.addVolume([gmsh.model.geo.addSurfaceLoop([surface])])
                gmsh.model.geo.synchronize()
                gmsh.model.mesh.generate(3)
                mesh = TetrahedralMesh.from_gmsh(model=gmsh.model)
            elapsed = perf_counter() - start
            peak = None if sys.platform == "win32" else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
            # Readers differ in orientation conventions. Count zero volumes
            # and neighbor overlaps independently of the ordering convention.
            report = mesh.audit()
            invalid = report["degenerate"] + int(not mesh.topology()["valid"])
            error = abs(report["volume_m3"] / exact - 1)
            failed += int(bool(invalid or error >= 1e-8 or report["poor"] / len(mesh.cells) >= 1e-4))
            writer.writerow([key, args.backend, len(mesh.cells), elapsed, peak, error, report["minimum_ratio"], report["poor"], invalid, "invalid" if invalid or error >= 1e-8 else "quality" if report["poor"] / len(mesh.cells) >= 1e-4 else "pass"])
        except Exception as exc:
            failed += 1
            writer.writerow([key, args.backend, *[""] * 7, str(exc)[:160]])
        output.flush()
if args.backend == "gmsh":
    gmsh.finalize()

if failed:
    raise SystemExit(f"{failed} profiles missed acceptance targets. Inspect {args.output}.")
