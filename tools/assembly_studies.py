"""Audit 20 synthetic STEP stacks using Gmsh for OCC import and edge sampling.

The fixtures are known X-directed prisms with identical adjoining sections.
This benchmark deliberately does not infer a sweep from arbitrary CAD.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import gmsh
import numpy as np
from scientific_mesh import TetrahedralMesh, fill_planar

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fixtures", type=Path, default=Path(__file__).resolve().parents[2] / "OptiFEM-Benchmarks" / "optifem_benchmarks")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.option.setNumber("General.NumThreads", 1)
model = gmsh.model
occ = model.occ
failed = 0
with TemporaryDirectory() as temp, args.output.open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["case", "parts", "cells", "seconds", "relative_volume_error", "interfaces", "minimum_ratio", "below_0.1", "status"])
    for case in range(1, 21):
        try:
            path = args.fixtures / ("bored.step" if case == 1 else f"C{case:02d}.step")
            if case > 10:
                path = Path(temp) / f"C{case}.step"
                gmsh.clear()
                model.add("coolant")
                # Multichannel cold plates and perforated cylindrical spacers, in mm.
                count = case - 8
                for part in range(3):
                    x = part * 0.5
                    body = occ.addBox(x, -1, -1, 0.5, 2, 2) if case % 2 else occ.addCylinder(x, 0, 0, 0.5, 0, 0, 1)
                    tools = [(3, occ.addCylinder(x - 0.1, 0, 0, 0.7, 0, 0, 0.27))]
                    for theta in 2 * np.pi * np.arange(count) / count:
                        tools.append((3, occ.addCylinder(x - 0.1, 0.64 * np.cos(theta), 0.64 * np.sin(theta), 0.7, 0, 0, min(0.17, 0.95 / count))))
                    occ.cut([(3, body)], tools)
                occ.synchronize()
                gmsh.write(str(path))
            gmsh.clear()
            model.add("imported")
            start = perf_counter()
            solids = occ.importShapes(str(path))
            occ.synchronize()
            exact = sum(occ.getMass(*solid) for solid in solids)
            solids.sort(key=lambda s: occ.getCenterOfMass(*s)[0])
            ends = [occ.getCenterOfMass(*s)[0] for s in solids]
            planes = sorted({round(occ.getCenterOfMass(*face)[0], 9) for solid in solids for face in model.getBoundary([solid], oriented=False) if model.getType(*face) == "Plane" and abs(model.getNormal(face[1], [0.0, 0.0])[0]) > 0.999999})
            if len(planes) != len(ends) + 1:
                raise ValueError("Unexpected stack thicknesses")
            gmsh.option.setNumber("Mesh.MeshSizeMax", 0.06)
            gmsh.option.setNumber("Mesh.MinimumCirclePoints", 36)
            for _, curve in model.getEntities(1):
                if model.getType(1, curve) == "Circle":
                    model.mesh.setTransfiniteCurve(curve, max(49, 1 + int(np.ceil(occ.getMass(1, curve) / 0.029))))
            model.mesh.generate(1)
            front = [face for face in model.getBoundary([solids[0]], oriented=False) if abs(occ.getCenterOfMass(*face)[0] - planes[0]) < 1e-8]
            edges = np.concatenate([model.mesh.getElements(*edge)[2][0].reshape(-1, 2) for edge in model.getBoundary(front, oriented=False)])
            tags, inverse = np.unique(edges, return_inverse=True)
            segments = inverse.reshape(-1, 2)
            xy = np.asarray([model.mesh.getNode(int(tag))[0][1:] for tag in tags])
            # Restrict triangles to the even-odd polygon, including all holes.
            sizes = np.full(len(xy), 0.075)
            np.minimum.at(sizes, segments.ravel(), np.repeat(np.linalg.norm(xy[segments[:, 1]] - xy[segments[:, 0]], axis=1) * 1.25, 2))
            xy, triangles, _ = fill_planar(points=xy, segments=segments, spacing=sizes, rounds=8, max_cells=10000)
            y, z = xy[triangles].mean(axis=1).T
            keep = np.zeros(len(y), bool)
            for (a, b), (c, d) in xy[segments]:
                if b != d:
                    keep ^= ((b > z) != (d > z)) & (y < a + (c - a) * (z - b) / (d - b))
            triangles = triangles[keep]
            heights = np.unique(np.concatenate([np.linspace(a, b, 9) for a, b in zip(planes, planes[1:])]))
            labels = np.repeat(np.arange(len(solids)), 8)
            mesh = TetrahedralMesh.extrude(points=xy * 1e-3, triangles=triangles, heights=heights * 1e-3, labels=labels[:, None], names=tuple(map(str, solids)))
            elapsed = perf_counter() - start
            report = mesh.audit()
            topology = mesh.topology()
            error = abs(report["volume_m3"] / (exact * 1e-9) - 1)
            valid = topology["valid"] and topology["interfaces"] == len(triangles) * (len(solids) - 1) and not report["degenerate"] and not report["negative"] and error < 0.001
            failed += int(not valid or report["poor"] / len(mesh.cells) >= 1e-4)
            writer.writerow([case, len(solids), len(mesh.cells), elapsed, error, topology["interfaces"], report["minimum_ratio"], report["poor"], "invalid" if not valid else "quality" if report["poor"] / len(mesh.cells) >= 1e-4 else "pass"])
        except Exception as exc:
            failed += 1
            writer.writerow([case, *[""] * 7, str(exc)[:160]])
        output.flush()
gmsh.finalize()

if failed:
    raise SystemExit(f"{failed} assemblies missed acceptance targets. Inspect {args.output}.")
