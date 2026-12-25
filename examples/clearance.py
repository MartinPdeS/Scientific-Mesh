"""Fit two electrodes separated by 200 nm, using the native Scientific-CAD package."""

import numpy as np
from scientific_cad import box
from scientific_mesh import generate

micrometre = 1e-6
oxide = box(origin=(0, 0, 0), size=(2e-6, 1e-6, 1e-6))
bias = box(origin=(0.2e-6, 0.25e-6, 0.25e-6), size=(0.7e-6, 0.5e-6, 0.5e-6))
ground = bias.translated(offset=(0.9e-6, 0, 0))
mesh = generate(regions={"oxide": oxide, "bias": bias, "ground": ground}, spacing=0.25e-6, gap_intervals=3)
vertices = mesh.points[mesh.cells] / micrometre
volumes = np.linalg.det(vertices[:, 1:] - vertices[:, :1]) / 6
for name, volume in zip(mesh.names, np.bincount(mesh.labels, weights=volumes)):
    print(f"{name}: {volume:.6f} µm³")
print(mesh.topology())
