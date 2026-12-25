"""Generate conforming linear meshes from implicit regions."""

from dataclasses import dataclass
from collections.abc import Callable
import numpy as np
from . import _native
from .model import TetrahedralMesh


@dataclass(frozen=True, slots=True, kw_only=True)
class LevelSet:
    """Supply a vectorized implicit region without a CAD dependency.

    Parameters
    ----------
    bounds : array_like, shape (2,3)
        Lower and upper bounding corners in metres.
    function : callable
        Maps (N,3) coordinates in metres to (N,) signed values in metres,
        negative inside. Must be defined throughout the combined domain.
    """

    bounds: tuple
    function: Callable
    planes = ((), (), ())
    rectilinear = False

    def field(self, *, points):
        """Evaluate the scalar field at N Cartesian points in metres."""
        values = np.asarray(self.function(points))
        if values.dtype.kind not in "iuf" or values.shape != (len(points),):
            raise ValueError("Expected one real field value per point.")
        return values


def generate(*, regions, spacing, gap_intervals=1, chord_error=None, layers=None, planes=((), (), ()), max_cells=2_000_000, minimum_quality=0.0, workers=1, optimize=0):
    """Fit linear tetrahedra to named solids or LevelSet objects.

    Parameters
    ----------
    regions : mapping
        Nonempty region names mapped to Scientific-CAD solids or LevelSet
        instances in metres. Later entries replace earlier material.
    spacing : float or sequence of three floats
        Maximum background axis spacing in metres.
    gap_intervals : int
        Minimum intervals between separated bounding boxes with positive
        overlap on both transverse axes. This is exact for aligned boxes.
    chord_error : float, optional
        Circular sagitta target in metres for Scientific-CAD sizing windows.
        Refines coordinate slabs across curved primitives. Verify the actual
        interpolation error separately. Requires compatible CAD solids.
    layers : mapping, optional
        Outer box sides such as "z_min" mapped to (first thickness in
        metres, growth factor, count). Geometric layers insert grid planes
        before fitting. Other constraints may subdivide each layer.
    planes : sequence of three sequences
        Extra x, y and z coordinates in metres, e.g. boundary layers.
    max_cells : int
        Limit on intermediate and final tetrahedra, including empty space.
    minimum_quality : float
        Reject meshes below this minimum mean ratio in [0,1].
    workers : int
        Threads for independent background grid slabs (1 to 64).
    optimize : int
        Interior smoothing passes (0 to 100). Exterior and material
        interfaces remain fixed. Other grid planes may move.

    Returns
    -------
    TetrahedralMesh
        SI coordinates and shared linear interfaces. Curved interfaces
        use linear edge interpolation. Features without sign changes can
        be missed. Refine and verify topology and volume before solving.
    """
    if type(workers) is not int or type(optimize) is not int:
        raise ValueError("Expected integer workers and optimization passes.")
    if not regions or any(not isinstance(key, str) or not key.strip() for key in regions):
        raise ValueError("Provide named solids.")
    if type(max_cells) is not int or not 6 <= max_cells <= 100_000_000 or type(gap_intervals) is not int or not 1 <= gap_intervals <= max_cells:
        raise ValueError("Invalid cell budget or gap intervals.")
    steps = np.asarray(spacing, dtype=float)
    if steps.ndim == 0:
        steps = np.repeat(steps, 3)
    if steps.shape != (3,) or not np.all(np.isfinite(steps) & (steps > 0)) or not 0 <= minimum_quality <= 1 or len(planes) != 3:
        raise ValueError("Check spacing, planes and quality.")
    solids = tuple(regions.values())
    bounds = np.asarray([s.bounds for s in solids], dtype=float)
    if bounds.shape != (len(solids), 2, 3) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("Expected finite lower and upper bounds.")
    lower, upper = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    windows = ((), (), ())
    if chord_error is not None:
        if not all(hasattr(solid, "sizing_windows") for solid in solids):
            raise ValueError("Curvature sizing requires CAD solids with sizing windows.")
        hints = [solid.sizing_windows(chord_error=chord_error) for solid in solids]
        windows = tuple(tuple(item for hint in hints for item in hint[axis]) for axis in range(3))
    layer_planes = [[], [], []]
    thickness = np.zeros(3)
    for side, (first, growth, count) in ({} if layers is None else layers).items():
        if side not in {f"{axis}_{end}" for axis in "xyz" for end in ("min", "max")}:
            raise ValueError("Use x_min, x_max, y_min, y_max, z_min or z_max.")
        if type(count) is not int or not 1 <= count <= min(1024, max_cells // 6) or not np.isfinite([first, growth]).all() or first <= 0 or growth < 1:
            raise ValueError("Check first layer thickness, growth and count.")
        axis = "xyz".index(side[0])
        sign = 1 if side.endswith("min") else -1
        position = lower[axis] if sign == 1 else upper[axis]
        step = first
        for _ in range(count):
            thickness[axis] += step
            if thickness[axis] >= upper[axis] - lower[axis] or position + sign * step == position:
                raise ValueError("Layers overlap or cannot be resolved.")
            position += sign * step
            layer_planes[axis].append(position)
            step *= growth
    axes = []
    total = 6
    for axis, step in enumerate(steps):
        pins = set(planes[axis]).union(layer_planes[axis])
        for start, end, target in windows[axis]:
            pins.update((start, end))
        if any(not lower[axis] <= x <= upper[axis] for x in pins):
            raise ValueError("Plane outside the mesh domain.")
        pins.update((lower[axis], upper[axis]))
        for solid in solids:
            pins.update(x for x in solid.planes[axis] if lower[axis] <= x <= upper[axis])
        if gap_intervals > 1:
            for start, end in bounds:
                for other_start, other_end in bounds:
                    overlap = np.minimum(end, other_end) - np.maximum(start, other_start)
                    if end[axis] < other_start[axis] and np.count_nonzero(overlap > 0) == 2:
                        if gap_intervals > max_cells // total:
                            raise ValueError("Gap exceeds cell budget.")
                        pins.update(np.linspace(end[axis], other_start[axis], gap_intervals + 1))
        ordered = sorted(pins)
        segments = []
        count = 0
        for a, b in zip(ordered, ordered[1:]):
            local_step = min((target for start, end, target in windows[axis] if start < b and end > a), default=step)
            ratio = float(b - a) / float(min(step, local_step))
            if ratio > max_cells // total:
                raise ValueError("Grid exceeds cell budget.")
            intervals = max(1, int(np.ceil(ratio - 8 * np.spacing(ratio))))
            count += intervals
            if count > max_cells // total:
                raise ValueError("Grid exceeds cell budget.")
            segments.append((a, b, intervals))
        total *= count
        axes.append(segments)
    coordinates = [np.concatenate([*(np.linspace(a, b, n, endpoint=False) for a, b, n in segments), [segments[-1][1]]]) for segments in axes]
    points, cells, labels = _native.generate(coordinates, solids, max_cells, workers, optimize)
    mesh = TetrahedralMesh(points=points, cells=cells, labels=labels, names=tuple(regions))
    if minimum_quality and mesh.audit()["minimum_ratio"] < minimum_quality:
        raise ValueError("Mesh falls below the requested minimum quality.")
    return mesh
