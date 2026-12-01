"""Certifies a B-spline's clearance from mapped obstacles and picks the spline the drone may fly.

By the convex hull property speed never exceeds L, the largest derivative control-point norm,
so between samples h s apart with clearances a and b, clearance stays above (a + b - L * h) / 2."""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

# The nearest point of a voxel lies at most half its space diagonal closer than its centre.
VOXEL_HALF_DIAGONAL_FACTOR = math.sqrt(3.0) / 2.0

# Past this many samples h widens, which keeps the certificate sound, only more conservative.
MAX_SAMPLES = 20000


class OccupancyIndex:
    """Nearest-occupied-voxel lookup over the voxel centres of the planner's occupancy map."""

    def __init__(self, voxel_centres: np.ndarray, voxel_size_m: float):
        centres = np.asarray(voxel_centres, dtype=float).reshape(-1, 3)
        self._tree = cKDTree(centres) if len(centres) else None
        self._voxel_half_diagonal_m = VOXEL_HALF_DIAGONAL_FACTOR * voxel_size_m

    def clearance_at(self, points: np.ndarray) -> np.ndarray:
        """A lower bound on each point's distance to the surface of the nearest occupied voxel."""

        points = np.asarray(points, dtype=float).reshape(-1, 3)

        if self._tree is None:
            return np.full(len(points), math.inf)

        distances, _ = self._tree.query(points)

        return distances - self._voxel_half_diagonal_m


class CandidateSpline(NamedTuple):
    control_points: np.ndarray
    knots: np.ndarray
    degree: int


class GuardVerdict(NamedTuple):
    label: str
    spline: CandidateSpline
    certified_clearance_m: float


def speed_bound(spline: CandidateSpline) -> float:
    """The largest norm of the derivative control points, which no speed on the curve exceeds."""

    degree = spline.degree
    points = np.asarray(spline.control_points, dtype=float)
    knots = np.asarray(spline.knots, dtype=float)
    point_count = len(points)
    if point_count < 2:
        return 0.0

    steps = points[1:] - points[:-1]
    spans = knots[degree + 1 : degree + point_count] - knots[1:point_count]
    step_lengths = np.linalg.norm(steps, axis=1)
    if np.any((spans <= 0.0) & (step_lengths > 0.0)):
        return math.inf

    safe_spans = np.where(spans > 0.0, spans, 1.0)

    return float(np.max(degree * step_lengths / safe_spans))


def certified_clearance(
    spline: CandidateSpline,
    occupancy: OccupancyIndex,
    sample_step_m: float,
) -> float:
    """A clearance from mapped obstacles that holds over the whole curve, not only at samples."""

    degree = spline.degree
    points = np.asarray(spline.control_points, dtype=float)
    knots = np.asarray(spline.knots, dtype=float)
    start_s = knots[degree]
    end_s = knots[len(points)]
    duration_s = end_s - start_s
    max_speed_mps = speed_bound(spline)
    if math.isinf(max_speed_mps):
        return -math.inf

    curve = BSpline(knots, points, degree)

    if duration_s <= 0.0 or max_speed_mps == 0.0:
        return float(np.min(occupancy.clearance_at(curve(np.array([start_s])))))

    sample_count = math.ceil(max_speed_mps * duration_s / sample_step_m) + 1
    sample_count = max(2, min(sample_count, MAX_SAMPLES))
    times = np.linspace(start_s, end_s, sample_count)
    sample_spacing_s = duration_s / (sample_count - 1)
    sample_clearances = occupancy.clearance_at(curve(times))
    between_samples = (
        sample_clearances[:-1] + sample_clearances[1:] - max_speed_mps * sample_spacing_s
    ) / 2.0

    return float(min(np.min(sample_clearances), np.min(between_samples)))


def start_position(spline: CandidateSpline) -> np.ndarray:
    knots = np.asarray(spline.knots, dtype=float)
    curve = BSpline(knots, np.asarray(spline.control_points, dtype=float), spline.degree)

    return curve(knots[spline.degree])


def _shrunk_towards(
    adjusted: CandidateSpline,
    planner: CandidateSpline,
    fraction: float,
) -> CandidateSpline:
    planner_points = np.asarray(planner.control_points, dtype=float)
    adjusted_points = np.asarray(adjusted.control_points, dtype=float)

    return adjusted._replace(
        control_points=planner_points + fraction * (adjusted_points - planner_points),
    )


def choose_spline(
    adjusted: CandidateSpline,
    planner: CandidateSpline,
    hold_position: np.ndarray,
    occupancy: OccupancyIndex | None,
    required_clearance_m: float,
    shrink_fractions: Sequence[float],
    sample_step_m: float,
) -> GuardVerdict:
    """The first spline that clears the map by `required_clearance_m`, else a hold in place.

    Tried in order: the cinematic adjustment, the adjustment shrunk towards the planner's spline
    by each of `shrink_fractions`, then the planner's own spline. With no map nothing can be
    certified, so the drone holds.
    """

    hold = planner._replace(
        control_points=np.tile(
            np.asarray(hold_position, dtype=float),
            (len(planner.control_points), 1),
        ),
    )

    if occupancy is None:
        return GuardVerdict('hold_no_map', hold, math.nan)

    candidates = [('adjusted', adjusted)]

    if np.shape(adjusted.control_points) == np.shape(planner.control_points):
        candidates += [
            (f'shrunk_{fraction:g}', _shrunk_towards(adjusted, planner, fraction))
            for fraction in shrink_fractions
        ]

    candidates.append(('planner', planner))

    for label, candidate in candidates:
        clearance_m = certified_clearance(candidate, occupancy, sample_step_m)
        if clearance_m >= required_clearance_m:
            return GuardVerdict(label, candidate, clearance_m)

    return GuardVerdict('hold', hold, float(occupancy.clearance_at(hold_position)[0]))
