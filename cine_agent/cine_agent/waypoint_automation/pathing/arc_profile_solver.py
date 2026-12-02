"""Room-shaped filming arc: a distance from the subject at every angle around it.

The arc is r(psi), sampled every `angle_step_rad` around the subject at the anchors'
reference height, so it flies level while r changes; r is the 3D distance to the subject.
The reference height is where the anchors' mean elevation angle meets the distance the arc
would hold without obstacles, so an open room flies the same arc as a constant angle. Each angle's distance is limited by the subject floor (r_min) and
by walking outward until obstacle clearance drops below `obstacle_floor_m` (r_max). The
arc covers the longest run of feasible angles, and dynamic programming picks the
distances that minimise framing, push-in/pull-out, camera turn, wall, unknown-space and
deviation-from-previous-plan costs. See
docs/superpowers/specs/2026-11-28-environment-aware-arc-design.md.
"""

import dataclasses
import math

import numpy
from cine_config.constants import CinematicConstraints, UserRequestedParams, WaypointParams

from .clearance_field import ClearanceField

FLOAT_TOLERANCE = 1e-9


@dataclasses.dataclass(frozen=True)
class ArcProfileSettings:
    """Every number the solver uses; `from_constants` reads them from cine_config.

    `subject_clearance_m` is the minimum clearance plus the subject estimate margin, the
    gap required between the airframe and the subject's body (as path_builder's floor).
    """

    angle_step_rad: float
    radius_step_m: float
    dense_check_step_m: float
    obstacle_floor_m: float
    wall_band_outer_m: float
    radius_cap_m: float
    desired_distance_m: float
    framing_tolerance_m: float
    radial_speed_tolerance_mps: float
    turn_rate_tolerance_rps: float
    deviation_tolerance_m: float
    wall_penalty_weight: float
    unknown_penalty_fraction: float
    pan_rate_limit_rps: float
    max_speed_mps: float
    subject_radius_m: float
    subject_height_m: float
    airframe_radius_m: float
    subject_clearance_m: float
    subject_point_margin_m: float
    waypoint_spacing_m: float
    max_dense_check_reruns: int

    @classmethod
    def from_constants(cls, subject_radius_m=None, subject_height_m=None):
        """The subject's size defaults to the configured chair; a scenario passes its own."""

        params = WaypointParams

        if subject_radius_m is None:
            subject_radius_m = params.ARC_SUBJECT_RADIUS_M

        if subject_height_m is None:
            subject_height_m = params.ARC_SUBJECT_HEIGHT_M

        return cls(
            angle_step_rad=math.radians(float(params.ARC_PROFILE_ANGLE_STEP_DEG)),
            radius_step_m=float(params.ARC_PROFILE_RADIUS_STEP_M),
            dense_check_step_m=float(params.ARC_PROFILE_DENSE_CHECK_STEP_M),
            obstacle_floor_m=float(params.ARC_PROFILE_OBSTACLE_FLOOR_M),
            wall_band_outer_m=float(params.ARC_PROFILE_WALL_BAND_OUTER_M),
            radius_cap_m=float(params.CANDIDATE_RADIUS_RANGE_M[1]),
            desired_distance_m=float(UserRequestedParams.DESIRED_FOCUS_DISTANCE_M),
            framing_tolerance_m=float(params.ARC_PROFILE_FRAMING_TOLERANCE_M),
            radial_speed_tolerance_mps=float(params.ARC_PROFILE_RADIAL_SPEED_TOLERANCE_MPS),
            turn_rate_tolerance_rps=math.radians(float(params.ARC_PROFILE_TURN_RATE_TOLERANCE_DPS)),
            deviation_tolerance_m=float(params.ARC_PROFILE_DEVIATION_TOLERANCE_M),
            wall_penalty_weight=float(params.ARC_PROFILE_WALL_PENALTY_WEIGHT),
            unknown_penalty_fraction=float(params.ARC_PROFILE_UNKNOWN_PENALTY_FRACTION),
            pan_rate_limit_rps=float(params.ARC_PROFILE_PAN_RATE_LIMIT_RPS),
            max_speed_mps=float(CinematicConstraints().FOCUS_MAX_VELOCITY_MPS),
            subject_radius_m=float(subject_radius_m),
            subject_height_m=float(subject_height_m),
            airframe_radius_m=float(params.ARC_AIRFRAME_RADIUS_M),
            subject_clearance_m=float(params.ARC_MIN_SUBJECT_CLEARANCE_M)
            + float(params.ARC_SUBJECT_ESTIMATE_MARGIN_M),
            subject_point_margin_m=float(params.ARC_PROFILE_SUBJECT_POINT_MARGIN_M),
            waypoint_spacing_m=float(params.ARC_WAYPOINT_SPACING_M),
            max_dense_check_reruns=int(params.ARC_PROFILE_MAX_DENSE_CHECK_RERUNS),
        )

    def filming_speed_mps(self, radius_m):
        """min(pan rate x r, cap): the camera turns at v / r while orbiting."""

        return numpy.minimum(self.pan_rate_limit_rps * radius_m, self.max_speed_mps)


@dataclasses.dataclass(frozen=True)
class ArcProfile:
    """The solved arc, in flight order (entry first). Arrays are empty when infeasible.

    `angles_rad` are world bearings around the subject, monotonic along the flight;
    `points` are spaced at most `waypoint_spacing_m` apart and `speed_caps_mps` holds
    the filming speed limit at each point. Every point is `height_offset_m` above the centre.
    """

    feasible: bool
    reason: str
    angles_rad: numpy.ndarray
    radii_m: numpy.ndarray
    entry_angle_rad: float
    exit_angle_rad: float
    sweep_rad: float
    points: numpy.ndarray
    speed_caps_mps: numpy.ndarray
    dense_check_reruns: int
    height_offset_m: float = math.nan


@dataclasses.dataclass(frozen=True)
class ProfileProblem:
    """One dynamic-programming problem: per-sample costs on a shared radius grid.

    `unary_costs[k, n]` is the cost of radius n at sample k (inf where not allowed);
    `height_offset_m` is the arc's height above the subject centre.
    """

    radius_values_m: numpy.ndarray
    unary_costs: numpy.ndarray
    angle_step_rad: float
    height_offset_m: float
    settings: ArcProfileSettings


def build_clearance_field(obstacle_points, subject_center, settings):
    """The clearance field with the subject's own points removed as the solver expects.

    Passing the subject height keeps a ceiling above the subject as an obstacle.
    """

    return ClearanceField(
        obstacle_points,
        subject_center,
        settings.subject_radius_m,
        subject_margin_m=settings.subject_point_margin_m,
        subject_height_m=settings.subject_height_m,
    )


def _horizontal_radii(radii_m, height_offset_m):
    return numpy.sqrt(numpy.maximum(numpy.square(radii_m) - height_offset_m**2, 0.0))


def _segment_seconds(problem, radius_from, radius_to):
    mean_radius = 0.5 * (radius_from + radius_to)
    horizontal_from = _horizontal_radii(radius_from, problem.height_offset_m)
    horizontal_to = _horizontal_radii(radius_to, problem.height_offset_m)
    sideways_m = 0.5 * (horizontal_from + horizontal_to) * problem.angle_step_rad
    length_m = numpy.hypot(horizontal_to - horizontal_from, sideways_m)

    return length_m / problem.settings.filming_speed_mps(mean_radius)


def _push_cost(problem, radius_previous, radius_current):
    seconds = _segment_seconds(problem, radius_previous, radius_current)
    radial_speed = (radius_current - radius_previous) / seconds

    return (radial_speed / problem.settings.radial_speed_tolerance_mps) ** 2


def _push_change_cost(problem, radius_before, radius_previous, radius_current):
    seconds = 0.5 * (
        _segment_seconds(problem, radius_before, radius_previous)
        + _segment_seconds(problem, radius_previous, radius_current)
    )
    second_difference = (radius_current - 2.0 * radius_previous + radius_before) / seconds

    return (second_difference / problem.settings.radial_speed_tolerance_mps) ** 2


def profile_costs(problem, index_profiles):
    """Total cost of each profile, given as radius indices of shape (P, samples)."""

    index_profiles = numpy.asarray(index_profiles)
    radii = problem.radius_values_m[index_profiles]
    samples = numpy.arange(index_profiles.shape[1])
    unary = problem.unary_costs[samples, index_profiles].sum(axis=1)
    push = _push_cost(problem, radii[:, :-1], radii[:, 1:]).sum(axis=1)
    push_change = _push_change_cost(problem, radii[:, :-2], radii[:, 1:-1], radii[:, 2:])

    return unary + push + push_change.sum(axis=1)


def solve_profile(problem):
    """Radius indices (samples,) of the cheapest profile, exact over (r_k, r_k-1) states.

    The push-change term links three samples, so the state is the last two radii.
    """

    radii = problem.radius_values_m
    unary = problem.unary_costs
    push = _push_cost(problem, radii[:, None], radii[None, :])
    push_change = _push_change_cost(
        problem,
        radii[:, None, None],
        radii[None, :, None],
        radii[None, None, :],
    )
    value = unary[0][:, None] + push + unary[1][None, :]
    best_befores = []

    for sample in range(2, len(unary)):
        candidates = value[:, :, None] + push_change
        best_before = candidates.argmin(axis=0)
        value = numpy.take_along_axis(candidates, best_before[None], axis=0)[0]
        value = value + push + unary[sample][None, :]
        best_befores.append(best_before)

    previous, current = numpy.unravel_index(numpy.argmin(value), value.shape)
    reversed_profile = [current, previous]

    for best_before in reversed(best_befores):
        before = best_before[previous, current]
        reversed_profile.append(before)
        previous, current = before, previous

    return numpy.array(reversed_profile[::-1], dtype=int)


def _subject_clearance_m(points, subject_center, settings):
    """Airframe-to-body gap for a subject cylinder standing on the ground, as path_builder."""

    horizontal_m = numpy.hypot(
        points[..., 0] - subject_center[0],
        points[..., 1] - subject_center[1],
    )
    outside_radius_m = numpy.maximum(0.0, horizontal_m - settings.subject_radius_m)
    above_head_m = numpy.maximum(0.0, points[..., 2] - settings.subject_height_m)

    return numpy.hypot(outside_radius_m, above_head_m) - settings.airframe_radius_m


def _arc_points(center, angles_rad, radii_m, height_offset_m):
    horizontal = _horizontal_radii(radii_m, height_offset_m)

    return center + numpy.stack(
        numpy.broadcast_arrays(
            horizontal * numpy.cos(angles_rad),
            horizontal * numpy.sin(angles_rad),
            height_offset_m,
        ),
        axis=-1,
    )


def _trace_reach(clearance_field, cell_points, radii, settings):
    """Distance lower bounds per cell and how many radii from r_min each angle may use.

    Distance is 1-Lipschitz, so one query at distance d proves every cell within
    d - wall_band_outer_m along the ray is clear of the wall band; only the cells left
    unproven are queried, which keeps open rooms to a few queries per angle.
    """

    angle_count, radius_count, _ = cell_points.shape
    lower_bounds = numpy.full((angle_count, radius_count), -numpy.inf)
    reach = numpy.full(angle_count, radius_count)
    cursor = numpy.zeros(angle_count, dtype=int)
    active = numpy.arange(angle_count)
    radius_numbers = numpy.arange(radius_count)

    while len(active):
        distances = clearance_field.distance_to_obstacle(cell_points[active, cursor[active]])
        offsets = numpy.abs(radii[None, :] - radii[cursor[active]][:, None])
        lower_bounds[active] = numpy.maximum(lower_bounds[active], distances[:, None] - offsets)
        blocked = distances < settings.obstacle_floor_m
        reach[active[blocked]] = cursor[active[blocked]]
        pending = (lower_bounds[active] < settings.wall_band_outer_m) & (
            radius_numbers[None, :] > cursor[active][:, None]
        )
        has_next = pending.any(axis=1) & ~blocked
        cursor[active] = numpy.where(has_next, pending.argmax(axis=1), cursor[active])
        active = active[has_next]

    return lower_bounds, reach


def _choose_window(feasible, requested_steps):
    """Unrolled ring positions of the arc: the requested sweep inside the longest run.

    The ring's middle position is the anchors' midpoint; equal-length runs go to the
    one nearest it. Returns None when no run holds two samples.
    """

    count = len(feasible)
    middle = count // 2

    if feasible.all():
        run_start, run_length = 0, count
    else:
        shift = int(numpy.argmin(feasible))
        edges = numpy.diff(numpy.concatenate(([0], numpy.roll(feasible, -shift).astype(int), [0])))
        starts = numpy.nonzero(edges == 1)[0] + shift
        lengths = numpy.nonzero(edges == -1)[0] - numpy.nonzero(edges == 1)[0]

        if not len(starts):
            return None

        centres = starts + (lengths - 1) / 2.0
        distance_to_middle = numpy.abs((centres - middle + count / 2.0) % count - count / 2.0)
        best = numpy.lexsort((distance_to_middle, -lengths))[0]
        run_start, run_length = int(starts[best]), int(lengths[best])

    if run_length < 2:
        return None

    sample_count = min(requested_steps + 1, run_length)
    run_centre = run_start + (run_length - 1) / 2.0
    nearest_middle = middle + count * round((run_centre - middle) / count)
    desired_start = nearest_middle - requested_steps // 2
    start = min(max(desired_start, run_start), run_start + run_length - sample_count)

    return numpy.arange(start, start + sample_count)


def _previous_radii(previous_profile, angles_rad):
    """The previous plan's distance at each angle, NaN where it did not cover the angle."""

    previous_angles = previous_profile.angles_rad
    direction = math.copysign(1.0, previous_angles[-1] - previous_angles[0])
    progress = numpy.mod((angles_rad - previous_angles[0]) * direction, 2.0 * math.pi)
    covered = progress <= previous_profile.sweep_rad + FLOAT_TOLERANCE
    interpolated = numpy.interp(
        progress,
        numpy.abs(previous_angles - previous_angles[0]),
        previous_profile.radii_m,
    )

    return numpy.where(covered, interpolated, numpy.nan)


def _unary_costs(
    clearance_field,
    cell_points,
    radii,
    lower_bounds,
    reach,
    angles_rad,
    settings,
    previous_profile,
    map_fully_known,
):
    angle_count, radius_count, _ = cell_points.shape
    framing = ((radii - settings.desired_distance_m) / settings.framing_tolerance_m) ** 2
    turn_rate = settings.filming_speed_mps(radii) / radii
    turn = (turn_rate / settings.turn_rate_tolerance_rps) ** 2
    wall_depth = (settings.wall_band_outer_m - lower_bounds) / (
        settings.wall_band_outer_m - settings.obstacle_floor_m
    )
    costs = framing + turn + settings.wall_penalty_weight * numpy.clip(wall_depth, 0.0, 1.0)

    if not map_fully_known:
        unseen = ~clearance_field.is_seen(cell_points.reshape(-1, 3)).reshape(angle_count, -1)
        costs = costs + settings.wall_penalty_weight * settings.unknown_penalty_fraction * unseen

    if previous_profile is not None and previous_profile.feasible:
        previous = _previous_radii(previous_profile, angles_rad)[:, None]
        deviation = ((radii[None, :] - previous) / settings.deviation_tolerance_m) ** 2
        costs = costs + numpy.nan_to_num(deviation, nan=0.0)

    allowed = numpy.arange(radius_count)[None, :] < reach[:, None]

    return numpy.where(allowed, costs, numpy.inf)


def _infeasible(reason, reruns=0):
    empty = numpy.empty(0)

    return ArcProfile(
        False,
        reason,
        empty,
        empty,
        math.nan,
        math.nan,
        0.0,
        numpy.empty((0, 3)),
        empty,
        reruns,
    )


def _reference_height(center, elevation_rad, settings):
    """Height of the obstacle-free arc at max(desired distance, subject floor) at elevation_rad."""

    radius_grid = settings.radius_step_m * numpy.arange(
        1,
        math.floor(settings.radius_cap_m / settings.radius_step_m + FLOAT_TOLERANCE) + 1,
    )
    along_ray = numpy.stack(
        [
            radius_grid * math.cos(elevation_rad),
            numpy.zeros_like(radius_grid),
            radius_grid * math.sin(elevation_rad),
        ],
        axis=-1,
    )
    too_close = _too_close_to_subject(center + along_ray, center, settings)
    if too_close[-1]:
        floor_m = settings.radius_cap_m
    else:
        floor_m = radius_grid[too_close.nonzero()[0].max() + 1] if too_close.any() else 0.0

    return max(settings.desired_distance_m, floor_m) * math.sin(elevation_rad)


def _allowed_radii(center, height_offset_m, settings):
    """The 0.05 m grid from the subject floor up to the cap, longer than the height offset."""

    radius_grid = settings.radius_step_m * numpy.arange(
        1,
        math.floor(settings.radius_cap_m / settings.radius_step_m + FLOAT_TOLERANCE) + 1,
    )
    radius_grid = radius_grid[radius_grid > abs(height_offset_m) + FLOAT_TOLERANCE]
    grid_points = _arc_points(center, 0.0, radius_grid, height_offset_m)
    too_close = _too_close_to_subject(grid_points, center, settings)

    return radius_grid[too_close.nonzero()[0].max() + 1 :] if too_close.any() else radius_grid


def _too_close_to_subject(points, center, settings):
    clearance_m = _subject_clearance_m(points, center, settings)

    return clearance_m < settings.subject_clearance_m - FLOAT_TOLERANCE


def _fine_samples(angles_rad, radii_m, height_offset_m, settings):
    """Linear r(psi) between samples, cut so no step exceeds `dense_check_step_m`."""

    horizontal = _horizontal_radii(radii_m, height_offset_m)
    segment_lengths = numpy.hypot(
        numpy.diff(horizontal),
        0.5 * (horizontal[:-1] + horizontal[1:]) * numpy.abs(numpy.diff(angles_rad)),
    )
    cuts = max(1, math.ceil(segment_lengths.max() / settings.dense_check_step_m))
    fractions = numpy.arange(cuts) / cuts
    fine_angles = angles_rad[:-1, None] + numpy.diff(angles_rad)[:, None] * fractions
    fine_radii = radii_m[:-1, None] + numpy.diff(radii_m)[:, None] * fractions

    return (
        numpy.append(fine_angles.ravel(), angles_rad[-1]),
        numpy.append(fine_radii.ravel(), radii_m[-1]),
        cuts,
    )


def _failing_index(clearance_field, points, center, settings):
    """Index of the first point inside either hard floor, or None when all clear."""

    obstacle_m = clearance_field.distance_to_obstacle(points)
    failing = (obstacle_m < settings.obstacle_floor_m) | _too_close_to_subject(
        points,
        center,
        settings,
    )

    return int(failing.argmax()) if failing.any() else None


def _segment_samples(points, step_m):
    """Points along the straight segments, no two consecutive further apart than `step_m`."""

    lengths = numpy.linalg.norm(numpy.diff(points, axis=0), axis=1)
    cuts = max(1, math.ceil(lengths.max() / step_m - FLOAT_TOLERANCE))
    fractions = numpy.arange(cuts) / cuts
    samples = points[:-1, None, :] + numpy.diff(points, axis=0)[:, None, :] * fractions[:, None]

    return numpy.concatenate((samples.reshape(-1, 3), points[-1:])), cuts


def _flyable_points(clearance_field, center, height_offset_m, fine_samples, settings):
    """Evenly spaced points whose straight segments clear both hard floors."""

    fine_angles, fine_radii, fine_points = fine_samples
    steps_m = numpy.linalg.norm(numpy.diff(fine_points, axis=0), axis=1)
    arc_lengths = numpy.concatenate(([0.0], numpy.cumsum(steps_m)))
    spacing_count = math.ceil(arc_lengths[-1] / settings.waypoint_spacing_m - FLOAT_TOLERANCE)
    point_count = max(2, spacing_count + 1)

    while True:
        targets = numpy.linspace(0.0, arc_lengths[-1], point_count)
        angles = numpy.interp(targets, arc_lengths, fine_angles)
        radii = numpy.interp(targets, arc_lengths, fine_radii)
        points = _arc_points(center, angles, radii, height_offset_m)
        samples, cuts = _segment_samples(points, settings.dense_check_step_m)
        failing = _failing_index(clearance_field, samples, center, settings)
        if failing is None:
            return radii, points, None

        if cuts == 1:
            failing_angle = numpy.interp(failing / cuts, numpy.arange(point_count), angles)

            return radii, points, float(failing_angle)

        point_count = 2 * point_count - 1


def solve_arc_profile(
    clearance_field,
    subject_center,
    entry_anchor,
    exit_anchor,
    settings,
    previous_profile=None,
    map_fully_known=False,
):
    """Solves the filming arc from the entry anchor towards the exit anchor."""

    center = numpy.asarray(subject_center, dtype=float)
    entry_offset = numpy.asarray(entry_anchor, dtype=float) - center
    exit_offset = numpy.asarray(exit_anchor, dtype=float) - center
    entry_bearing = math.atan2(entry_offset[1], entry_offset[0])
    exit_bearing = math.atan2(exit_offset[1], exit_offset[0])
    turn = math.remainder(exit_bearing - entry_bearing, 2.0 * math.pi)
    if abs(turn) < FLOAT_TOLERANCE:
        return _infeasible('the anchors share a bearing around the subject')

    direction = math.copysign(1.0, turn)

    if previous_profile is not None and previous_profile.feasible:
        # A replan keeps the flown height, so a tail joins the committed points level.
        height_offset_m = previous_profile.height_offset_m
    else:
        elevation_rad = 0.5 * sum(
            math.atan2(offset[2], math.hypot(offset[0], offset[1]))
            for offset in (entry_offset, exit_offset)
        )
        height_offset_m = _reference_height(center, elevation_rad, settings)

    step = settings.angle_step_rad
    ring_count = round(2.0 * math.pi / step)
    requested_steps = max(1, round(abs(turn) / step))
    midpoint = entry_bearing + turn / 2.0

    def ring_angles(positions):
        return midpoint + direction * (positions - ring_count // 2) * step

    radii = _allowed_radii(center, height_offset_m, settings)
    if not len(radii):
        return _infeasible('the subject floor lies beyond the radius cap')

    angles = ring_angles(numpy.arange(ring_count))
    cell_points = _arc_points(center, angles[:, None], radii[None, :], height_offset_m)
    # Cells on one bearing lie their horizontal-radius gap apart, so bounds use those radii.
    lower_bounds, reach = _trace_reach(
        clearance_field,
        cell_points,
        _horizontal_radii(radii, height_offset_m),
        settings,
    )
    unary = _unary_costs(
        clearance_field,
        cell_points,
        radii,
        lower_bounds,
        reach,
        angles,
        settings,
        previous_profile,
        map_fully_known,
    )
    feasible = reach > 0

    for rerun in range(settings.max_dense_check_reruns + 1):
        positions = _choose_window(feasible, requested_steps)
        if positions is None:
            return _infeasible('no feasible angle around the subject', rerun)

        problem = ProfileProblem(
            radii,
            unary[positions % ring_count],
            step,
            height_offset_m,
            settings,
        )
        profile_radii = radii[solve_profile(problem)]
        profile_angles = ring_angles(positions)
        profile_angles -= 2.0 * math.pi * round(profile_angles[0] / (2.0 * math.pi))
        fine_angles, fine_radii, cuts = _fine_samples(
            profile_angles,
            profile_radii,
            height_offset_m,
            settings,
        )
        fine_points = _arc_points(center, fine_angles, fine_radii, height_offset_m)
        failing = _failing_index(clearance_field, fine_points, center, settings)
        if failing is None:
            point_radii, points, failing_angle = _flyable_points(
                clearance_field,
                center,
                height_offset_m,
                (fine_angles, fine_radii, fine_points),
                settings,
            )
            if failing_angle is None:
                break

            nearest_sample = int(numpy.abs(profile_angles - failing_angle).argmin())
        else:
            nearest_sample = int(numpy.rint(failing / cuts))

        feasible[positions[nearest_sample] % ring_count] = False
    else:
        return _infeasible(
            'the dense check still fails after every rerun',
            settings.max_dense_check_reruns,
        )

    return ArcProfile(
        feasible=True,
        reason='',
        angles_rad=profile_angles,
        radii_m=profile_radii,
        entry_angle_rad=float(profile_angles[0]),
        exit_angle_rad=float(profile_angles[-1]),
        sweep_rad=float(abs(profile_angles[-1] - profile_angles[0])),
        points=points,
        speed_caps_mps=settings.filming_speed_mps(point_radii),
        dense_check_reruns=rerun,
        height_offset_m=height_offset_m,
    )
