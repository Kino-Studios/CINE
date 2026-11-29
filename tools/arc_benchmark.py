#!/usr/bin/env python3
"""Compare three filming-arc methods on random obstacle layouts, without a simulator.

    python3 tools/arc_benchmark.py --output-dir OUT [--obstacle-counts 0 4 8 12 16 24 32 48] \\
        [--seeds 30] [--sweeps-deg 60 90 120] [--base-seed 0]

Spec 2026-11-28-environment-aware-arc-design.md, Verification item 3. Every layout puts a
subject (a box or a cylinder, chosen by the seed) at the origin and scatters boxes,
pillars and wall segments in an annulus around it, so each obstacle can touch the band
of distances the arc may use. The route approaches from outside and its entry and exit
anchors sit at the desired distance d*, a fixed sweep apart, so every method is asked
for the same arc. The three methods are those of tools/room_arc_check.py (today's
five-radius generator, the best constant radius with the obstacles, and the room-shaped
solver), run on the full map.

One seed gives one obstacle sequence; a layout with k obstacles takes its first k, so
the density levels of a seed are nested and differ only by the obstacles added.

The benchmark overrides two inputs, never the repo config (both are in the JSON):

* the subject is 0.2 m in radius (0.8 m tall) instead of the scenario's, and
* d* is 1.7 m instead of 1.0 m.

With the repo's subject floor (airframe 0.25 m plus 0.9 m clearance) no distance below
1.15 m is allowed even for a point subject, so d* = 1.0 m lies under the floor, every
method hugs the floor and the framing term never acts. 1.7 m is the middle of the
allowed band [1.40, 2.00] m at this subject size and the 15 degree elevation.

Writes OUT/arc_benchmark.json (settings, per-layout rows) and
OUT/arc_benchmark_summary.csv (means per sweep, density and method).
"""

import argparse
import csv
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy
import room_arc_check
from cine_agent.waypoint_automation.pathing.arc_profile_solver import (
    ArcProfileSettings,
    build_clearance_field,
    solve_arc_profile,
)
from cine_config.constants import UserRequestedParams
from cine_eval.scene import Box, Cylinder, distance_to_obstacle

METHODS = room_arc_check.METHODS
MAP_MODE = 'full_map'
SUBJECT_RADIUS_M = 0.2
SUBJECT_HEIGHT_M = 0.8
SUBJECT_BOX_SIDE_M = 0.28
DESIRED_DISTANCE_M = 1.7
ELEVATION_DEG = 15.0
OBSTACLE_HEIGHT_M = 2.0
APPROACH_DISTANCE_M = 6.0
BOUNDS_HALF_WIDTH_M = 8.0
BOUNDS_TOP_M = 4.0
ANNULUS_INNER_GAP_M = 0.05
ANNULUS_OUTER_GAP_M = 0.1
BOX_SIDE_RANGE_M = (0.3, 0.8)
PILLAR_RADIUS_RANGE_M = (0.1, 0.3)
WALL_LENGTH_RANGE_M = (1.0, 2.5)
WALL_THICKNESS_M = 0.15
OBSTACLE_KINDS = ('box', 'pillar', 'wall')
MAX_PLACEMENT_TRIES = 1000
DEFAULT_OBSTACLE_COUNTS = (0, 4, 8, 12, 16, 24, 32, 48)
DEFAULT_SEED_COUNT = 30
DEFAULT_SWEEPS_DEG = (60.0, 90.0, 120.0)
FLOAT_TOLERANCE = 1e-9
DEFAULT_ON_TARGET_DRIFT_DEG = 15.0
DEFAULT_SAMPLER_TOLERANCE_M = 0.005
RELOCATED_DRIFT_DEG = 5.0
SWEEP_KEY_DIGITS = 6
SUMMARY_COLUMNS = (
    'requested_sweep_deg',
    'obstacle_count',
    'method',
    'layout_count',
    'safe_arc_success_rate',
    'on_target_success_rate',
    'gate_only_success_rate',
    'subject_floor_removed_count',
    'below_floor_true_shape_count',
    'drift_deg_mean_over_successes',
    'relocated_share_over_successes',
    'arc_rate',
    'sweep_fraction_mean',
    'sweep_fraction_std',
    'framing_error_m_mean',
    'framing_error_m_std',
    'peak_radial_speed_mps_mean',
    'peak_radial_speed_mps_max',
    'radial_speed_over_tolerance_rate',
    'peak_turn_rate_dps_mean',
    'peak_turn_rate_dps_max',
    'turn_rate_over_tolerance_rate',
    'clearance_min_m_mean',
    'clearance_min_m_min',
    'solve_time_s_mean',
    'solve_time_s_std',
)


@dataclasses.dataclass(frozen=True)
class BenchmarkSetup:
    """The solver settings with the benchmark's overrides, and the layout geometry."""

    settings: ArcProfileSettings
    subject_position: numpy.ndarray
    elevation_rad: float
    bounds: room_arc_check.FlightBounds
    annulus_inner_m: float
    annulus_outer_m: float

    @property
    def subject(self):
        return room_arc_check.Subject(
            position=self.subject_position,
            radius_m=self.settings.subject_radius_m,
            height_m=self.settings.subject_height_m,
        )


@dataclasses.dataclass(frozen=True)
class Layout:
    seed: int
    subject: Box | Cylinder
    obstacles: list


@dataclasses.dataclass(frozen=True)
class SuccessRule:
    """How far an arc's ends may drift and still be on target, and the sampler allowance."""

    on_target_drift_deg: float = DEFAULT_ON_TARGET_DRIFT_DEG
    sampler_tolerance_m: float = DEFAULT_SAMPLER_TOLERANCE_M


DEFAULT_SUCCESS_RULE = SuccessRule()


@dataclasses.dataclass(frozen=True)
class FeasibleBand:
    subject_floor_m: float
    radius_cap_m: float


def make_setup():
    """The benchmark's settings: repo constants with the subject size and d* overridden.

    The annulus holds every obstacle's nearest point to the subject axis: from just past
    the subject floor to the farthest distance at which an obstacle can still close a
    radius under the cap: the arc's horizontal reach at the cap plus the obstacle floor.
    No obstacle half-size is added because placement measures the nearest point, not the
    centre, and the 2 m tall obstacles stand above every arc height.
    """

    settings = dataclasses.replace(
        ArcProfileSettings.from_constants(),
        subject_radius_m=SUBJECT_RADIUS_M,
        subject_height_m=SUBJECT_HEIGHT_M,
        desired_distance_m=DESIRED_DISTANCE_M,
    )
    floor_horizontal_m = (
        settings.subject_radius_m + settings.airframe_radius_m + settings.subject_clearance_m
    )

    return BenchmarkSetup(
        settings=settings,
        subject_position=numpy.array([0.0, 0.0, SUBJECT_HEIGHT_M / 2.0]),
        elevation_rad=math.radians(ELEVATION_DEG),
        bounds=room_arc_check.FlightBounds(
            low=numpy.array([-BOUNDS_HALF_WIDTH_M, -BOUNDS_HALF_WIDTH_M, 0.0]),
            high=numpy.array([BOUNDS_HALF_WIDTH_M, BOUNDS_HALF_WIDTH_M, BOUNDS_TOP_M]),
            source='benchmark_box',
        ),
        annulus_inner_m=floor_horizontal_m + ANNULUS_INNER_GAP_M,
        annulus_outer_m=(
            settings.radius_cap_m * math.cos(math.radians(ELEVATION_DEG))
            + settings.obstacle_floor_m
            + ANNULUS_OUTER_GAP_M
        ),
    )


def subject_obstacle(shape):
    """The subject standing at the origin; both shapes fit inside SUBJECT_RADIUS_M."""

    centre = numpy.array([0.0, 0.0, SUBJECT_HEIGHT_M / 2.0])

    if shape == 'cylinder':
        return Cylinder(
            name='subject',
            centre=centre,
            radius=SUBJECT_RADIUS_M,
            length=SUBJECT_HEIGHT_M,
        )

    return Box(
        name='subject',
        centre=centre,
        size=numpy.array([SUBJECT_BOX_SIDE_M, SUBJECT_BOX_SIDE_M, SUBJECT_HEIGHT_M]),
        yaw=0.0,
    )


def axis_distance_m(obstacle):
    """Horizontal distance from the subject axis to the obstacle (it spans the arc height)."""

    axis_point = numpy.array([[0.0, 0.0, OBSTACLE_HEIGHT_M / 2.0]])

    return float(distance_to_obstacle(axis_point, obstacle)[0])


def _placed(kind, name, footprint, bearing_rad, nearest_m, yaw_rad):
    """The obstacle with its footprint's side facing the axis about `nearest_m` away."""

    toward = numpy.array([math.cos(bearing_rad), math.sin(bearing_rad)])

    if kind == 'pillar':
        reach_m = footprint
    else:
        along = numpy.array([math.cos(yaw_rad), math.sin(yaw_rad)])
        across = numpy.array([-math.sin(yaw_rad), math.cos(yaw_rad)])
        reach_m = abs(footprint[0] / 2.0 * along @ toward) + abs(
            footprint[1] / 2.0 * across @ toward,
        )

    centre_xy = (nearest_m + reach_m) * toward
    centre = numpy.array([centre_xy[0], centre_xy[1], OBSTACLE_HEIGHT_M / 2.0])

    if kind == 'pillar':
        return Cylinder(name=name, centre=centre, radius=footprint, length=OBSTACLE_HEIGHT_M)

    return Box(
        name=name,
        centre=centre,
        size=numpy.array([footprint[0], footprint[1], OBSTACLE_HEIGHT_M]),
        yaw=yaw_rad,
    )


def _random_obstacle(rng, index, setup):
    kind = OBSTACLE_KINDS[int(rng.integers(len(OBSTACLE_KINDS)))]
    if kind == 'pillar':
        footprint = float(rng.uniform(*PILLAR_RADIUS_RANGE_M))
    elif kind == 'box':
        footprint = rng.uniform(*BOX_SIDE_RANGE_M, size=2)
    else:
        footprint = numpy.array([rng.uniform(*WALL_LENGTH_RANGE_M), WALL_THICKNESS_M])

    for _ in range(MAX_PLACEMENT_TRIES):
        obstacle = _placed(
            kind,
            f'{kind}_{index}',
            footprint,
            float(rng.uniform(0.0, 2.0 * math.pi)),
            float(rng.uniform(setup.annulus_inner_m, setup.annulus_outer_m)),
            float(rng.uniform(0.0, math.pi)),
        )
        if (
            setup.annulus_inner_m - FLOAT_TOLERANCE
            <= axis_distance_m(obstacle)
            <= setup.annulus_outer_m + FLOAT_TOLERANCE
        ):
            return obstacle

    raise RuntimeError(f'no placement for {kind}_{index} in {MAX_PLACEMENT_TRIES} tries')


def generate_layout(seed, obstacle_count, setup):
    """The first `obstacle_count` obstacles of the seed's sequence, around its subject.

    Obstacles may overlap each other (clutter), never the subject: each one's nearest
    point to the subject axis lies in the setup's annulus.
    """

    rng = numpy.random.default_rng(seed)
    subject = subject_obstacle(str(rng.choice(['box', 'cylinder'])))
    obstacles = [_random_obstacle(rng, index, setup) for index in range(obstacle_count)]

    return Layout(seed=seed, subject=subject, obstacles=obstacles)


def _obstacle_description(obstacle):
    entry = {
        'kind': obstacle.name.split('_')[0],
        'name': obstacle.name,
        'centre': [round(float(value), 6) for value in obstacle.centre],
        'axis_distance_m': round(axis_distance_m(obstacle), 6),
    }

    if isinstance(obstacle, Cylinder):
        entry.update(radius_m=round(float(obstacle.radius), 6), height_m=obstacle.length)
    else:
        entry.update(
            size_m=[round(float(value), 6) for value in obstacle.size],
            yaw_deg=round(math.degrees(obstacle.yaw), 6),
        )

    return entry


def layout_description(layout):
    return {
        'seed': layout.seed,
        'subject': {
            'shape': 'cylinder' if isinstance(layout.subject, Cylinder) else 'box',
            **{
                key: value
                for key, value in _obstacle_description(layout.subject).items()
                if key not in ('kind', 'name', 'axis_distance_m')
            },
        },
        'obstacles': [_obstacle_description(obstacle) for obstacle in layout.obstacles],
    }


def _direction(bearing_rad, elevation_rad):
    return numpy.array(
        [
            math.cos(elevation_rad) * math.cos(bearing_rad),
            math.cos(elevation_rad) * math.sin(bearing_rad),
            math.sin(elevation_rad),
        ],
    )


def route_for_sweep(setup, sweep_deg):
    """Approach, entry anchor, middle, exit anchor, departure; anchors at d*, sweep apart.

    The anchors face east either side of bearing 0; the approach and departure lie
    APPROACH_DISTANCE_M out along the anchors' bearings at the anchors' height, which
    makes the entry and exit the generator's anchor pair.
    """

    half_sweep_rad = math.radians(sweep_deg) / 2.0
    centre = setup.subject_position
    distance_m = setup.settings.desired_distance_m
    entry, middle, exit_point = (
        centre + distance_m * _direction(bearing_rad, setup.elevation_rad)
        for bearing_rad in (-half_sweep_rad, 0.0, half_sweep_rad)
    )
    approach, departure = (
        numpy.array(
            [
                APPROACH_DISTANCE_M * math.cos(bearing_rad),
                APPROACH_DISTANCE_M * math.sin(bearing_rad),
                entry[2],
            ],
        )
        for bearing_rad in (-half_sweep_rad, half_sweep_rad)
    )

    return numpy.array([approach, entry, middle, exit_point, departure])


def _frame(setup, sweep_deg):
    route = route_for_sweep(setup, sweep_deg)

    return room_arc_check.ArcFrame.from_anchors(
        setup.subject_position,
        route[1],
        route[3],
        setup.settings.angle_step_rad,
    )


def feasible_band(setup, sweep_deg):
    """The distances the solver may use at the anchors' elevation: subject floor to cap."""

    radii_m = room_arc_check.subject_floor_radii(
        _frame(setup, sweep_deg),
        setup.subject,
        setup.settings,
    )

    return FeasibleBand(subject_floor_m=float(radii_m[0]), radius_cap_m=float(radii_m[-1]))


def profile_motion(angles_rad, radii_m, elevation_rad, settings):
    """Framing error, peak push-in/pull-out speed and peak camera turn rate of r(psi).

    Between samples r changes linearly with the angle, flown at the filming speed
    min(pan rate x r, cap) at the segment's mean distance, as the solver's own cost
    model times it. The camera turn rate is the sideways speed over the distance.
    """

    angles_rad = numpy.asarray(angles_rad, dtype=float)
    radii_m = numpy.asarray(radii_m, dtype=float)
    mean_radii_m = 0.5 * (radii_m[:-1] + radii_m[1:])
    sideways_m = mean_radii_m * math.cos(elevation_rad) * numpy.abs(numpy.diff(angles_rad))
    radial_m = numpy.diff(radii_m)
    seconds = numpy.hypot(radial_m, sideways_m) / settings.filming_speed_mps(mean_radii_m)
    radial_speed_mps = numpy.abs(radial_m) / seconds
    turn_rate_rps = sideways_m / (mean_radii_m * seconds)

    return {
        'framing_error_m': float(numpy.mean(numpy.abs(radii_m - settings.desired_distance_m))),
        'peak_radial_speed_mps': float(radial_speed_mps.max()),
        'peak_turn_rate_dps': math.degrees(float(turn_rate_rps.max())),
    }


def _profile_of_points(points, centre):
    offsets = numpy.asarray(points) - centre

    return (
        numpy.unwrap(numpy.arctan2(offsets[:, 1], offsets[:, 0])),
        numpy.linalg.norm(offsets, axis=1),
    )


def _finite_or_none(value):
    return float(value) if value is not None and math.isfinite(value) else None


def success_flags(metrics, requested_sweep_deg, settings, rule):
    """Whether an arc is safe, and whether it is also where it was asked for.

    The gate asks for the requested sweep less half an angle step, no point outside the
    flight bounds, and a true-shape obstacle clearance along the flown segments of at
    least the obstacle floor less `rule.sampler_tolerance_m`. True shapes judge every
    method alike; the tolerance absorbs the gap between the 0.05 m surface cloud the
    planners avoid and the shapes it samples. A safe arc passes the gate and keeps the
    subject floor (measured against the subject's cylinder model, not sampled), and may
    sit anywhere on the ring. An on-target arc is a safe arc whose two ends lie within
    `rule.on_target_drift_deg` of the requested bearings.
    """

    sweep_target_deg = requested_sweep_deg - room_arc_check.SWEEP_TOLERANCE_DEG
    true_clearance_m = metrics['clearance_analytic_min_m']
    sweep_ok = bool(metrics['sweep_deg'] >= sweep_target_deg)
    obstacle_floor_ok = bool(
        true_clearance_m >= settings.obstacle_floor_m - rule.sampler_tolerance_m,
    )
    in_bounds_ok = metrics['outside_bounds_count'] == 0
    gate_pass = sweep_ok and obstacle_floor_ok and in_bounds_ok
    subject_floor_pass = bool(
        metrics['subject_body_gap_min_m'] >= settings.subject_clearance_m - FLOAT_TOLERANCE,
    )
    safe_arc_success = gate_pass and subject_floor_pass
    worst_drift_deg = float(max(abs(metrics['entry_drift_deg']), abs(metrics['exit_drift_deg'])))

    return {
        'gate': {
            'sweep_target_deg': sweep_target_deg,
            'sweep_ok': sweep_ok,
            'obstacle_floor_ok': obstacle_floor_ok,
            'in_bounds_ok': in_bounds_ok,
            'pass': gate_pass,
        },
        'gate_pass': gate_pass,
        'subject_floor_pass': subject_floor_pass,
        'safe_arc_success': safe_arc_success,
        'below_obstacle_floor_true_shape': bool(true_clearance_m < settings.obstacle_floor_m),
        'worst_drift_deg': worst_drift_deg,
        'on_target_success': safe_arc_success
        and worst_drift_deg <= rule.on_target_drift_deg + FLOAT_TOLERANCE,
    }


def _method_result(
    arc,
    measurement,
    setup,
    requested_sweep_deg,
    solve_time_s,
    rule=DEFAULT_SUCCESS_RULE,
):
    """One method's metrics on one layout; `arc` is (points, angles, radii) or None."""

    settings = setup.settings

    if arc is None:
        return {
            'feasible': False,
            'gate_pass': False,
            'subject_floor_pass': False,
            'safe_arc_success': False,
            'below_obstacle_floor_true_shape': False,
            'on_target_success': False,
            'worst_drift_deg': None,
            'sweep_deg': 0.0,
            'sweep_fraction': 0.0,
            'framing_error_m': None,
            'peak_radial_speed_mps': None,
            'peak_turn_rate_dps': None,
            'radial_speed_over_tolerance': None,
            'turn_rate_over_tolerance': None,
            'clearance_min_m': None,
            'solve_time_s': solve_time_s,
        }

    points, angles_rad, radii_m = arc
    frame, field, room, bounds = measurement
    metrics = room_arc_check.arc_metrics(
        points,
        frame,
        field,
        room,
        setup.subject,
        settings,
        MAP_MODE,
        bounds,
    )
    metrics.pop('points')
    motion = profile_motion(angles_rad, radii_m, frame.elevation_rad, settings)
    clearance_min_m = min(metrics['clearance_sampled_min_m'], metrics['clearance_analytic_min_m'])

    return {
        **{
            key: _finite_or_none(value) if isinstance(value, float) else value
            for key, value in metrics.items()
        },
        **success_flags(metrics, requested_sweep_deg, settings, rule),
        'sweep_fraction': metrics['sweep_deg'] / requested_sweep_deg,
        **motion,
        'radial_speed_over_tolerance': motion['peak_radial_speed_mps']
        > settings.radial_speed_tolerance_mps + FLOAT_TOLERANCE,
        'turn_rate_over_tolerance': math.radians(motion['peak_turn_rate_dps'])
        > settings.turn_rate_tolerance_rps + FLOAT_TOLERANCE,
        'clearance_min_m': _finite_or_none(clearance_min_m),
        'solve_time_s': solve_time_s,
    }


def _timed(function, *arguments, **keywords):
    started = time.perf_counter()
    result = function(*arguments, **keywords)

    return result, time.perf_counter() - started


def _todays_arc(route, setup):
    """Today's generator, scoring its radii against the benchmark's d* and subject size."""

    with patch.object(
        UserRequestedParams,
        'DESIRED_FOCUS_DISTANCE_M',
        setup.settings.desired_distance_m,
    ):
        return room_arc_check.todays_arc(route, setup.subject, setup.bounds)


def run_layout(layout, sweep_deg, setup, rule=DEFAULT_SUCCESS_RULE):
    """All three methods on one layout for one requested sweep, as a JSON-ready row."""

    settings = setup.settings
    centre = setup.subject_position
    route = route_for_sweep(setup, sweep_deg)
    started = time.perf_counter()
    obstacle_points = numpy.concatenate(
        [
            room_arc_check.sample_surface_points(obstacle)
            for obstacle in [layout.subject, *layout.obstacles]
        ],
    )
    reach_m = settings.radius_cap_m + 2.0 * settings.obstacle_floor_m
    wall_points = room_arc_check.bound_wall_points(
        setup.bounds,
        centre - reach_m,
        centre + reach_m,
        settings.obstacle_floor_m,
    )
    field = build_clearance_field(obstacle_points, centre, settings)
    planning_field = build_clearance_field(
        numpy.concatenate([obstacle_points, wall_points]),
        centre,
        settings,
    )
    field_build_s = time.perf_counter() - started

    today, today_s = _timed(_todays_arc, route, setup)
    entry_anchor = today.static_world[today.start_index]
    exit_anchor = today.static_world[today.end_index]
    frame = room_arc_check.ArcFrame.from_anchors(
        centre,
        entry_anchor,
        exit_anchor,
        settings.angle_step_rad,
    )
    room = room_arc_check.Room(
        obstacles=[*layout.obstacles, layout.subject],
        subject_obstacle=layout.subject,
        floor_names=[],
        skipped=[],
    )
    measurement = (frame, field, room, setup.bounds)
    requested_sweep_deg = round(
        math.degrees(frame.requested_steps * frame.angle_step_rad),
        SWEEP_KEY_DIGITS,
    )

    constant, constant_s = _timed(
        room_arc_check.best_constant_radius_arc,
        planning_field,
        frame,
        setup.subject,
        settings,
        setup.bounds,
    )
    profile, profile_s = _timed(
        solve_arc_profile,
        planning_field,
        centre,
        entry_anchor,
        exit_anchor,
        settings,
        map_fully_known=True,
    )
    arcs = {
        'todays_five_radii': (
            (today.points, *_profile_of_points(today.points, centre))
            if len(today.points) >= 2
            else None
        ),
        'best_constant_radius': (
            (constant[1], *_profile_of_points(constant[1], centre)) if constant else None
        ),
        'room_shaped_arc': (
            (profile.points, profile.angles_rad, profile.radii_m) if profile.feasible else None
        ),
    }
    times_s = {
        'todays_five_radii': today_s,
        'best_constant_radius': constant_s,
        'room_shaped_arc': profile_s,
    }
    methods = {
        method: _method_result(
            arcs[method],
            measurement,
            setup,
            requested_sweep_deg,
            times_s[method],
            rule,
        )
        for method in METHODS
    }
    methods['best_constant_radius']['radius_m'] = constant[0] if constant else None
    methods['room_shaped_arc']['reason'] = profile.reason
    methods['room_shaped_arc']['dense_check_reruns'] = profile.dense_check_reruns
    methods['todays_five_radii']['radius_log'] = today.log_lines

    return {
        'seed': layout.seed,
        'obstacle_count': len(layout.obstacles),
        'requested_sweep_deg': requested_sweep_deg,
        'field_build_s': field_build_s,
        'obstacle_point_count': len(obstacle_points),
        'methods': methods,
    }


def _mean(values):
    return float(numpy.mean(values)) if values else None


def _std(values):
    return float(numpy.std(values)) if values else None


def _present(method_rows, key):
    return [row[key] for row in method_rows if row.get(key) is not None]


def summarise(rows):
    """Means and spread per (requested sweep, obstacle count, method), in sorted order.

    Success rates and sweep fraction count every layout (no arc scores 0). Drift and the
    relocated share are over the safe arcs only. Framing error, speeds, turn rate and
    clearance average only the layouts with an arc, and a clearance is missing when no
    obstacle stands near the arc.
    """

    groups = {}

    for row in rows:
        for method, result in row['methods'].items():
            key = (float(row['requested_sweep_deg']), int(row['obstacle_count']), method)
            groups.setdefault(key, []).append(result)

    summary = []

    for (sweep_deg, obstacle_count, method), method_rows in sorted(
        groups.items(),
        key=lambda item: (item[0][0], item[0][1], METHODS.index(item[0][2])),
    ):
        safe_drifts_deg = [row['worst_drift_deg'] for row in method_rows if row['safe_arc_success']]
        summary.append(
            {
                'requested_sweep_deg': sweep_deg,
                'obstacle_count': obstacle_count,
                'method': method,
                'layout_count': len(method_rows),
                'safe_arc_success_rate': _mean(
                    [float(row['safe_arc_success']) for row in method_rows],
                ),
                'on_target_success_rate': _mean(
                    [float(row['on_target_success']) for row in method_rows],
                ),
                'gate_only_success_rate': _mean(
                    [float(row.get('gate_pass', row['safe_arc_success'])) for row in method_rows],
                ),
                'subject_floor_removed_count': sum(
                    1
                    for row in method_rows
                    if row.get('gate_pass', False) and not row['safe_arc_success']
                ),
                'below_floor_true_shape_count': sum(
                    1 for row in method_rows if row.get('below_obstacle_floor_true_shape')
                ),
                'drift_deg_mean_over_successes': _mean(safe_drifts_deg),
                'relocated_share_over_successes': _mean(
                    [float(drift_deg > RELOCATED_DRIFT_DEG) for drift_deg in safe_drifts_deg],
                ),
                'arc_rate': _mean([float(row['feasible']) for row in method_rows]),
                'sweep_fraction_mean': _mean([row['sweep_fraction'] for row in method_rows]),
                'sweep_fraction_std': _std([row['sweep_fraction'] for row in method_rows]),
                'framing_error_m_mean': _mean(_present(method_rows, 'framing_error_m')),
                'framing_error_m_std': _std(_present(method_rows, 'framing_error_m')),
                'peak_radial_speed_mps_mean': _mean(
                    _present(method_rows, 'peak_radial_speed_mps'),
                ),
                'peak_radial_speed_mps_max': max(
                    _present(method_rows, 'peak_radial_speed_mps'),
                    default=None,
                ),
                'radial_speed_over_tolerance_rate': _mean(
                    [float(flag) for flag in _present(method_rows, 'radial_speed_over_tolerance')],
                ),
                'peak_turn_rate_dps_mean': _mean(_present(method_rows, 'peak_turn_rate_dps')),
                'peak_turn_rate_dps_max': max(
                    _present(method_rows, 'peak_turn_rate_dps'),
                    default=None,
                ),
                'turn_rate_over_tolerance_rate': _mean(
                    [float(flag) for flag in _present(method_rows, 'turn_rate_over_tolerance')],
                ),
                'clearance_min_m_mean': _mean(_present(method_rows, 'clearance_min_m')),
                'clearance_min_m_min': min(
                    _present(method_rows, 'clearance_min_m'),
                    default=None,
                ),
                'solve_time_s_mean': _mean([row['solve_time_s'] for row in method_rows]),
                'solve_time_s_std': _std([row['solve_time_s'] for row in method_rows]),
            },
        )

    return summary


def write_summary_csv(summary, path):
    with Path(path).open('w', newline='') as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()

        for entry in summary:
            writer.writerow(
                {key: '' if entry[key] is None else entry[key] for key in SUMMARY_COLUMNS},
            )


def _settings_description(setup, sweeps_deg, rule):
    repo_settings = ArcProfileSettings.from_constants()
    settings = dataclasses.asdict(setup.settings)

    return {
        'solver': settings,
        'overrides': {
            name: {'repo': getattr(repo_settings, name), 'benchmark': settings[name]}
            for name in ('subject_radius_m', 'subject_height_m', 'desired_distance_m')
        },
        'override_reason': (
            "the repo's subject floor (airframe plus clearance plus estimate margin) puts "
            'the closest allowed distance above d* = 1.0 m even for a point subject, so '
            'the framing term would never act and every method would tie; d* is set to '
            'the middle of the allowed band instead. The same d* is patched into '
            "today's generator (UserRequestedParams.DESIRED_FOCUS_DISTANCE_M) for its "
            'radius choice.'
        ),
        'feasible_band_m': {
            str(sweep_deg): dataclasses.asdict(feasible_band(setup, sweep_deg))
            for sweep_deg in sweeps_deg
        },
        'elevation_deg': ELEVATION_DEG,
        'subject_position': setup.subject_position.tolist(),
        'flight_bounds': {
            'min': setup.bounds.low.tolist(),
            'max': setup.bounds.high.tolist(),
        },
        'map_mode': MAP_MODE,
        'success_rule': (
            'safe-arc success: arc produced, true-shape obstacle clearance >= '
            'obstacle_floor_m - sampler_tolerance_m at every 0.05 m along the straight '
            'segments between the waypoints, no point outside the flight bounds, sweep >= '
            'requested - 2.5 deg, and subject body gap (cylinder model) >= '
            'subject_clearance_m on the same segments; the arc may sit anywhere on the '
            'ring. On-target success: safe-arc success with both ends within '
            "on_target_drift_deg of the requested bearings. Today's arc is pinned to the "
            'requested bearings by construction, so its drift is always about 0. '
            'subject_floor_removed_count counts arcs that pass every other check but not '
            'the subject floor; below_floor_true_shape_count counts arcs under '
            'obstacle_floor_m on the true shapes with no tolerance.'
        ),
        'on_target_drift_deg': rule.on_target_drift_deg,
        'sampler_tolerance_m': rule.sampler_tolerance_m,
        'sampler_tolerance_reason': (
            'planners avoid a surface cloud sampled every 0.05 m, which sits up to about '
            '1.25 mm off a flat face and about 3 mm off a 0.1 m cylinder (s^2 / 8R)'
        ),
        'relocated_drift_deg': RELOCATED_DRIFT_DEG,
        'motion_model': (
            'r(psi) linear between the arc samples (the solver: its 5 deg profile; the '
            'others: their waypoints), flown at min(pan_rate x r, max_speed) at the '
            "segment's mean distance; turn rate is sideways speed over distance"
        ),
        'layout_generator': {
            'annulus_m': [setup.annulus_inner_m, setup.annulus_outer_m],
            'annulus_rule': (
                "each obstacle's nearest point to the subject axis; inner edge "
                f'{ANNULUS_INNER_GAP_M} m past the subject floor (subject radius + airframe '
                f'+ clearance), outer edge {ANNULUS_OUTER_GAP_M} m past the horizontal '
                'reach (radius cap x cos elevation) + obstacle floor; no half-size is '
                'added since the nearest point, not the centre, is placed'
            ),
            'obstacle_height_m': OBSTACLE_HEIGHT_M,
            'box_side_range_m': BOX_SIDE_RANGE_M,
            'pillar_radius_range_m': PILLAR_RADIUS_RANGE_M,
            'wall_length_range_m': WALL_LENGTH_RANGE_M,
            'wall_thickness_m': WALL_THICKNESS_M,
            'kinds': OBSTACLE_KINDS,
            'subject_shapes': {
                'cylinder_radius_m': SUBJECT_RADIUS_M,
                'box_side_m': SUBJECT_BOX_SIDE_M,
                'height_m': SUBJECT_HEIGHT_M,
            },
            'approach_distance_m': APPROACH_DISTANCE_M,
            'nested_density': True,
        },
    }


def run_benchmark(
    obstacle_counts,
    seed_count,
    sweeps_deg,
    setup,
    base_seed=0,
    progress=None,
    rule=DEFAULT_SUCCESS_RULE,
):
    rows = []

    for obstacle_count in obstacle_counts:
        for seed in range(base_seed, base_seed + seed_count):
            layout = generate_layout(seed, obstacle_count, setup)
            description = layout_description(layout)

            for sweep_deg in sweeps_deg:
                rows.append(
                    {
                        **run_layout(layout, sweep_deg, setup, rule),
                        'layout': description,
                    },
                )

        if progress is not None:
            progress(f'{obstacle_count} obstacles: {seed_count} layouts done')

    return rows


def _json_value(value):
    if isinstance(value, numpy.generic):
        return value.item()

    if isinstance(value, numpy.ndarray):
        return value.tolist()

    raise TypeError(f'not JSON serialisable: {type(value).__name__}')


def _format_number(value, digits):
    return '-' if value is None else f'{value:.{digits}f}'


def print_summary(summary):
    print(
        'sweep  obstacles  method                safe_arc  on_target  floor_cut  under_0.5  '
        'drift_deg  moved>5  sweep_frac  framing_m  radial_mps  turn_dps  clearance_m  solve_s',
    )

    for entry in summary:
        print(
            f'{entry["requested_sweep_deg"]:>5.0f}  {entry["obstacle_count"]:>9}  '
            f'{entry["method"]:<20}  {entry["safe_arc_success_rate"]:>8.2f}  '
            f'{entry["on_target_success_rate"]:>9.2f}  '
            f'{entry["subject_floor_removed_count"]:>9}  '
            f'{entry["below_floor_true_shape_count"]:>9}  '
            f'{_format_number(entry["drift_deg_mean_over_successes"], 1):>9}  '
            f'{_format_number(entry["relocated_share_over_successes"], 2):>7}  '
            f'{_format_number(entry["sweep_fraction_mean"], 2):>10}  '
            f'{_format_number(entry["framing_error_m_mean"], 3):>9}  '
            f'{_format_number(entry["peak_radial_speed_mps_mean"], 3):>10}  '
            f'{_format_number(entry["peak_turn_rate_dps_mean"], 1):>8}  '
            f'{_format_number(entry["clearance_min_m_mean"], 2):>11}  '
            f'{_format_number(entry["solve_time_s_mean"], 3):>7}',
        )


def _parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--obstacle-counts',
        type=int,
        nargs='+',
        default=list(DEFAULT_OBSTACLE_COUNTS),
        help='density levels: obstacles per layout',
    )
    parser.add_argument(
        '--seeds',
        type=int,
        default=DEFAULT_SEED_COUNT,
        help='layouts per density level',
    )
    parser.add_argument(
        '--sweeps-deg',
        type=float,
        nargs='+',
        default=list(DEFAULT_SWEEPS_DEG),
        help='requested sweeps; multiples of the 5 deg angle step',
    )
    parser.add_argument('--base-seed', type=int, default=0)
    parser.add_argument(
        '--on-target-drift-deg',
        type=float,
        default=DEFAULT_ON_TARGET_DRIFT_DEG,
        help='largest end drift from the requested bearings an on-target arc may have',
    )
    parser.add_argument(
        '--sampler-tolerance-m',
        type=float,
        default=DEFAULT_SAMPLER_TOLERANCE_M,
        help='allowance under the obstacle floor for the 0.05 m surface sampling, judged '
        'against the true shapes',
    )

    return parser.parse_args(argv)


def main(argv=None):
    arguments = _parse_arguments(argv)
    setup = make_setup()
    rule = SuccessRule(
        on_target_drift_deg=arguments.on_target_drift_deg,
        sampler_tolerance_m=arguments.sampler_tolerance_m,
    )
    started = time.perf_counter()
    rows = run_benchmark(
        arguments.obstacle_counts,
        arguments.seeds,
        arguments.sweeps_deg,
        setup,
        base_seed=arguments.base_seed,
        progress=lambda message: print(message, flush=True),
        rule=rule,
    )
    summary = summarise(rows)
    runtime_s = time.perf_counter() - started
    report = {
        'arguments': {
            'obstacle_counts': arguments.obstacle_counts,
            'seeds': arguments.seeds,
            'sweeps_deg': arguments.sweeps_deg,
            'base_seed': arguments.base_seed,
            'on_target_drift_deg': arguments.on_target_drift_deg,
            'sampler_tolerance_m': arguments.sampler_tolerance_m,
        },
        'runtime_s': runtime_s,
        'settings': _settings_description(setup, arguments.sweeps_deg, rule),
        'summary': summary,
        'rows': rows,
    }
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    (arguments.output_dir / 'arc_benchmark.json').write_text(
        json.dumps(report, indent=1, default=_json_value),
    )
    write_summary_csv(summary, arguments.output_dir / 'arc_benchmark_summary.csv')
    print_summary(summary)
    print(f'{len(rows)} layout runs in {runtime_s:.1f} s')

    return 0


if __name__ == '__main__':
    sys.exit(main())
