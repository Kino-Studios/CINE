#!/usr/bin/env python3
"""Measure the filming arc in one room without a simulator, three ways, on two maps.

    python3 tools/room_arc_check.py --world living_room_v3.sdf --route route.yaml \\
        --subject-position -2.173 2.812 0.585 --subject-radius-m 0.5 \\
        --subject-height-m 1.17 --output living_room.json

The three arcs:

* `todays_five_radii`: today's generator (the planning mixins, run through the ROS
  stand-in in cine_agent/test/test_arc_radius_choice.py) choosing among its five radii.
* `best_constant_radius`: one radius for the whole arc, on the new solver's angle ring,
  picked from the radius band as the radius whose longest obstacle-free run is longest.
* `room_shaped_arc`: the new solver (arc_profile_solver.solve_arc_profile).

The two maps are `full_map` (the solver is told the whole room is known) and
`approach_visible` (only what the camera saw along the route before the entry anchor
counts as seen). The first two arcs ignore what is seen; for them the second map only
changes how much of the arc is reported as lying in unseen space.

Obstacles are the world's static collision boxes and cylinders (cine_eval.scene). The
floor is left out: the scene reader already skips the ground plane, and any box or
cylinder whose top is at most `FLOOR_TOP_LIMIT_M` above z = 0 is dropped as floor too.
Walls, ceilings and furniture stay. Each obstacle surface is sampled every 0.05 m into
the clearance field, cropped to the space the drone can reach or see.

Every arc uses the room's subject radius and height for the subject floor (today's
generator reads them from WaypointParams, so they are patched for that run).
"""

import argparse
import contextlib
import dataclasses
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

for package_path in ('cine_agent', 'cine_config', 'cine_eval', 'cine_agent/test'):
    if str(REPO_ROOT / package_path) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / package_path))

os.environ.setdefault('CINE_CONFIG_ROOT', str(REPO_ROOT / 'cine_config' / 'config'))

# The generator's mixins need a node; this harness is the one rclpy-free node in the repo.
import test_arc_radius_choice as ros_stand_in  # noqa: E402
from cine_agent.waypoint_automation.pathing.arc_profile_solver import (  # noqa: E402
    ArcProfileSettings,
    build_clearance_field,
    solve_arc_profile,
)
from cine_agent.waypoint_automation.pathing.clearance_field import VOXEL_SIZE_M  # noqa: E402
from cine_config.constants import WaypointParams  # noqa: E402
from cine_eval.scene import Box, Cylinder, distance_to_obstacle, load_world  # noqa: E402

DEFAULT_SUBJECT_NAME = 'proxy_subject'
SURFACE_SAMPLE_SPACING_M = 0.05
FLOOR_TOP_LIMIT_M = 0.02
APPROACH_VIEW_SPACING_M = 0.5
CROP_MARGIN_M = 1.0
BOUNDS_MARGIN_M = 10.0
# Sweeps are quantised to the solver's 5 degree ring, so "not worse" allows half a step.
SWEEP_TOLERANCE_DEG = 2.5
BOUND_WALL_OUTER_SPACING_M = 0.1
FLOAT_TOLERANCE = 1e-9
# gazebo_sim.launch.py: the simulated colour camera is 1152 px wide at a 497.6 px focal length.
DEFAULT_HORIZONTAL_FOV_DEG = math.degrees(2.0 * math.atan(576.0 / 497.5985575))
# gazebo_sim.launch.py: the planner's depth image is 640 x 360 at fy 276.444 px.
DEFAULT_VERTICAL_FOV_DEG = math.degrees(2.0 * math.atan(180.0 / 276.444))
# ego-planner's grid_map/max_ray_length (advanced_param.launch.py); depth_filter_maxdist is 5.0.
DEFAULT_MAX_RANGE_M = 4.5
ALTERNATIVE_HORIZONTAL_FOV_DEG = {
    'gazebo_sim.launch.py focal 497.6 px, width 1152 px': DEFAULT_HORIZONTAL_FOV_DEG,
    'camera-params.json fx 525 px, width 1152 px': math.degrees(2.0 * math.atan(576.0 / 525.0)),
    'depth camera fx 276.444 px, width 640 px': math.degrees(2.0 * math.atan(320.0 / 276.444)),
}
METHODS = ('todays_five_radii', 'best_constant_radius', 'room_shaped_arc')
MAP_MODES = ('full_map', 'approach_visible')


@dataclasses.dataclass(frozen=True)
class Subject:
    position: numpy.ndarray
    radius_m: float
    height_m: float


@dataclasses.dataclass(frozen=True)
class Camera:
    horizontal_fov_rad: float
    vertical_fov_rad: float
    max_range_m: float


@dataclasses.dataclass(frozen=True)
class Room:
    """The world's obstacles without the floor; `obstacles` still holds the subject box."""

    obstacles: list
    subject_obstacle: Box | Cylinder | None
    floor_names: list
    skipped: list

    @property
    def scenery(self):
        return [obstacle for obstacle in self.obstacles if obstacle is not self.subject_obstacle]


@dataclasses.dataclass(frozen=True)
class FlightBounds:
    """The box the waypoint generator keeps its targets inside (a scenario's flight_bounds_*)."""

    low: numpy.ndarray
    high: numpy.ndarray
    source: str

    def contains(self, points):
        points = numpy.asarray(points, dtype=float).reshape(-1, 3)

        return numpy.all(
            (points >= self.low - FLOAT_TOLERANCE) & (points <= self.high + FLOAT_TOLERANCE),
            axis=1,
        )


@dataclasses.dataclass(frozen=True)
class TodaysArc:
    points: numpy.ndarray
    static_world: numpy.ndarray
    start_index: int
    end_index: int
    log_lines: list


@dataclasses.dataclass(frozen=True)
class ArcFrame:
    """The solver's angle ring for one pair of anchors, rebuilt from its documented rule."""

    centre: numpy.ndarray
    entry_bearing_rad: float
    exit_bearing_rad: float
    direction: float
    elevation_rad: float
    midpoint_rad: float
    ring_count: int
    requested_steps: int
    angle_step_rad: float

    @classmethod
    def from_anchors(cls, centre, entry_anchor, exit_anchor, angle_step_rad):
        entry_offset = numpy.asarray(entry_anchor, dtype=float) - centre
        exit_offset = numpy.asarray(exit_anchor, dtype=float) - centre
        entry_bearing = math.atan2(entry_offset[1], entry_offset[0])
        exit_bearing = math.atan2(exit_offset[1], exit_offset[0])
        turn = math.remainder(exit_bearing - entry_bearing, 2.0 * math.pi)
        elevation_rad = 0.5 * sum(
            math.atan2(offset[2], math.hypot(offset[0], offset[1]))
            for offset in (entry_offset, exit_offset)
        )

        return cls(
            centre=numpy.asarray(centre, dtype=float),
            entry_bearing_rad=entry_bearing,
            exit_bearing_rad=exit_bearing,
            direction=math.copysign(1.0, turn),
            elevation_rad=elevation_rad,
            midpoint_rad=entry_bearing + turn / 2.0,
            ring_count=round(2.0 * math.pi / angle_step_rad),
            requested_steps=max(1, round(abs(turn) / angle_step_rad)),
            angle_step_rad=angle_step_rad,
        )

    def ring_angles(self, positions):
        offsets = numpy.asarray(positions) - self.ring_count // 2

        return self.midpoint_rad + self.direction * offsets * self.angle_step_rad

    def points_at(self, angles_rad, radii_m):
        return self.centre + numpy.asarray(radii_m)[..., None] * directions(
            numpy.asarray(angles_rad, dtype=float),
            self.elevation_rad,
        )


def directions(angles_rad, elevation_rad):
    horizontal = math.cos(elevation_rad)

    return numpy.stack(
        [
            horizontal * numpy.cos(angles_rad),
            horizontal * numpy.sin(angles_rad),
            numpy.full_like(angles_rad, math.sin(elevation_rad)),
        ],
        axis=-1,
    )


def read_route(route_path):
    """The waypoints yaml (a list of [x, y, z] points) as an (N, 3) array."""

    route = numpy.array(yaml.safe_load(Path(route_path).read_text(encoding='utf-8')), dtype=float)
    if route.ndim != 2 or route.shape[1] != 3 or len(route) < 2:
        raise ValueError(f'{route_path} must list at least two [x, y, z] points')

    return route


def _top_m(obstacle):
    if isinstance(obstacle, Cylinder):
        return float(obstacle.centre[2] + obstacle.length / 2.0)

    return float(obstacle.centre[2] + obstacle.size[2] / 2.0)


def load_room(world_path, subject_name=DEFAULT_SUBJECT_NAME):
    world = load_world(Path(world_path))
    floor = [obstacle for obstacle in world.obstacles if _top_m(obstacle) <= FLOOR_TOP_LIMIT_M]
    kept = [obstacle for obstacle in world.obstacles if _top_m(obstacle) > FLOOR_TOP_LIMIT_M]
    subject_obstacle = next((obstacle for obstacle in kept if obstacle.name == subject_name), None)

    return Room(
        obstacles=kept,
        subject_obstacle=subject_obstacle,
        floor_names=[obstacle.name for obstacle in floor],
        skipped=list(world.skipped),
    )


def _even_steps(half_extent_m, spacing_m):
    count = max(2, math.ceil(2.0 * half_extent_m / spacing_m - FLOAT_TOLERANCE) + 1)

    return numpy.linspace(-half_extent_m, half_extent_m, count)


def _box_surface_points(box, spacing_m):
    half_size = numpy.asarray(box.size, dtype=float) / 2.0
    axis_steps = [_even_steps(half, spacing_m) for half in half_size]
    faces = []

    for normal_axis in range(3):
        first_axis, second_axis = [axis for axis in range(3) if axis != normal_axis]
        first, second = numpy.meshgrid(
            axis_steps[first_axis],
            axis_steps[second_axis],
            indexing='ij',
        )

        for sign in (-1.0, 1.0):
            face = numpy.empty((first.size, 3))
            face[:, normal_axis] = sign * half_size[normal_axis]
            face[:, first_axis] = first.ravel()
            face[:, second_axis] = second.ravel()
            faces.append(face)

    local = numpy.concatenate(faces)
    cosine, sine = math.cos(box.yaw), math.sin(box.yaw)
    rotated = numpy.column_stack(
        [
            cosine * local[:, 0] - sine * local[:, 1],
            sine * local[:, 0] + cosine * local[:, 1],
            local[:, 2],
        ],
    )

    return rotated + numpy.asarray(box.centre, dtype=float)


def _ring(radius_m, height_m, spacing_m):
    count = max(1, math.ceil(2.0 * math.pi * radius_m / spacing_m - FLOAT_TOLERANCE))
    angles = numpy.linspace(0.0, 2.0 * math.pi, count, endpoint=False)

    return numpy.column_stack(
        [radius_m * numpy.cos(angles), radius_m * numpy.sin(angles), numpy.full(count, height_m)],
    )


def _cylinder_surface_points(cylinder, spacing_m):
    half_length = cylinder.length / 2.0
    side = [
        _ring(cylinder.radius, height, spacing_m) for height in _even_steps(half_length, spacing_m)
    ]
    cap_radii = numpy.linspace(
        0.0,
        cylinder.radius,
        max(2, math.ceil(cylinder.radius / spacing_m - FLOAT_TOLERANCE) + 1),
    )
    caps = [
        _ring(cap_radius, height, spacing_m)
        for cap_radius in cap_radii
        for height in (-half_length, half_length)
    ]

    return numpy.concatenate(side + caps) + numpy.asarray(cylinder.centre, dtype=float)


def sample_surface_points(obstacle, spacing_m=SURFACE_SAMPLE_SPACING_M):
    """Points on the obstacle's surface, no farther apart than `spacing_m` along it."""

    if isinstance(obstacle, Cylinder):
        return _cylinder_surface_points(obstacle, spacing_m)

    return _box_surface_points(obstacle, spacing_m)


def route_margin_bounds(route, subject):
    """Stand-in flight bounds when none are given: route and subject widened by 10 m."""

    low = numpy.minimum(route.min(axis=0), subject.position) - BOUNDS_MARGIN_M
    high = numpy.maximum(route.max(axis=0), subject.position) + BOUNDS_MARGIN_M
    low[2] = 0.0

    return FlightBounds(low=low, high=high, source='route_margin')


def bound_wall_points(bounds, region_low, region_high, floor_m):
    """Obstacle points in layers outside each bounds face, so the solver treats outside as blocked.

    The solver takes no bounds, so the bounds become obstacles in its field. The first
    layer sits `floor_m` outside each face: a point inside the bounds keeps at least
    `floor_m` from it, and a point just outside does not. Further layers every `floor_m`
    reach the far edge of the region the arc can reach, so no point of that region
    outside the bounds sits more than `floor_m / 2` from a layer.
    """

    layers = [numpy.empty((0, 3))]

    for axis in range(3):
        across = [other for other in range(3) if other != axis]

        for side, face in ((-1.0, bounds.low[axis]), (1.0, bounds.high[axis])):
            far_edge_m = (region_high[axis] - face) if side > 0 else (face - region_low[axis])
            layer_count = max(0, math.ceil(far_edge_m / floor_m) + 1)
            offsets_m = floor_m * numpy.arange(1, layer_count + 1)
            for layer_number, offset_m in enumerate(offsets_m):
                level = face + side * offset_m
                if not region_low[axis] <= level <= region_high[axis]:
                    continue

                spacing_m = (
                    SURFACE_SAMPLE_SPACING_M if layer_number == 0 else BOUND_WALL_OUTER_SPACING_M
                )
                first, second = (
                    numpy.arange(region_low[other], region_high[other] + spacing_m, spacing_m)
                    for other in across
                )
                grid = numpy.stack(numpy.meshgrid(first, second, indexing='ij'), axis=-1)
                layer = numpy.empty((grid.shape[0] * grid.shape[1], 3))
                layer[:, across] = grid.reshape(-1, 2)
                layer[:, axis] = level
                layers.append(layer)

    return numpy.concatenate(layers)


def seen_obstacle_points(field, points):
    """The obstacle points some added view saw: those whose voxel touches seen space.

    A ray stops in the first voxel holding an obstacle point and marks only the voxels
    before it seen. It steps half a voxel, so the last voxel it marks is one of the 26
    around the voxel it hit.
    """

    neighbour_offsets = VOXEL_SIZE_M * numpy.array(
        [
            [step_x, step_y, step_z]
            for step_x in (-1, 0, 1)
            for step_y in (-1, 0, 1)
            for step_z in (-1, 0, 1)
            if (step_x, step_y, step_z) != (0, 0, 0)
        ],
    )
    seen = numpy.zeros(len(points), dtype=bool)

    for offset in neighbour_offsets:
        seen |= field.is_seen(points + offset)

    return points[seen]


def clear_windows(bearings_deg, open_flags, step_deg):
    """Runs of open bearings around the ring, widest first, as from/to/width in degrees."""

    open_flags = numpy.asarray(open_flags, dtype=bool)
    count = len(open_flags)

    if open_flags.all():
        return [{'from_deg': bearings_deg[0], 'to_deg': bearings_deg[-1], 'width_deg': 360.0}]

    shift = int(numpy.argmin(open_flags))
    rolled = numpy.roll(open_flags, -shift).astype(int)
    edges = numpy.diff(numpy.concatenate(([0], rolled, [0])))
    rises = numpy.nonzero(edges == 1)[0]
    falls = numpy.nonzero(edges == -1)[0]
    windows = [
        {
            'from_deg': float(bearings_deg[(rise + shift) % count]),
            'to_deg': float(bearings_deg[(fall - 1 + shift) % count]),
            'width_deg': float((fall - rise - 1) * step_deg),
        }
        for rise, fall in zip(rises, falls)
    ]

    return sorted(windows, key=lambda window: -window['width_deg'])


def _crop(points, low, high):
    inside = numpy.all((points >= low) & (points <= high), axis=1)

    return points[inside]


def subject_body_gap_m(points, subject, airframe_radius_m):
    """Airframe-to-body gap for a subject cylinder standing on the ground, as path_builder."""

    horizontal_m = numpy.hypot(
        points[..., 0] - subject.position[0],
        points[..., 1] - subject.position[1],
    )
    outside_radius_m = numpy.maximum(0.0, horizontal_m - subject.radius_m)
    above_head_m = numpy.maximum(0.0, points[..., 2] - subject.height_m)

    return numpy.hypot(outside_radius_m, above_head_m) - airframe_radius_m


def subject_floor_radii(frame, subject, settings):
    """The solver's radius grid from the first radius clear of the subject floor to the cap."""

    radius_grid = settings.radius_step_m * numpy.arange(
        1,
        math.floor(settings.radius_cap_m / settings.radius_step_m + FLOAT_TOLERANCE) + 1,
    )
    grid_points = frame.points_at(numpy.zeros(len(radius_grid)), radius_grid)
    gap_m = subject_body_gap_m(grid_points, subject, settings.airframe_radius_m)
    too_close = gap_m < settings.subject_clearance_m - FLOAT_TOLERANCE

    return radius_grid[too_close.nonzero()[0].max() + 1 :] if too_close.any() else radius_grid


def choose_window(feasible, requested_steps):
    """The solver's window rule: the requested sweep inside the longest feasible run.

    The ring's middle position is the anchors' midpoint; equal-length runs go to the one
    nearest it, and a run longer than requested is cut to the requested sweep centred on
    the midpoint, clamped inside the run. None when no run holds two samples.
    """

    count = len(feasible)
    middle = count // 2

    if feasible.all():
        run_start, run_length = 0, count
    else:
        shift = int(numpy.argmin(feasible))
        rolled = numpy.roll(feasible, -shift).astype(int)
        edges = numpy.diff(numpy.concatenate(([0], rolled, [0])))
        rises = numpy.nonzero(edges == 1)[0]
        falls = numpy.nonzero(edges == -1)[0]

        if not len(rises):
            return None

        starts = rises + shift
        lengths = falls - rises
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


def _unwrapped_window_angles(frame, positions):
    angles = frame.ring_angles(positions)

    return angles - 2.0 * math.pi * round(angles[0] / (2.0 * math.pi))


def _constant_radius_waypoints(frame, positions, radius_m, settings):
    """The waypoints the arc is flown through: evenly spaced, at most one spacing apart."""

    angles = _unwrapped_window_angles(frame, positions)
    arc_length_m = abs(angles[-1] - angles[0]) * radius_m * math.cos(frame.elevation_rad)
    point_count = max(2, math.ceil(arc_length_m / settings.waypoint_spacing_m) + 1)

    return frame.points_at(numpy.linspace(angles[0], angles[-1], point_count), radius_m)


def _constant_radius_window(field, frame, radius_m, settings, bounds):
    """Ring positions of the longest obstacle-free in-bounds run at one radius, dense-checked.

    The dense check runs along the straight segments between the waypoints the arc returns,
    since those are what is flown; they cut inside the ring between waypoints.
    """

    ring_points = frame.points_at(frame.ring_angles(numpy.arange(frame.ring_count)), radius_m)
    feasible = (field.distance_to_obstacle(ring_points) >= settings.obstacle_floor_m) & (
        bounds.contains(ring_points)
    )

    for _ in range(settings.max_dense_check_reruns + 1):
        positions = choose_window(feasible, frame.requested_steps)
        if positions is None:
            return None

        fine_points = _densified(
            _constant_radius_waypoints(frame, positions, radius_m, settings),
            settings.dense_check_step_m,
        )
        failing = (field.distance_to_obstacle(fine_points) < settings.obstacle_floor_m) | (
            ~bounds.contains(fine_points)
        )
        if not failing.any():
            return positions

        sample_fraction = failing.argmax() / (len(fine_points) - 1)
        nearest_sample = int(numpy.rint(sample_fraction * (len(positions) - 1)))
        feasible[positions[nearest_sample] % frame.ring_count] = False

    return None


def best_constant_radius_arc(field, frame, subject, settings, bounds):
    """(radius, points) of the constant radius whose feasible run is longest, or None.

    Equal-length runs go to the radius nearest the desired framing distance.
    """

    best = None

    for radius_m in subject_floor_radii(frame, subject, settings):
        positions = _constant_radius_window(field, frame, radius_m, settings, bounds)
        if positions is None:
            continue

        # Every segment between equally spaced waypoints dips equally far inside the ring,
        # so a segment under the subject floor rules out the whole radius.
        segment_points = _densified(
            _constant_radius_waypoints(frame, positions, radius_m, settings),
            settings.dense_check_step_m,
        )
        subject_gap_m = subject_body_gap_m(segment_points, subject, settings.airframe_radius_m)
        if subject_gap_m.min() < settings.subject_clearance_m - FLOAT_TOLERANCE:
            continue

        rank = (len(positions), -abs(radius_m - settings.desired_distance_m))
        if best is None or rank > best[0]:
            best = (rank, float(radius_m), positions)

    if best is None:
        return None

    _, radius_m, positions = best

    return radius_m, _constant_radius_waypoints(frame, positions, radius_m, settings)


def todays_arc(route, subject, bounds, patch_subject_floor=True):
    """Today's generator on this route; with `patch_subject_floor`, the room's subject size."""

    node = ros_stand_in.ArcPlanningNode()
    node.static_waypoints = [tuple(float(value) for value in point) for point in route]
    node.world_bounds_min = tuple(float(value) for value in bounds.low)
    node.world_bounds_max = tuple(float(value) for value in bounds.high)
    node.start_pos = node.static_waypoints[0]
    node.current_pos = node.start_pos
    node.target_world = tuple(float(value) for value in subject.position)

    with contextlib.ExitStack() as patches:
        if patch_subject_floor:
            patches.enter_context(
                patch.object(WaypointParams, 'ARC_SUBJECT_RADIUS_M', subject.radius_m),
            )
            patches.enter_context(
                patch.object(WaypointParams, 'ARC_SUBJECT_HEIGHT_M', subject.height_m),
            )

        node.generate_cinematographic_waypoints()

    return TodaysArc(
        points=numpy.array(node.viz_data.get('cinematographic_waypoints') or [], dtype=float),
        static_world=numpy.array(node.viz_data['static_world'], dtype=float),
        start_index=int(node.viz_data['start_idx']),
        end_index=int(node.viz_data['end_idx']),
        log_lines=[line for line in node.logger.info_messages if 'Arc radius' in line],
    )


def approach_views(route, entry_index, spacing_m=APPROACH_VIEW_SPACING_M):
    """(position, forward) camera poses every `spacing_m` from the route start to the entry.

    The camera faces along the direction of travel; the entry anchor itself is included.
    """

    if entry_index == 0:
        return [(route[0], route[1] - route[0])]

    views = []

    for start, end in zip(route[:entry_index], route[1 : entry_index + 1]):
        length_m = float(numpy.linalg.norm(end - start))
        if length_m < FLOAT_TOLERANCE:
            continue

        forward = (end - start) / length_m
        views.extend(
            (start + travelled * forward, forward)
            for travelled in numpy.arange(0.0, length_m, spacing_m)
        )

    views.append((route[entry_index], views[-1][1]))

    return views


def _densified(points, step_m):
    pieces = [points[:1]]

    for start, end in zip(points[:-1], points[1:]):
        cuts = max(1, math.ceil(float(numpy.linalg.norm(end - start)) / step_m))
        fractions = numpy.arange(1, cuts + 1)[:, None] / cuts
        pieces.append(start + fractions * (end - start))

    return numpy.concatenate(pieces)


def _degrees(angle_rad):
    return round(math.degrees(angle_rad), 3)


def _wrapped_degrees(angle_rad):
    return _degrees(math.remainder(angle_rad, 2.0 * math.pi))


def _nearest_scenery(points, room):
    """(distance, obstacle name, point index) of the scenery obstacle nearest any point."""

    best = (math.inf, None, 0)

    for obstacle in room.scenery:
        distances = distance_to_obstacle(points, obstacle)
        index = int(numpy.argmin(distances))
        if distances[index] < best[0]:
            best = (float(distances[index]), obstacle.name, index)

    return best


def arc_metrics(points, frame, field, room, subject, settings, map_mode, bounds):
    """Sweep, distances, clearances, unseen share and anchor drift of one arc."""

    offsets = points - frame.centre
    bearings = numpy.unwrap(numpy.arctan2(offsets[:, 1], offsets[:, 0]))
    radii_m = numpy.linalg.norm(offsets, axis=1)
    horizontal_m = numpy.hypot(offsets[:, 0], offsets[:, 1])
    dense = _densified(points, settings.dense_check_step_m)
    analytic_m, nearest_name, nearest_index = _nearest_scenery(dense, room)
    nearest_offset = dense[nearest_index] - frame.centre
    subject_box_gap = (
        float(distance_to_obstacle(dense, room.subject_obstacle).min())
        if room.subject_obstacle is not None
        else None
    )
    unseen_fraction = 0.0 if map_mode == 'full_map' else float(numpy.mean(~field.is_seen(dense)))

    return {
        'feasible': True,
        'reason': '',
        'sweep_deg': _degrees(float(bearings.max() - bearings.min())),
        'radius_min_m': float(radii_m.min()),
        'radius_max_m': float(radii_m.max()),
        'horizontal_radius_min_m': float(horizontal_m.min()),
        'horizontal_radius_max_m': float(horizontal_m.max()),
        'clearance_sampled_min_m': float(field.distance_to_obstacle(dense).min()),
        'clearance_analytic_min_m': analytic_m,
        'nearest_obstacle': nearest_name,
        'nearest_obstacle_bearing_deg': _wrapped_degrees(
            math.atan2(nearest_offset[1], nearest_offset[0]),
        ),
        'subject_box_gap_min_m': subject_box_gap,
        'subject_body_gap_min_m': float(
            subject_body_gap_m(dense, subject, settings.airframe_radius_m).min(),
        ),
        'unseen_fraction': unseen_fraction,
        'outside_bounds_count': int(numpy.count_nonzero(~bounds.contains(dense))),
        'entry_bearing_deg': _wrapped_degrees(bearings[0]),
        'exit_bearing_deg': _wrapped_degrees(bearings[-1]),
        'anchor_entry_bearing_deg': _wrapped_degrees(frame.entry_bearing_rad),
        'anchor_exit_bearing_deg': _wrapped_degrees(frame.exit_bearing_rad),
        'entry_drift_deg': _wrapped_degrees(bearings[0] - frame.entry_bearing_rad),
        'exit_drift_deg': _wrapped_degrees(bearings[-1] - frame.exit_bearing_rad),
        'point_count': len(points),
        'points': points.round(4).tolist(),
    }


def _infeasible_row(reason):
    return {'feasible': False, 'reason': reason, 'sweep_deg': 0.0}


def ring_report(field, frame, room, subject, settings, map_mode, bounds):
    """Per world bearing, every angle step: clearance at r_min, its nearest obstacle, reach.

    The reach is the largest radius before the first one that is too close to an obstacle
    or outside the flight bounds; None when r_min itself is closed.
    """

    radii_m = subject_floor_radii(frame, subject, settings)
    bearings_rad = settings.angle_step_rad * numpy.arange(frame.ring_count)
    entries = []

    for bearing_rad in bearings_rad:
        cell_points = frame.points_at(numpy.full(len(radii_m), bearing_rad), radii_m)
        clearance_m = field.distance_to_obstacle(cell_points)
        in_bounds = bounds.contains(cell_points)
        blocked = numpy.nonzero((clearance_m < settings.obstacle_floor_m) | ~in_bounds)[0]
        reach_count = int(blocked[0]) if len(blocked) else len(radii_m)
        analytic_m, nearest_name, _ = _nearest_scenery(cell_points[:1], room)
        entry = {
            'bearing_deg': round(math.degrees(bearing_rad), 6),
            'r_min_m': float(radii_m[0]),
            'clearance_sampled_m': float(clearance_m[0]),
            'clearance_analytic_m': analytic_m,
            'nearest_obstacle': nearest_name,
            'in_bounds': bool(in_bounds[0]),
            'reach_m': float(radii_m[reach_count - 1]) if reach_count else None,
        }

        if map_mode == 'approach_visible':
            entry['seen'] = bool(field.is_seen(cell_points[:1])[0])

        entries.append(entry)

    return entries


def evaluate_gate(rows, required_sweep_deg, obstacle_floor_m):
    """Rows with a `gate` verdict added; the input rows are left unchanged.

    The sweep must reach `required_sweep_deg`, or with none given, today's sweep on the
    same map less half an angle step (never below zero). Both clearances must reach
    `obstacle_floor_m`, and no point may leave the flight bounds.
    """

    todays_sweeps = {
        row['map_mode']: row['sweep_deg'] for row in rows if row['method'] == 'todays_five_radii'
    }
    gated = []

    for row in rows:
        if required_sweep_deg is not None:
            sweep_target = required_sweep_deg
        else:
            sweep_target = max(
                0.0,
                todays_sweeps.get(row['map_mode'], 0.0) - SWEEP_TOLERANCE_DEG,
            )

        feasible = bool(row.get('feasible'))
        sweep_ok = feasible and row['sweep_deg'] >= sweep_target
        floor_ok = feasible and all(
            row.get(key) is not None and row[key] >= obstacle_floor_m
            for key in ('clearance_sampled_min_m', 'clearance_analytic_min_m')
        )
        in_bounds_ok = feasible and row.get('outside_bounds_count', 0) == 0
        gate = {
            'sweep_target_deg': sweep_target,
            'sweep': sweep_ok,
            'obstacle_floor': floor_ok,
            'in_bounds': in_bounds_ok,
            'pass': sweep_ok and floor_ok and in_bounds_ok,
        }
        gated.append({**row, 'gate': gate})

    return gated


def run_check(
    world_path,
    route,
    subject,
    camera,
    subject_name=DEFAULT_SUBJECT_NAME,
    required_sweep_deg=None,
    flight_bounds=None,
):
    """Every method on both maps, gated, with the ring diagnostics, as one JSON-ready dict.

    Clearance is always scored against every obstacle (`field`). The constant-radius and
    room-shaped arcs plan on their own field: every obstacle on the full map, only the
    obstacles the approach views saw on the approach-visible map, and in both the flight
    bounds as walls.
    """

    route = numpy.asarray(route, dtype=float)
    bounds = flight_bounds if flight_bounds is not None else route_margin_bounds(route, subject)
    settings = dataclasses.replace(
        ArcProfileSettings.from_constants(),
        subject_radius_m=float(subject.radius_m),
        subject_height_m=float(subject.height_m),
    )
    room = load_room(world_path, subject_name)
    reach_low = numpy.minimum(route.min(axis=0), subject.position)
    reach_high = numpy.maximum(route.max(axis=0), subject.position)
    crop_margin_m = camera.max_range_m + CROP_MARGIN_M
    obstacle_points = _crop(
        numpy.concatenate([sample_surface_points(obstacle) for obstacle in room.obstacles]),
        reach_low - crop_margin_m,
        reach_high + crop_margin_m,
    )
    field = build_clearance_field(obstacle_points, subject.position, settings)

    today = todays_arc(route, subject, bounds)
    today_with_config_subject = todays_arc(route, subject, bounds, patch_subject_floor=False)
    entry_anchor = today.static_world[today.start_index]
    exit_anchor = today.static_world[today.end_index]
    frame = ArcFrame.from_anchors(
        subject.position,
        entry_anchor,
        exit_anchor,
        settings.angle_step_rad,
    )
    reach_m = settings.radius_cap_m + 2.0 * settings.obstacle_floor_m
    wall_points = bound_wall_points(
        bounds,
        subject.position - reach_m,
        subject.position + reach_m,
        settings.obstacle_floor_m,
    )
    rows = []
    rings = {}
    constant_radii_m = {}
    planning_point_counts = {}
    views = approach_views(route, today.start_index)

    for map_mode in MAP_MODES:
        known_points = obstacle_points

        if map_mode == 'approach_visible':
            for position, forward in views:
                field.add_view(
                    position,
                    forward,
                    camera.horizontal_fov_rad,
                    camera.vertical_fov_rad,
                    camera.max_range_m,
                )

            known_points = seen_obstacle_points(field, obstacle_points)

        planning_field = build_clearance_field(
            numpy.concatenate([known_points, wall_points]),
            subject.position,
            settings,
        )

        if map_mode == 'approach_visible':
            for position, forward in views:
                planning_field.add_view(
                    position,
                    forward,
                    camera.horizontal_fov_rad,
                    camera.vertical_fov_rad,
                    camera.max_range_m,
                )

        planning_point_counts[map_mode] = len(known_points)

        constant = best_constant_radius_arc(planning_field, frame, subject, settings, bounds)
        constant_radii_m[map_mode] = constant[0] if constant is not None else None
        arcs = {
            'todays_five_radii': today.points if len(today.points) >= 2 else None,
            'best_constant_radius': constant[1] if constant is not None else None,
        }
        for method, points in arcs.items():
            row = (
                arc_metrics(points, frame, field, room, subject, settings, map_mode, bounds)
                if points is not None
                else _infeasible_row('no arc was produced')
            )
            rows.append({'method': method, 'map_mode': map_mode, **row})

        profile = solve_arc_profile(
            planning_field,
            subject.position,
            entry_anchor,
            exit_anchor,
            settings,
            map_fully_known=map_mode == 'full_map',
        )
        row = (
            arc_metrics(profile.points, frame, field, room, subject, settings, map_mode, bounds)
            if profile.feasible
            else _infeasible_row(profile.reason)
        )
        row['dense_check_reruns'] = profile.dense_check_reruns
        rows.append({'method': 'room_shaped_arc', 'map_mode': map_mode, **row})
        rings[map_mode] = ring_report(field, frame, room, subject, settings, map_mode, bounds)

    gated = evaluate_gate(rows, required_sweep_deg, settings.obstacle_floor_m)
    todays_config_points = today_with_config_subject.points
    todays_config_sweep_deg = (
        arc_metrics(
            todays_config_points,
            frame,
            field,
            room,
            subject,
            settings,
            'full_map',
            bounds,
        )['sweep_deg']
        if len(todays_config_points) >= 2
        else 0.0
    )
    full_map_ring = rings['full_map']
    windows = clear_windows(
        [entry['bearing_deg'] for entry in full_map_ring],
        [entry['reach_m'] is not None for entry in full_map_ring],
        math.degrees(settings.angle_step_rad),
    )

    return {
        'world': str(world_path),
        'route': route.tolist(),
        'flight_bounds': {
            'min': [float(value) for value in bounds.low],
            'max': [float(value) for value in bounds.high],
            'source': bounds.source,
        },
        'subject': {
            'name': subject_name,
            'position': [float(value) for value in subject.position],
            'radius_m': float(subject.radius_m),
            'height_m': float(subject.height_m),
            'box_found': room.subject_obstacle is not None,
        },
        'camera': {
            'horizontal_fov_deg': math.degrees(camera.horizontal_fov_rad),
            'vertical_fov_deg': math.degrees(camera.vertical_fov_rad),
            'max_range_m': camera.max_range_m,
            'horizontal_fov_alternatives_deg': ALTERNATIVE_HORIZONTAL_FOV_DEG,
            'approach_view_count': len(views),
        },
        'map': {
            'floor_names': room.floor_names,
            'skipped_models': room.skipped,
            'obstacle_count': len(room.obstacles),
            'obstacle_point_count': len(obstacle_points),
            'planning_obstacle_point_count': planning_point_counts,
            'bound_wall_point_count': len(wall_points),
            'surface_sample_spacing_m': SURFACE_SAMPLE_SPACING_M,
        },
        'anchors': {
            'start_index': today.start_index,
            'end_index': today.end_index,
            'entry': entry_anchor.tolist(),
            'exit': exit_anchor.tolist(),
            'requested_sweep_deg': _degrees(frame.requested_steps * frame.angle_step_rad),
            'elevation_deg': _degrees(frame.elevation_rad),
        },
        'settings': {
            'subject_floor_radius_m': float(subject_floor_radii(frame, subject, settings)[0]),
            'desired_distance_m': settings.desired_distance_m,
            'radius_cap_m': settings.radius_cap_m,
            'obstacle_floor_m': settings.obstacle_floor_m,
            'subject_clearance_m': settings.subject_clearance_m,
            'airframe_radius_m': settings.airframe_radius_m,
            'angle_step_deg': math.degrees(settings.angle_step_rad),
        },
        'todays_radius_log': today.log_lines,
        'best_constant_radius_m': constant_radii_m,
        'clear_windows': {
            'radius_m': float(subject_floor_radii(frame, subject, settings)[0]),
            'anchor_bearings_deg': [
                _wrapped_degrees(frame.entry_bearing_rad) % 360.0,
                _wrapped_degrees(frame.exit_bearing_rad) % 360.0,
            ],
            'windows': windows,
        },
        'todays_config_subject': {
            'subject_radius_m': float(WaypointParams.ARC_SUBJECT_RADIUS_M),
            'subject_height_m': float(WaypointParams.ARC_SUBJECT_HEIGHT_M),
            'radius_log': today_with_config_subject.log_lines,
            'sweep_deg': todays_config_sweep_deg,
        },
        'required_sweep_deg': required_sweep_deg,
        'verdict': {
            map_mode: next(
                row['gate']['pass']
                for row in gated
                if row['method'] == 'room_shaped_arc' and row['map_mode'] == map_mode
            )
            for map_mode in MAP_MODES
        },
        'results': gated,
        'ring': rings,
    }


def _json_value(value):
    if isinstance(value, numpy.generic):
        return value.item()

    if isinstance(value, numpy.ndarray):
        return value.tolist()

    raise TypeError(f'not JSON serialisable: {type(value).__name__}')


def _format_number(value, digits=2):
    return '-' if value is None else f'{value:.{digits}f}'


def print_table(report):
    print(f'{report["world"]}: requested sweep {report["anchors"]["requested_sweep_deg"]} deg')
    clear = report['clear_windows']
    window_text = ', '.join(
        f'{window["from_deg"]:.0f}-{window["to_deg"]:.0f} ({window["width_deg"]:.0f})'
        for window in clear['windows']
    )
    print(
        f'clear in-bounds windows at r {clear["radius_m"]:.2f} m, anchors at '
        f'{clear["anchor_bearings_deg"][0]:.1f} and {clear["anchor_bearings_deg"][1]:.1f} deg: '
        f'{window_text}',
    )
    print(
        'method               map               sweep  r_min  r_max  clr_s  clr_a  unseen'
        '  out  drift_in  drift_out  pass',
    )

    for row in report['results']:
        print(
            f'{row["method"]:<20} {row["map_mode"]:<16} {_format_number(row["sweep_deg"], 1):>6} '
            f'{_format_number(row.get("radius_min_m")):>6} '
            f'{_format_number(row.get("radius_max_m")):>6} '
            f'{_format_number(row.get("clearance_sampled_min_m")):>6} '
            f'{_format_number(row.get("clearance_analytic_min_m")):>6} '
            f'{_format_number(row.get("unseen_fraction")):>7} '
            f'{row.get("outside_bounds_count", "-"):>4} '
            f'{_format_number(row.get("entry_drift_deg"), 1):>9} '
            f'{_format_number(row.get("exit_drift_deg"), 1):>10}  {row["gate"]["pass"]}',
        )


def _parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--world', type=Path, required=True, help='Gazebo world (.sdf)')
    parser.add_argument('--route', type=Path, required=True, help='waypoints yaml, [x, y, z] list')
    parser.add_argument(
        '--subject-position',
        type=float,
        nargs=3,
        required=True,
        metavar=('X', 'Y', 'Z'),
    )
    parser.add_argument('--subject-radius-m', type=float, required=True)
    parser.add_argument('--subject-height-m', type=float, required=True)
    parser.add_argument('--subject-name', default=DEFAULT_SUBJECT_NAME)
    parser.add_argument('--output', type=Path, required=True, help='JSON report path')
    parser.add_argument(
        '--required-sweep-deg',
        type=float,
        default=None,
        help='sweep the solver must reach; without it, the solver must match today',
    )
    parser.add_argument('--horizontal-fov-deg', type=float, default=DEFAULT_HORIZONTAL_FOV_DEG)
    parser.add_argument('--vertical-fov-deg', type=float, default=DEFAULT_VERTICAL_FOV_DEG)
    parser.add_argument('--max-range-m', type=float, default=DEFAULT_MAX_RANGE_M)

    for bound_name in ('min', 'max'):
        parser.add_argument(
            f'--flight-bounds-{bound_name}',
            type=float,
            nargs=3,
            default=None,
            metavar=('X', 'Y', 'Z'),
            help=f"the scenario's flight_bounds_{bound_name}; without both, route +-10 m",
        )

    arguments = parser.parse_args(argv)
    if (arguments.flight_bounds_min is None) != (arguments.flight_bounds_max is None):
        parser.error('give --flight-bounds-min and --flight-bounds-max together')

    return arguments


def main(argv=None):
    arguments = _parse_arguments(argv)
    subject = Subject(
        position=numpy.array(arguments.subject_position, dtype=float),
        radius_m=arguments.subject_radius_m,
        height_m=arguments.subject_height_m,
    )
    camera = Camera(
        horizontal_fov_rad=math.radians(arguments.horizontal_fov_deg),
        vertical_fov_rad=math.radians(arguments.vertical_fov_deg),
        max_range_m=arguments.max_range_m,
    )
    report = run_check(
        arguments.world,
        read_route(arguments.route),
        subject,
        camera,
        subject_name=arguments.subject_name,
        required_sweep_deg=arguments.required_sweep_deg,
        flight_bounds=(
            FlightBounds(
                low=numpy.array(arguments.flight_bounds_min, dtype=float),
                high=numpy.array(arguments.flight_bounds_max, dtype=float),
                source='command_line',
            )
            if arguments.flight_bounds_min is not None
            else None
        ),
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=1, default=_json_value))
    print_table(report)

    return 0


if __name__ == '__main__':
    sys.exit(main())
