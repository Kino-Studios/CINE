"""ROS-free glue between the waypoint generator and the room-shaped arc solver.

Design notes (inflation margins, view budget, commit horizon): docs/room-shaped-arc.md.
"""

import collections
import dataclasses
import math

import numpy
from cine_config.constants import CinematicConstraints, WaypointParams

from .clearance_field import VOXEL_SIZE_M, ClearanceField

FIRST_WALL_LAYER_SPACING_M = 0.05
OUTER_WALL_LAYER_SPACING_M = 0.1
VIEW_HISTORY_LENGTH = 200


@dataclasses.dataclass(frozen=True)
class RoomArcRosSettings:
    """The generator's own numbers for the room-shaped arc; the solver's are separate."""

    enabled: bool
    replan_period_s: float
    committed_horizon_s: float
    occupancy_topic: str
    occupancy_max_age_s: float
    occupancy_inflation_m: float
    speed_caps_topic: str
    view_spacing_m: float
    max_views: int
    horizontal_fov_rad: float
    vertical_fov_rad: float
    camera_max_range_m: float
    replan_change_tolerance_m: float
    minimum_goal_spacing_m: float
    approach_speed_mps: float

    @classmethod
    def from_constants(cls):
        params = WaypointParams

        return cls(
            enabled=bool(params.ROOM_ARC_ENABLED),
            replan_period_s=1.0 / float(params.ROOM_ARC_REPLAN_RATE_HZ),
            committed_horizon_s=float(params.ROOM_ARC_COMMITTED_HORIZON_S),
            occupancy_topic=str(params.ROOM_ARC_OCCUPANCY_TOPIC),
            occupancy_max_age_s=float(params.ROOM_ARC_OCCUPANCY_MAX_AGE_S),
            occupancy_inflation_m=float(params.ROOM_ARC_OCCUPANCY_INFLATION_M),
            speed_caps_topic=str(params.ROOM_ARC_SPEED_CAPS_TOPIC),
            view_spacing_m=float(params.ROOM_ARC_VIEW_SPACING_M),
            max_views=int(params.ROOM_ARC_MAX_VIEWS),
            horizontal_fov_rad=math.radians(float(params.ROOM_ARC_CAMERA_HORIZONTAL_FOV_DEG)),
            vertical_fov_rad=math.radians(float(params.ROOM_ARC_CAMERA_VERTICAL_FOV_DEG)),
            camera_max_range_m=float(params.ROOM_ARC_CAMERA_MAX_RANGE_M),
            replan_change_tolerance_m=float(params.ROOM_ARC_REPLAN_CHANGE_TOLERANCE_M),
            minimum_goal_spacing_m=float(params.ROOM_ARC_MINIMUM_GOAL_SPACING_M),
            approach_speed_mps=float(CinematicConstraints().DEFAULT_MAX_VELOCITY_MPS),
        )


@dataclasses.dataclass(frozen=True)
class CameraView:
    position: tuple
    forward: tuple


@dataclasses.dataclass(frozen=True)
class PlannedArc:
    """An arc the generator flies: points in flight order and the speed cap at each."""

    points: tuple
    speed_caps_mps: tuple
    profile: object


def planning_region_half_m(settings):
    """Half the side of the box around the subject that can affect the solve.

    Arc points lie within the radius cap; obstacles matter out to the wall band, and the
    flight-bound walls need one obstacle floor beyond that.
    """

    return settings.radius_cap_m + settings.wall_band_outer_m + settings.obstacle_floor_m


def point_cloud_xyz(message):
    """The x, y, z of every finite point in a sensor_msgs/PointCloud2, shape (N, 3).

    Reads the float32 fields at their declared offsets, so padding in `point_step` (pcl
    pads PointXYZ to 16 bytes) is skipped.
    """

    offsets = {field.name: int(field.offset) for field in message.fields}
    byte_order = '>' if message.is_bigendian else '<'
    record = numpy.dtype(
        {
            'names': ['x', 'y', 'z'],
            'formats': [byte_order + 'f4'] * 3,
            'offsets': [offsets['x'], offsets['y'], offsets['z']],
            'itemsize': int(message.point_step),
        },
    )
    count = int(message.width) * int(message.height)
    records = numpy.frombuffer(bytes(message.data), dtype=record, count=count)
    points = numpy.stack([records['x'], records['y'], records['z']], axis=-1).astype(float)

    return points[numpy.isfinite(points).all(axis=1)].reshape(-1, 3)


class OccupancyMemory:
    """Occupied voxels gathered from ego-planner's partial occupancy clouds.

    A cloud is authoritative over the box its points span: stored voxels inside that box
    are replaced by the cloud's. An empty cloud spans nothing and changes nothing.
    """

    def __init__(self, voxel_m=VOXEL_SIZE_M):
        self._voxel_m = float(voxel_m)
        self._keys = numpy.empty((0, 3), dtype=numpy.int64)
        self._points = numpy.empty((0, 3))

    def update(self, points):
        points = numpy.asarray(points, dtype=float).reshape(-1, 3)
        if len(points) == 0:
            return

        keys, first_index = numpy.unique(
            numpy.floor(points / self._voxel_m).astype(numpy.int64),
            axis=0,
            return_index=True,
        )
        inside = ((self._keys >= keys.min(axis=0)) & (self._keys <= keys.max(axis=0))).all(axis=1)
        self._keys = numpy.concatenate([self._keys[~inside], keys])
        self._points = numpy.concatenate([self._points[~inside], points[first_index]])

    def points(self):
        return self._points.copy()


def crop_to_region(points, subject_center, region_half_m):
    """The points inside the box of half-side `region_half_m` around the subject."""

    points = numpy.asarray(points, dtype=float).reshape(-1, 3)
    offsets = numpy.abs(points - numpy.asarray(subject_center, dtype=float))

    return points[(offsets <= region_half_m).all(axis=1)]


def flight_box_wall_points(low, high, subject_center, floor_m, region_half_m):
    """Obstacle points in layers outside each face of the flight box."""

    center = numpy.asarray(subject_center, dtype=float)
    region_low = center - region_half_m
    region_high = center + region_half_m
    layers = [numpy.empty((0, 3))]

    for axis in range(3):
        across = [other for other in range(3) if other != axis]

        for side, face in ((-1.0, float(low[axis])), (1.0, float(high[axis]))):
            if not math.isfinite(face):
                continue

            far_edge_m = (region_high[axis] - face) if side > 0 else (face - region_low[axis])
            layer_count = max(0, math.ceil(far_edge_m / floor_m) + 1)
            for layer_number in range(layer_count):
                level = face + side * floor_m * (layer_number + 1)
                if not region_low[axis] <= level <= region_high[axis]:
                    continue

                spacing_m = (
                    FIRST_WALL_LAYER_SPACING_M if layer_number == 0 else OUTER_WALL_LAYER_SPACING_M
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


class ViewHistory:
    """Drone poses kept at least `spacing_m` apart, as camera views facing the heading."""

    def __init__(self, spacing_m):
        self._spacing_m = float(spacing_m)
        self._views = collections.deque(maxlen=VIEW_HISTORY_LENGTH)

    def record(self, position, yaw_rad):
        position = tuple(float(coordinate) for coordinate in position)
        if self._views and math.dist(self._views[-1].position, position) < self._spacing_m:
            return

        forward = (math.cos(yaw_rad), math.sin(yaw_rad), 0.0)
        self._views.append(CameraView(position=position, forward=forward))

    def views_near(self, subject_center, reach_m, max_views):
        """The newest `max_views` views within `reach_m` of the subject, newest first."""

        nearby = [
            view
            for view in reversed(self._views)
            if math.dist(view.position, subject_center) <= reach_m
        ]

        return nearby[:max_views]


def build_planning_field(
    obstacle_points,
    subject_center,
    settings,
    inflation_m,
    views,
    ros_settings,
):
    """The solver's clearance field over the inflated cloud, with the given views added."""

    inflation_cells = math.ceil(inflation_m / VOXEL_SIZE_M - 1e-9)
    field = ClearanceField(
        obstacle_points,
        subject_center,
        settings.subject_radius_m,
        subject_margin_m=settings.subject_point_margin_m + inflation_cells * VOXEL_SIZE_M,
        subject_height_m=settings.subject_height_m,
    )

    for view in views:
        field.add_view(
            view.position,
            view.forward,
            ros_settings.horizontal_fov_rad,
            ros_settings.vertical_fov_rad,
            ros_settings.camera_max_range_m,
        )

    return field


def _segment_seconds(points, speed_caps, index):
    length_m = math.dist(points[index], points[index + 1])

    return length_m / max(min(speed_caps[index], speed_caps[index + 1]), 1e-6)


def _projection_onto_polyline(points, position):
    """(segment index, fraction along it) of the polyline point nearest `position`."""

    best = (math.inf, 0, 0.0)

    for index in range(len(points) - 1):
        start = numpy.asarray(points[index])
        segment = numpy.asarray(points[index + 1]) - start
        length_squared = float(segment @ segment)
        fraction = 0.0

        if length_squared > 0.0:
            along = float((numpy.asarray(position) - start) @ segment) / length_squared
            fraction = min(1.0, max(0.0, along))

        distance_m = float(numpy.linalg.norm(start + fraction * segment - numpy.asarray(position)))
        if distance_m < best[0]:
            best = (distance_m, index, fraction)

    return best[1], best[2]


def approach_lead_time_s(drone_position, arc_start, approach_speed_mps):
    """Seconds to fly straight to the arc's first point at the approach speed."""

    return math.dist(drone_position, arc_start) / max(approach_speed_mps, 1e-6)


def committed_index(arc, drone_position, horizon_s, on_arc, approach_speed_mps):
    """Index of the last arc point a re-plan must keep, or None when none is committed."""

    points = arc.points
    caps = arc.speed_caps_mps

    if on_arc:
        segment, fraction = _projection_onto_polyline(points, drone_position)
        elapsed_s = (1.0 - fraction) * _segment_seconds(points, caps, segment)
        index = segment + 1
    else:
        elapsed_s = approach_lead_time_s(drone_position, points[0], approach_speed_mps)
        if elapsed_s > horizon_s:
            return None

        index = 0

    while index + 1 < len(points):
        step_s = _segment_seconds(points, caps, index)
        if elapsed_s + step_s > horizon_s:
            break

        elapsed_s += step_s
        index += 1

    return index


def path_is_clear(field, points, obstacle_floor_m, step_m):
    """True when the straight segments through `points` keep the obstacle floor.

    Each segment is sampled no more than `step_m` apart, as the solver's dense check does.
    """

    points = numpy.asarray(points, dtype=float).reshape(-1, 3)
    samples = [points[-1:]]

    for start, end in zip(points[:-1], points[1:]):
        cuts = max(1, math.ceil(math.dist(start, end) / step_m))
        fractions = numpy.arange(cuts)[:, None] / cuts
        samples.append(start + fractions * (end - start))

    distances_m = field.distance_to_obstacle(numpy.concatenate(samples))

    return bool(numpy.all(distances_m >= obstacle_floor_m))


def _bearing(point, subject_center):
    return math.atan2(point[1] - subject_center[1], point[0] - subject_center[0])


def _as_tuples(points):
    return tuple(tuple(float(value) for value in point) for point in points)


def thin_to_goal_spacing(points, speed_caps_mps, minimum_spacing_m):
    """Points at least `minimum_spacing_m` apart along the arc, and the cap at each."""

    points = list(points)
    if len(points) <= 2:
        return _as_tuples(points), tuple(float(cap) for cap in speed_caps_mps)

    steps = numpy.diff(numpy.asarray(points, dtype=float), axis=0)
    segment_lengths_m = numpy.linalg.norm(steps, axis=1)
    along_m = numpy.concatenate([[0.0], numpy.cumsum(segment_lengths_m)])
    kept = [0]

    for index in range(1, len(points) - 1):
        if along_m[index] - along_m[kept[-1]] >= minimum_spacing_m - 1e-9:
            kept.append(index)

    last = len(points) - 1
    if len(kept) > 1 and along_m[last] - along_m[kept[-1]] < 0.5 * minimum_spacing_m:
        kept.pop()

    kept.append(last)

    caps = []

    for position, index in enumerate(kept):
        first_neighbour = kept[position - 1] + 1 if position > 0 else index
        last_neighbour = kept[position + 1] - 1 if position + 1 < len(kept) else index
        caps.append(float(min(speed_caps_mps[first_neighbour : last_neighbour + 1])))

    return _as_tuples([points[index] for index in kept]), tuple(caps)


def splice_arc(
    arc,
    commit_index,
    tail_profile,
    subject_center,
    angle_tolerance_rad,
    minimum_spacing_m,
):
    """The committed points followed by a re-solved tail, or None when they do not join."""

    anchor_bearing = _bearing(arc.points[commit_index], subject_center)
    if abs(math.remainder(tail_profile.entry_angle_rad - anchor_bearing, 2.0 * math.pi)) > (
        angle_tolerance_rad
    ):
        return None

    flown_turn = math.remainder(
        _bearing(arc.points[-1], subject_center) - _bearing(arc.points[0], subject_center),
        2.0 * math.pi,
    )
    direction = math.copysign(1.0, tail_profile.exit_angle_rad - tail_profile.entry_angle_rad)
    if flown_turn * direction <= 0.0:
        return None

    kept_points = []
    kept_caps = []

    for point, cap in zip(tail_profile.points[1:], tail_profile.speed_caps_mps[1:]):
        bearing_change = _bearing(point, subject_center) - anchor_bearing
        progress = direction * math.remainder(bearing_change, 2.0 * math.pi)
        if progress > 0.0:
            kept_points.append(point)
            kept_caps.append(float(cap))

    commit_point = arc.points[commit_index]
    thinned_points, thinned_caps = thin_to_goal_spacing(
        [commit_point] + kept_points,
        [arc.speed_caps_mps[commit_index]] + kept_caps,
        minimum_spacing_m,
    )

    return PlannedArc(
        points=arc.points[:commit_index] + (commit_point,) + thinned_points[1:],
        speed_caps_mps=arc.speed_caps_mps[:commit_index]
        + (min(arc.speed_caps_mps[commit_index], thinned_caps[0]),)
        + thinned_caps[1:],
        profile=tail_profile,
    )


def truncate_arc(arc, commit_index):
    """The arc ended early at its last committed point; None if that leaves one point."""

    if commit_index < 1:
        return None

    return PlannedArc(
        points=arc.points[: commit_index + 1],
        speed_caps_mps=arc.speed_caps_mps[: commit_index + 1],
        profile=arc.profile,
    )


def arcs_differ(points, other_points, tolerance_m):
    """True when the arcs have different lengths or any point moved past the tolerance."""

    if len(points) != len(other_points):
        return True

    return any(math.dist(point, other) > tolerance_m for point, other in zip(points, other_points))


def exit_at_elevation(exit_anchor, subject_center, reference_point):
    """The exit anchor raised or lowered to the reference point's elevation angle.

    The solver flies the mean of its anchors' elevation angles, so a tail solved from a
    point on the arc to this exit stays at the arc's height.
    """

    reference_horizontal_m = math.hypot(
        reference_point[0] - subject_center[0],
        reference_point[1] - subject_center[1],
    )
    slope = (reference_point[2] - subject_center[2]) / max(reference_horizontal_m, 1e-9)
    exit_horizontal_m = math.hypot(
        exit_anchor[0] - subject_center[0],
        exit_anchor[1] - subject_center[1],
    )

    return (
        float(exit_anchor[0]),
        float(exit_anchor[1]),
        float(subject_center[2] + slope * exit_horizontal_m),
    )


def planned_arc_from_profile(profile, minimum_spacing_m):
    points, speed_caps_mps = thin_to_goal_spacing(
        profile.points,
        profile.speed_caps_mps,
        minimum_spacing_m,
    )

    return PlannedArc(points=points, speed_caps_mps=speed_caps_mps, profile=profile)


def speed_cap_rows(arc):
    """The arc flattened as x, y, z, speed cap per point, for a Float32MultiArray."""

    rows = []

    for point, cap in zip(arc.points, arc.speed_caps_mps):
        rows.extend((float(point[0]), float(point[1]), float(point[2]), float(cap)))

    return rows
