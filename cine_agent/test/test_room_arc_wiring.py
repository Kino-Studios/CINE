"""The waypoint generator flies the room-shaped arc when ego-planner's map allows it.

It solves the arc from the occupancy cloud before the entry anchor, falls back to today's
arc when the cloud is missing or stale or no angle is usable, keeps the arc inside the
flight bounds, publishes each arc point's speed cap, and re-plans while flying without
changing the points the drone reaches within the committed horizon.

The planning mixins run on the stand-in node of test_arc_radius_choice.py, without rclpy.
"""

import dataclasses
import math
from types import SimpleNamespace

import numpy
import pytest
from cine_agent.waypoint_automation.pathing.room_arc_planning import (
    PlannedArc,
    committed_index,
    speed_cap_rows,
    truncate_arc,
)
from test_arc_radius_choice import SUBJECT, ArcPlanningNode, FakePublisher, RouteFlyingNode

FLOAT32 = 7
FINE_WAYPOINT_SPACING_M = 0.25


def _cloud_message(rows):
    record = numpy.dtype(
        {'names': ['x', 'y', 'z'], 'formats': ['<f4'] * 3, 'offsets': [0, 4, 8], 'itemsize': 16},
    )
    packed = numpy.zeros(len(rows), dtype=record)

    for axis_name, column in zip('xyz', numpy.asarray(rows, dtype=float).reshape(-1, 3).T):
        packed[axis_name] = column

    return SimpleNamespace(
        fields=[
            SimpleNamespace(name=name, offset=offset, datatype=FLOAT32, count=1)
            for name, offset in (('x', 0), ('y', 4), ('z', 8))
        ],
        point_step=16,
        width=len(rows),
        height=1,
        is_bigendian=False,
        data=packed.tobytes(),
    )


def _pillar(x_position, y_position):
    return [(x_position, y_position, height) for height in numpy.arange(0.0, 3.01, 0.1)]


def _ring_around_subject(horizontal_m):
    return [
        (
            SUBJECT[0] + horizontal_m * math.cos(angle),
            SUBJECT[1] + horizontal_m * math.sin(angle),
            height,
        )
        for angle in numpy.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
        for height in numpy.arange(0.0, 3.01, 0.2)
    ]


def _room_arc_node(node_class=ArcPlanningNode, cloud=(), enabled=True):
    node = node_class()
    node._init_room_arc_state(enabled)
    node.arc_speed_caps_pub = FakePublisher()
    node.target_world = SUBJECT

    if cloud is not None:
        node._occupancy_callback(_cloud_message(list(cloud)))

    return node


def _flying_route_node(cloud=()):
    node = _room_arc_node(RouteFlyingNode, cloud)
    node.room_arc_settings = dataclasses.replace(
        node.room_arc_settings,
        waypoint_spacing_m=FINE_WAYPOINT_SPACING_M,
    )
    node.room_arc_ros_settings = dataclasses.replace(
        node.room_arc_ros_settings,
        minimum_goal_spacing_m=FINE_WAYPOINT_SPACING_M,
    )
    node.generate_cinematographic_waypoints()
    node._initialize_waypoint_sequence()

    return node


def _todays_arc():
    node = _room_arc_node(enabled=False)
    node.generate_cinematographic_waypoints()

    return node.last_cinematic_waypoints


def _min_distance(points, obstacles):
    return min(math.dist(point, obstacle) for point in points for obstacle in obstacles)


def test_feasible_room_arc_becomes_the_flown_arc():
    node = _room_arc_node()

    node.generate_cinematographic_waypoints()

    assert node.last_cinematic_waypoints == list(node.room_arc.points)


def test_room_arc_keeps_the_obstacle_floor_from_cloud_points():
    pillar = _pillar(SUBJECT[0] - 2.2, SUBJECT[1])
    node = _room_arc_node(cloud=pillar)

    node.generate_cinematographic_waypoints()

    assert _min_distance(node.last_cinematic_waypoints, pillar) >= 0.5 - 1e-9


def test_missing_occupancy_cloud_flies_todays_arc():
    node = _room_arc_node(cloud=None)

    node.generate_cinematographic_waypoints()

    assert node.last_cinematic_waypoints == _todays_arc()


def test_stale_occupancy_cloud_flies_todays_arc():
    node = _room_arc_node()
    node.occupancy_received_s -= 10.0

    node.generate_cinematographic_waypoints()

    assert node.last_cinematic_waypoints == _todays_arc()


def test_room_arc_with_no_usable_angle_flies_todays_arc():
    node = _room_arc_node(cloud=_ring_around_subject(1.75))

    node.generate_cinematographic_waypoints()

    assert node.last_cinematic_waypoints == _todays_arc()


def test_fallback_to_todays_arc_logs_the_solvers_reason():
    node = _room_arc_node(cloud=_ring_around_subject(1.75))

    node.generate_cinematographic_waypoints()

    assert any('no feasible angle' in message for message in node.logger.warning_messages)


def test_room_arc_stays_inside_the_flight_bounds():
    node = _room_arc_node()
    node.world_bounds_max = (-1.2, 30.0, 4.0)

    node.generate_cinematographic_waypoints()

    assert node.room_arc is not None
    assert max(point[0] for point in node.last_cinematic_waypoints) <= -1.2 + 1e-6


def test_arc_with_a_point_outside_the_flight_bounds_is_rejected():
    node = _room_arc_node()
    node.world_bounds_max = (-1.2, 30.0, 4.0)

    assert node._arc_leaves_flight_bounds([(-1.5, 10.0, 1.5), (-1.0, 10.0, 1.5)])


def test_room_arc_publishes_each_points_speed_cap():
    node = _room_arc_node()

    node.generate_cinematographic_waypoints()

    assert node.arc_speed_caps_pub.messages[-1].data == speed_cap_rows(node.room_arc)


def test_room_arc_publishes_its_median_standoff_not_its_farthest_point():
    standoffs_m = (1.75, 1.85, 1.9, 1.95, 2.0)
    bearings_rad = numpy.radians((200.0, 190.0, 180.0, 170.0, 160.0))
    points = tuple(
        (
            SUBJECT[0] + standoff * math.cos(bearing),
            SUBJECT[1] + standoff * math.sin(bearing),
            SUBJECT[2],
        )
        for standoff, bearing in zip(standoffs_m, bearings_rad)
    )
    varying_arc = PlannedArc(points=points, speed_caps_mps=(0.3,) * len(points), profile=None)
    node = _room_arc_node()

    node.generate_cinematographic_waypoints(planned_arc=varying_arc)

    assert node.anchor_distance_pub.messages[-1].data == pytest.approx(1.9)


def test_fallback_arc_clears_the_published_speed_caps():
    node = _room_arc_node(cloud=None)

    node.generate_cinematographic_waypoints()

    assert node.arc_speed_caps_pub.messages[-1].data == []


def test_replan_while_filming_keeps_the_committed_points():
    node = _flying_route_node()
    node.current_pos = node.room_arc.points[1]
    node.current_target_index = node.framing_start_idx + 1
    commit = committed_index(
        node.room_arc,
        node.current_pos,
        3.0,
        on_arc=True,
        approach_speed_mps=node.room_arc_ros_settings.approach_speed_mps,
    )
    committed_points = node.room_arc.points[: commit + 1]
    node._occupancy_callback(_cloud_message(_pillar(*node.room_arc.points[-1][:2])))

    node._replan_room_arc()

    assert node.room_arc.points[: commit + 1] == committed_points


def test_replan_while_filming_changes_the_arc_beyond_the_committed_points():
    node = _flying_route_node()
    node.current_pos = node.room_arc.points[1]
    node.current_target_index = node.framing_start_idx + 1
    planned_points = node.room_arc.points
    node._occupancy_callback(_cloud_message(_pillar(*node.room_arc.points[-1][:2])))

    node._replan_room_arc()

    assert node.room_arc.points != planned_points


def test_replan_before_entry_reshapes_the_whole_arc_around_a_new_obstacle():
    node = _flying_route_node()
    planned_points = node.room_arc.points
    pillar = _pillar(*node.room_arc.points[len(planned_points) // 2][:2])
    node._occupancy_callback(_cloud_message(pillar))

    node._replan_room_arc()

    assert _min_distance(node.room_arc.points, pillar) >= 0.5 - 1e-9


def test_replan_rebuilds_the_route_the_drone_flies():
    node = _flying_route_node()
    pillar = _pillar(*node.room_arc.points[len(node.room_arc.points) // 2][:2])
    node._occupancy_callback(_cloud_message(pillar))

    node._replan_room_arc()

    assert node.last_cinematic_waypoints == list(node.room_arc.points)


def test_replan_upgrades_todays_arc_once_the_cloud_arrives():
    node = _flying_route_node(cloud=None)
    node._occupancy_callback(_cloud_message([]))

    node._replan_room_arc()

    assert node.room_arc is not None


def test_upgrade_within_the_committed_horizon_of_todays_arc_leaves_the_route_alone():
    node = _flying_route_node(cloud=None)
    flown_route = list(node.last_cinematic_waypoints)
    node.current_target_index = node.framing_start_idx - 1
    node.current_pos = tuple(coordinate + 0.1 for coordinate in flown_route[0])
    node._occupancy_callback(_cloud_message([]))

    node._replan_room_arc()

    assert node.last_cinematic_waypoints == flown_route


def _subject_bearing_point(bearing_deg, horizontal_m, height_m):
    return (
        SUBJECT[0] + horizontal_m * math.cos(math.radians(bearing_deg)),
        SUBJECT[1] + horizontal_m * math.sin(math.radians(bearing_deg)),
        height_m,
    )


def _node_filming_a_long_arc():
    """A node flying a 120 degree arc of 2 m radius, longer than the committed horizon."""

    node = _room_arc_node(RouteFlyingNode)
    node.generate_cinematographic_waypoints()
    node._initialize_waypoint_sequence()
    entry = _subject_bearing_point(150.0, 2.0, 1.5)
    exit_anchor = _subject_bearing_point(30.0, 2.0, 1.5)
    node.room_arc_request = (entry, exit_anchor, SUBJECT)
    planned, _ = node._solve_arc_between(
        entry,
        exit_anchor,
        SUBJECT,
        numpy.empty((0, 3)),
        previous_profile=None,
    )
    node._rebuild_route_with_room_arc(planned)
    node.current_pos = planned.points[1]
    node.current_target_index = node.framing_start_idx + 1

    return node


def test_filming_replan_on_an_unchanged_map_leaves_the_route_alone():
    node = _node_filming_a_long_arc()
    planned = node.room_arc
    node._occupancy_callback(_cloud_message([]))

    node._replan_room_arc()

    assert node.room_arc is planned


def test_filming_replan_with_no_tail_that_fits_ends_the_arc_at_the_committed_point():
    node = _flying_route_node()
    node.room_arc_ros_settings = dataclasses.replace(
        node.room_arc_ros_settings,
        committed_horizon_s=0.5,
    )
    planned = node.room_arc
    node.current_pos = planned.points[1]
    node.current_target_index = node.framing_start_idx + 1
    commit = committed_index(
        planned,
        node.current_pos,
        0.5,
        on_arc=True,
        approach_speed_mps=node.room_arc_ros_settings.approach_speed_mps,
    )
    node._occupancy_callback(_cloud_message(_ring_around_subject(1.75)))

    node._replan_room_arc()

    assert node.room_arc.points == planned.points[: commit + 1]


def test_replan_before_entry_flies_todays_arc_when_the_grown_map_blocks_every_arc():
    node = _flying_route_node()
    node._occupancy_callback(_cloud_message(_ring_around_subject(1.75)))

    node._replan_room_arc()

    assert node.room_arc is None


def test_replan_before_entry_keeps_the_arc_when_no_new_arc_fits_but_the_old_one_is_clear():
    node = _flying_route_node()
    planned = node.room_arc
    node._occupancy_callback(_cloud_message([]))
    node._solve_arc_between = lambda *arguments, **keywords: (None, 'forced failure')

    node._replan_room_arc()

    assert node.room_arc is planned


def test_replan_with_a_stale_cloud_keeps_the_current_arc():
    node = _flying_route_node()
    planned = node.room_arc
    node._occupancy_callback(_cloud_message(_ring_around_subject(1.75)))
    node.occupancy_received_s -= 10.0

    node._replan_room_arc()

    assert node.room_arc is planned


def test_replan_after_filming_keeps_the_flown_arc():
    node = _flying_route_node()
    planned = node.room_arc
    node.current_target_index = node.framing_end_idx + 1
    node._occupancy_callback(_cloud_message(_pillar(*planned.points[len(planned.points) // 2][:2])))

    node._replan_room_arc()

    assert node.room_arc is planned


def test_dense_solver_points_reach_the_route_thinned_to_the_goal_spacing():
    node = _room_arc_node()
    node.room_arc_settings = dataclasses.replace(node.room_arc_settings, waypoint_spacing_m=0.1)

    node.generate_cinematographic_waypoints()

    assert len(node.last_cinematic_waypoints) < len(node.room_arc.profile.points)


def _route_for_three_point_room_arc():
    node = _room_arc_node(RouteFlyingNode)
    node.generate_cinematographic_waypoints()
    three_point_arc = truncate_arc(node.room_arc, 2)
    node.generate_cinematographic_waypoints(planned_arc=three_point_arc)
    node._initialize_waypoint_sequence()

    return node, three_point_arc


def _index_of(route, point):
    return min(range(len(route)), key=lambda index: math.dist(route[index], point))


def test_short_room_arc_keeps_all_its_points_in_the_route_in_order():
    node, arc = _route_for_three_point_room_arc()
    route = node.dynamic_waypoints
    origin = node.origin_offset if node.origin_offset is not None else (0.0, 0.0, 0.0)
    arc_indices = [
        _index_of(route, tuple(c - o for c, o in zip(point, origin))) for point in arc.points
    ]

    assert arc_indices == list(range(arc_indices[0], arc_indices[0] + 3))

    for index, point in zip(arc_indices, arc.points):
        assert math.dist(route[index], tuple(c - o for c, o in zip(point, origin))) < 1e-6


def test_short_room_arc_framing_window_spans_its_first_and_last_points():
    node, arc = _route_for_three_point_room_arc()
    route = node.active_waypoints
    origin = node.origin_offset if node.origin_offset is not None else (0.0, 0.0, 0.0)
    first = tuple(c - o for c, o in zip(arc.points[0], origin))
    last = tuple(c - o for c, o in zip(arc.points[-1], origin))

    assert math.dist(route[node.framing_start_idx], first) < 1e-6
    assert math.dist(route[node.framing_end_idx], last) < 1e-6
    assert node.framing_end_idx - node.framing_start_idx == 2


def test_todays_arc_route_still_drops_its_end_points():
    node = _room_arc_node(RouteFlyingNode, enabled=False)
    node.generate_cinematographic_waypoints()
    node._initialize_waypoint_sequence()
    arc = node.last_cinematic_waypoints
    for end_point in (arc[0], arc[-1]):
        assert min(math.dist(end_point, waypoint) for waypoint in node.active_waypoints) > 0.01
