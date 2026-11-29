"""The drone flies a lead-in before filming, even when the arc enters at the first mission waypoint.

For the Gazebo mission the anchor selector picks the first mission waypoint as the arc's entry.
The route then began on the arc itself, so the filming cue came on at takeoff, 11 m from the
subject. These checks build the route the way the generator does, from the real mission file.

The node is the fake-ROS planning node from test_arc_radius_choice, which explains why a real
rclpy node is not available in the pure-Python suite.
"""

import math
from pathlib import Path

import yaml
from test_arc_radius_choice import RouteFlyingNode, _sharpest_turn_degrees

MISSION_FILE = (
    Path(__file__).resolve().parents[2] / 'cine_gazebo' / 'config' / 'mission_waypoints.yaml'
)
# The drone spawns at the world origin and the odometry origin is the takeoff point, so the
# generator's start position and origin offset are both the origin (gazebo_sim.launch.py).
TAKEOFF_POSITION = (0.0, 0.0, 0.0)
SUBJECT = (-0.25, 11.0, 1.0)


def _node_with_route_built_for_the_gazebo_mission():
    node = RouteFlyingNode()
    mission = yaml.safe_load(MISSION_FILE.read_text())
    node.static_waypoints = [tuple(waypoint) for waypoint in mission]
    node.origin_offset = TAKEOFF_POSITION
    node.start_pos = TAKEOFF_POSITION
    node.current_pos = TAKEOFF_POSITION
    node.target_world = SUBJECT
    node.generate_cinematographic_waypoints()
    node._initialize_waypoint_sequence()

    return node


def test_gazebo_mission_arc_enters_at_the_first_mission_waypoint():
    node = _node_with_route_built_for_the_gazebo_mission()

    assert node.anchor_start_idx == 0


def test_filming_range_starts_after_the_first_route_waypoint():
    node = _node_with_route_built_for_the_gazebo_mission()

    assert node.framing_start_idx > 0


def test_filming_cue_is_off_when_the_route_starts():
    node = _node_with_route_built_for_the_gazebo_mission()

    assert node.framing_active is False


def test_lead_in_flies_from_the_takeoff_position_toward_the_arc_entry():
    node = _node_with_route_built_for_the_gazebo_mission()
    arc_entry = node._rel_to_world(node.active_waypoints[node.framing_start_idx])
    lead_in = [
        node._rel_to_world(waypoint) for waypoint in node.active_waypoints[: node.framing_start_idx]
    ]
    distances_to_entry = [math.dist(TAKEOFF_POSITION, arc_entry)] + [
        math.dist(waypoint, arc_entry) for waypoint in lead_in
    ]

    assert lead_in
    assert distances_to_entry == sorted(distances_to_entry, reverse=True)
    assert math.dist(TAKEOFF_POSITION, lead_in[0]) < math.dist(TAKEOFF_POSITION, arc_entry)


def test_lead_in_never_flies_below_the_arc_entry_altitude():
    node = _node_with_route_built_for_the_gazebo_mission()
    arc_entry_altitude = node._rel_to_world(node.active_waypoints[node.framing_start_idx])[2]
    lead_in_altitudes = [
        node._rel_to_world(waypoint)[2]
        for waypoint in node.active_waypoints[: node.framing_start_idx]
    ]

    assert min(lead_in_altitudes) >= arc_entry_altitude


def test_lead_in_never_turns_back_on_its_way_into_the_arc():
    node = _node_with_route_built_for_the_gazebo_mission()
    route_into_the_arc = [TAKEOFF_POSITION] + [
        node._rel_to_world(waypoint)
        for waypoint in node.active_waypoints[: node.framing_start_idx + 2]
    ]

    assert _sharpest_turn_degrees(route_into_the_arc) < 90.0
