"""The cinematic route is flown as one carrot goal moving along a smooth path through it.

Each waypoint is still counted reached within its own radius, which opens and closes the
filming window; the carrot only replaces the two-goal window the planner was sent. The
baseline keeps the two-goal window. The sequencing mixins run on the stand-in node of
test_arc_radius_choice.py, without rclpy.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from cine_agent.setpoint_adjustment.clearance_guard import OccupancyIndex
from cine_agent.waypoint_automation.pathing.smooth_reference import point_at_arc_length
from cine_config.constants import ClearanceGuardParams, WaypointParams
from test_arc_radius_choice import SUBJECT, RouteFlyingNode

LOOKAHEAD_M = float(WaypointParams.CARROT_LOOKAHEAD_M)
STEP_M = float(WaypointParams.CARROT_REPUBLISH_STEP_M)
PLANNER_LEAD_CAP_M = float(WaypointParams.CARROT_MAX_PLANNER_LEAD_M)
TICK_S = 0.05
MAX_SPEED_MPS = 0.83
# ego-planner's goal-switch radius (0.3 m once advanced_param.launch.py's 1.0 is clamped) plus
# its braking distance at 0.83 m/s and 4.1 m/s^2: closer than this, it is already stopping.
PLANNER_STOPPING_DISTANCE_M = 0.384
STRAIGHT_MISSION = [(0.0, 0.0, 1.0), (6.0, 0.0, 1.0)]
# How far the drone trailed ego-planner's commanded position at cruise in hall run 02c0-04.
DRONE_LAG_M = 0.7
# The clearance guard's threshold, plus the buffer the generator keeps above it.
GOAL_OBSTACLE_CLEARANCE_M = (
    float(ClearanceGuardParams.DRONE_RADIUS_M)
    + float(ClearanceGuardParams.CLEARANCE_MARGIN_M)
    + float(WaypointParams.GOAL_OBSTACLE_BUFFER_M)
)
DOUBLED_BACK_MISSION = [(0.0, 0.0, 1.0), (2.0, 0.0, 1.0), (2.0, 0.6, 1.0), (0.0, 0.6, 1.0)]


class FakeTime:
    def __init__(self, seconds):
        self.seconds = seconds

    def __sub__(self, other):
        return SimpleNamespace(nanoseconds=int(round((self.seconds - other.seconds) * 1e9)))

    def to_msg(self):
        return 'stamp'


class CarrotRouteNode(RouteFlyingNode):
    """The route-flying stand-in with a settable clock and the carrot route switched on."""

    def __init__(self):
        super().__init__()
        self.clock_seconds = 0.0
        self.PROGRESS_TIMEOUT_S = 4.0
        self.STALL_ROUTE_RESEND_ATTEMPTS = 1
        self._init_carrot_route_state(True)

    def get_clock(self):
        return SimpleNamespace(now=lambda: FakeTime(self.clock_seconds))


def _mission_node(mission, drone_position):
    node = CarrotRouteNode()
    node.static_waypoints = list(mission)
    node.start_pos = drone_position
    node.current_pos = drone_position
    node._initialize_waypoint_sequence()

    return node


def _arc_route_node():
    node = CarrotRouteNode()
    node.target_world = SUBJECT
    node.generate_cinematographic_waypoints()
    node._initialize_waypoint_sequence()

    return node


def _sent_goals(node):
    return [
        (goal.pose.position.x, goal.pose.position.y, goal.pose.position.z)
        for goal in node.route_pub.messages[-1].poses
    ]


def _move_drone(node, position):
    node.current_pos = position
    node.clock_seconds += TICK_S
    node._step_waypoint_sequence()


def _distances_to_the_old_goal_at_each_new_goal(node, end_x):
    """Flies the drone along +x at full speed; at each new carrot, how far the old one was."""

    distances = []

    while node.current_pos[0] < end_x:
        old_goal = _sent_goals(node)[0]
        routes_before = len(node.route_pub.messages)
        x_position, y_position, z_position = node.current_pos
        _move_drone(node, (x_position + MAX_SPEED_MPS * TICK_S, y_position, z_position))

        if len(node.route_pub.messages) > routes_before:
            distances.append(math.dist(node.current_pos, old_goal))

    return distances


def _planner_margins_to_the_carrot_with_a_lagging_drone(node, end_x):
    """Flies ego-planner's commanded position along +x at full speed, stopping at the carrot as
    the planner does, with the drone `DRONE_LAG_M` behind it; at each tick, how far the planner
    still was from its goal. A planner left stopped at its goal ends the flight early."""

    margins = []
    planner_x = node.current_pos[0]
    tick_limit = int(2 * end_x / (MAX_SPEED_MPS * TICK_S))
    while _sent_goals(node)[0][0] < end_x and len(margins) < tick_limit:
        carrot_x = _sent_goals(node)[0][0]
        planner_x = min(carrot_x, planner_x + MAX_SPEED_MPS * TICK_S)
        node.planner_reference_pos = (planner_x, 0.0, 1.0)
        _move_drone(node, (max(0.0, planner_x - DRONE_LAG_M), 0.0, 1.0))
        margins.append(carrot_x - planner_x)

    return margins


def _hold_drone_while_the_planner_flies_on(node, drone_position, planner_end_x):
    planner_x = drone_position[0]
    while planner_x < planner_end_x:
        planner_x += MAX_SPEED_MPS * TICK_S
        node.planner_reference_pos = (planner_x, 0.0, 1.0)
        _move_drone(node, drone_position)


def _arc_node_at_waypoint(index):
    node = _arc_route_node()
    node.current_target_index = index
    node.current_pos = node._waypoint_goal_world(index)
    node._reset_and_prefill_queue()
    node.framing_active_pub.messages.clear()

    return node


def test_carrot_route_sends_the_planner_a_single_goal():
    node = _mission_node(STRAIGHT_MISSION, (0.0, 0.0, 1.0))

    assert len(_sent_goals(node)) == 1


def test_first_carrot_lies_a_lookahead_along_the_path_from_the_drone():
    node = _mission_node(STRAIGHT_MISSION, (0.0, 0.0, 1.0))

    assert _sent_goals(node)[0] == pytest.approx((LOOKAHEAD_M, 0.0, 1.0))


def test_carrot_inside_the_guard_margin_is_sent_clear_of_the_obstacle():
    node = CarrotRouteNode()
    node.static_waypoints = list(STRAIGHT_MISSION)
    node.start_pos = node.current_pos = (0.0, 0.0, 1.0)
    # A voxel 0.3 m above where the first carrot would go.
    node.goal_occupancy = OccupancyIndex(
        np.array([[LOOKAHEAD_M, 0.0, 1.3]]),
        float(ClearanceGuardParams.VOXEL_SIZE_M),
    )
    node.goal_occupancy_received_at = node.get_clock().now()

    node._initialize_waypoint_sequence()

    carrot = np.array(_sent_goals(node)[0])
    assert node.goal_occupancy.clearance_at(carrot)[0] >= GOAL_OBSTACLE_CLEARANCE_M


def test_carrot_is_not_republished_before_the_drone_advances_a_step():
    node = _mission_node(STRAIGHT_MISSION, (0.0, 0.0, 1.0))
    routes_before = len(node.route_pub.messages)

    _move_drone(node, (STEP_M - 0.02, 0.0, 1.0))

    assert len(node.route_pub.messages) == routes_before


def test_carrot_moves_a_lookahead_ahead_once_the_drone_advances_a_step():
    node = _mission_node(STRAIGHT_MISSION, (0.0, 0.0, 1.0))

    _move_drone(node, (STEP_M, 0.0, 1.0))

    assert _sent_goals(node)[0] == pytest.approx((STEP_M + LOOKAHEAD_M, 0.0, 1.0))


def test_at_full_speed_each_new_carrot_arrives_before_the_planner_starts_stopping():
    node = _mission_node(STRAIGHT_MISSION, (0.0, 0.0, 1.0))

    distances = _distances_to_the_old_goal_at_each_new_goal(node, 5.9)

    assert min(distances) >= PLANNER_STOPPING_DISTANCE_M


def test_carrot_lies_a_lookahead_ahead_of_the_planners_commanded_position():
    node = _mission_node(STRAIGHT_MISSION, (0.0, 0.0, 1.0))
    node.planner_reference_pos = (STEP_M + 0.6, 0.0, 1.0)

    _move_drone(node, (STEP_M, 0.0, 1.0))

    assert _sent_goals(node)[0] == pytest.approx((STEP_M + 0.6 + LOOKAHEAD_M, 0.0, 1.0))


def test_carrot_leads_the_drone_by_no_more_than_the_planner_lead_cap():
    # The guard holding the drone while ego-planner's command flies on without it.
    node = _mission_node(STRAIGHT_MISSION, (0.0, 0.0, 1.0))

    _hold_drone_while_the_planner_flies_on(node, (STEP_M, 0.0, 1.0), 4.0)

    assert _sent_goals(node)[0][0] <= STEP_M + PLANNER_LEAD_CAP_M + LOOKAHEAD_M + 1e-9


def test_planner_never_comes_to_a_stop_short_of_the_route_end_when_the_drone_lags():
    node = _mission_node(STRAIGHT_MISSION, (0.0, 0.0, 1.0))

    margins = _planner_margins_to_the_carrot_with_a_lagging_drone(node, 6.0)

    assert min(margins) >= PLANNER_STOPPING_DISTANCE_M


def test_two_waypoint_mission_carrot_ends_on_the_last_waypoint():
    node = _mission_node([(0.0, 0.0, 1.0), (2.0, 0.0, 1.0)], (0.0, 0.0, 1.0))

    _distances_to_the_old_goal_at_each_new_goal(node, 1.9)

    assert _sent_goals(node)[0] == pytest.approx((2.0, 0.0, 1.0))


def test_reaching_the_last_waypoint_sends_the_carrot_to_the_path_end():
    node = _mission_node([(0.0, 0.0, 1.0), (2.0, 0.0, 1.0)], (0.0, 0.0, 1.0))
    # A carrot that crept to just short of the end, too short a move for a republish.
    node.carrot_progress_m = 1.45
    node.carrot_published_arc_length_m = 1.97

    _move_drone(node, (1.52, 0.0, 1.0))

    assert node.waypoints_sent
    assert _sent_goals(node)[0] == pytest.approx((2.0, 0.0, 1.0))


def test_carrot_waits_a_lookahead_past_a_waypoint_the_drone_passed_outside_its_radius():
    node = _mission_node(
        [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0), (3.0, 0.0, 1.0)],
        (0.0, 0.0, 1.0),
    )
    _move_drone(node, (1.3, 0.6, 1.0))

    _move_drone(node, (1.9, 0.6, 1.0))

    assert node.current_target_index == 1
    assert _sent_goals(node)[0][0] == pytest.approx(1.0 + LOOKAHEAD_M)


def test_drone_holding_at_the_carrot_on_the_path_counts_the_waypoint_it_passed_reached():
    # Living-room run 9b28-00 resumed a rebuilt arc at a waypoint the drone had already flown
    # past; it held at the carrot a lookahead beyond it, 0.77 m away, until each skip.
    node = _mission_node(
        [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0), (3.0, 0.0, 1.0)],
        (0.0, 0.0, 1.0),
    )
    node.current_pos = (1.0 + LOOKAHEAD_M, 0.0, 1.0)
    node.current_target_index = 1
    node._reset_and_prefill_queue()

    _move_drone(node, _sent_goals(node)[0])

    assert node.current_target_index == 2


def test_drone_at_a_waypoint_still_counts_it_reached():
    node = _mission_node(
        [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0), (3.0, 0.0, 1.0)],
        (0.0, 0.0, 1.0),
    )

    _move_drone(node, (1.0, 0.0, 1.0))

    assert node.current_target_index == 2


def test_carrot_runs_a_lookahead_past_the_arc_exit_waypoint():
    exit_index = _arc_route_node().framing_end_idx
    node = _arc_node_at_waypoint(exit_index)

    assert node.carrot_published_arc_length_m == pytest.approx(
        node.carrot_waypoint_arc_lengths_m[exit_index] + LOOKAHEAD_M,
    )


def test_framing_flag_turns_on_when_the_arc_entry_is_reached_under_the_carrot():
    entry_index = _arc_route_node().framing_start_idx
    node = _arc_node_at_waypoint(entry_index)

    node._step_waypoint_sequence()
    node._step_waypoint_sequence()

    assert node.framing_active


def test_drone_beside_the_carrot_path_past_the_arc_entry_counts_the_entry_reached():
    # Office run 6b34-00 flew the arc up to 0.69 m beside the rebuilt carrot path; the entry's
    # 0.3 m reach floor held the waypoint count behind until the drone had left the arc.
    entry_index = _arc_route_node().framing_start_idx
    node = _arc_node_at_waypoint(entry_index)
    along_m = node.carrot_waypoint_arc_lengths_m[entry_index] + 0.2
    ahead = np.array(point_at_arc_length(node.carrot_path, along_m))
    behind = np.array(point_at_arc_length(node.carrot_path, along_m - 0.05))
    tangent = (ahead - behind) / np.linalg.norm(ahead - behind)
    beside = np.array([-tangent[1], tangent[0], 0.0]) / math.hypot(tangent[0], tangent[1])

    _move_drone(node, tuple(ahead + 0.45 * beside))

    assert node.current_target_index == entry_index + 1


def test_framing_flag_turns_off_when_the_arc_exit_is_reached_under_the_carrot():
    exit_index = _arc_route_node().framing_end_idx
    node = _arc_node_at_waypoint(exit_index)
    node.framing_active = True

    node._step_waypoint_sequence()
    node._step_waypoint_sequence()

    assert not node.framing_active


def test_carrot_inside_the_arc_faces_the_subject():
    entry_index = _arc_route_node().framing_start_idx
    node = _arc_node_at_waypoint(entry_index + 1)
    goal = node.route_pub.messages[-1].poses[0].pose
    yaw = 2.0 * math.atan2(goal.orientation.z, goal.orientation.w)

    assert yaw == pytest.approx(
        math.atan2(SUBJECT[1] - goal.position.y, SUBJECT[0] - goal.position.x),
    )


def test_stalled_drone_is_sent_the_same_carrot_again():
    node = _mission_node(STRAIGHT_MISSION, (0.0, 0.0, 1.0))
    node.enable_progress_skip = True
    carrot = _sent_goals(node)
    routes_before = len(node.route_pub.messages)
    _move_drone(node, (0.0, 0.0, 1.0))
    node.clock_seconds += 4.5

    _move_drone(node, (0.0, 0.0, 1.0))

    assert len(node.route_pub.messages) == routes_before + 1
    assert _sent_goals(node) == pytest.approx(carrot)


def test_drone_flying_the_carrot_path_reaches_its_waypoint_after_the_map_changes():
    # Living-room run 8991-00 hovered 9.5 s at the arc exit: the path ran through the waypoint
    # pushed clear of the map at the rebuild, while the reach test pushed it again against each
    # newer map and counted the drone 0.82 m short.
    node = CarrotRouteNode()
    node.static_waypoints = [(0.0, 0.0, 1.0), (2.0, 0.0, 1.0), (4.0, 0.0, 1.0)]
    node.start_pos = node.current_pos = (0.0, 0.0, 1.0)
    voxel_size_m = float(ClearanceGuardParams.VOXEL_SIZE_M)
    node.goal_occupancy = OccupancyIndex(np.array([[2.0, 0.0, 1.3]]), voxel_size_m)
    node.goal_occupancy_received_at = node.get_clock().now()
    node._initialize_waypoint_sequence()
    path_waypoint = point_at_arc_length(node.carrot_path, node.carrot_waypoint_arc_lengths_m[1])
    node.goal_occupancy = OccupancyIndex(
        np.array([[2.0, 0.0, 1.3], [2.0, 0.0, 0.6]]),
        voxel_size_m,
    )
    node.goal_occupancy_received_at = node.get_clock().now()

    _move_drone(node, tuple(path_waypoint))

    assert node.current_target_index == 2


def test_rebuilt_route_resumes_the_carrot_on_the_drones_own_leg_of_a_doubled_back_route():
    node = _mission_node(DOUBLED_BACK_MISSION, (0.0, 0.0, 1.0))
    # Nearer the return leg (y = 0.6) than the outbound leg it is flying.
    node.current_pos = (1.0, 0.35, 1.0)
    node.current_target_index = 1

    node._reset_and_prefill_queue()

    assert _sent_goals(node)[0][1] < 0.2
    assert _sent_goals(node)[0][0] > 1.0


def test_baseline_still_sends_the_two_goal_window_of_mission_waypoints():
    node = CarrotRouteNode()
    node.baseline_mode = True
    node.static_waypoints = [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0), (3.0, 0.0, 1.0)]
    node.current_pos = (-1.0, 0.0, 1.0)

    node._initialize_waypoint_sequence()

    assert _sent_goals(node) == pytest.approx([(0.0, 0.0, 1.0), (1.0, 0.0, 1.0)])


def test_carrot_route_switched_off_sends_the_two_goal_window():
    node = CarrotRouteNode()
    node._init_carrot_route_state(False)
    node.static_waypoints = [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0), (3.0, 0.0, 1.0)]
    node.current_pos = (-1.0, 0.0, 1.0)

    node._initialize_waypoint_sequence()

    assert _sent_goals(node) == pytest.approx([(0.0, 0.0, 1.0), (1.0, 0.0, 1.0)])
