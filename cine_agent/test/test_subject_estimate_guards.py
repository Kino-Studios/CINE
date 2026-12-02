"""Route goals keep out of the subject's clearance floor, and a jumping estimate is held back.

The pure-Python CI job has no ROS, so small fakes stand in for the ROS message modules only
while the mixins are imported, which leaves sys.modules as found. The mixins are the real code.
"""

import math
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy  # noqa: F401  patch.dict would drop a numpy first imported inside it, forcing a reload.
import pytest
from cine_config.constants import WaypointParams


class FakeMessage:
    def __init__(self):
        self.header = SimpleNamespace(stamp=None, frame_id='')
        self.point = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.pose = SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )
        self.poses = []
        self.data = None


def _fake_module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)

    return module


_FAKE_ROS_MODULES = {
    'rclpy': _fake_module('rclpy'),
    'cv2': _fake_module('cv2'),
    'geometry_msgs': _fake_module('geometry_msgs'),
    'geometry_msgs.msg': _fake_module(
        'geometry_msgs.msg',
        Point=FakeMessage,
        PointStamped=FakeMessage,
        PolygonStamped=FakeMessage,
        PoseStamped=FakeMessage,
        Vector3Stamped=FakeMessage,
    ),
    'nav_msgs': _fake_module('nav_msgs'),
    'nav_msgs.msg': _fake_module('nav_msgs.msg', Odometry=FakeMessage, Path=FakeMessage),
    'std_msgs': _fake_module('std_msgs'),
    'std_msgs.msg': _fake_module(
        'std_msgs.msg',
        Bool=FakeMessage,
        Float32=FakeMessage,
        Float32MultiArray=FakeMessage,
    ),
}
with patch.dict(sys.modules, _FAKE_ROS_MODULES):
    from cine_agent.waypoint_automation.anchors.anchor_mixin import AnchorMixin
    from cine_agent.waypoint_automation.detection.detection_mixin import (
        DetectionMixin,
        SubjectEstimateJumpFilter,
    )
    from cine_agent.waypoint_automation.pathing.path_builder import subject_body_clearance_m
    from cine_agent.waypoint_automation.pathing.room_arc_mixin import RoomArcMixin
    from cine_agent.waypoint_automation.sequencing.waypoint_sequencer import (
        WaypointSequencerMixin,
        push_goal_out_of_subject_floor,
    )
    from cine_agent.waypoint_automation.utils.geometry_mixin import GeometryMixin

SUBJECT = (2.0, 2.0, 0.5)
CLEARANCE_FLOOR_M = 0.9
GOAL_INSIDE_FLOOR = (2.3, 2.0, 1.5)
ROUTE_THROUGH_SUBJECT = [(-2.0, 2.0, 1.5), GOAL_INSIDE_FLOOR, (6.0, 2.0, 1.5)]
FALSE_OBJECT = (4.3, 3.2, 0.5)


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class SilentLogger:
    def info(self, message, **kwargs):
        pass

    def debug(self, message, **kwargs):
        pass

    def warn(self, message, **kwargs):
        pass


class RouteNode(
    DetectionMixin,
    AnchorMixin,
    RoomArcMixin,
    WaypointSequencerMixin,
    GeometryMixin,
):
    """The generator's sequencing and detection mixins with their state, but no rclpy node."""

    def __init__(self):
        self.frame_id = 'world'
        self.origin_offset = (0.0, 0.0, 0.0)
        self.world_bounds_min = (-20.0, -20.0, 0.0)
        self.world_bounds_max = (20.0, 20.0, 4.0)
        self.enable_z_clamp = False
        self.min_altitude_m = 0.0
        self.current_pos = ROUTE_THROUGH_SUBJECT[0]
        self.current_yaw = 0.0
        self.baseline_mode = False
        self.target_world = SUBJECT
        self.last_target_world = SUBJECT
        self.active_waypoints = list(ROUTE_THROUGH_SUBJECT)
        self.use_dynamic_waypoints = False
        self.dynamic_waypoints = None
        self.WAYPOINT_LOOKAHEAD = 2
        self.dynamic_waypoint_lookahead = 2
        self.current_target_index = 1
        self.last_published_index = 0
        self.route_goals_by_index = {}
        self.route_window_start = None
        self.framing_start_idx = None
        self.framing_end_idx = None
        self.light_avoidance_enabled = False
        self.sent_waypoints_history = []
        self.last_progress_time = None
        self.last_progress_dist = None
        self.stuck_attempts = 0
        self.route_pub = FakePublisher()
        self.waypoint_radius_m = 0.5
        self.min_goal_distance_m = 0.5
        self.arc_center_world = None
        self.framing_active = False
        self.baseline_framing_active = False
        self.anchor_start_idx = None
        self.anchor_end_idx = None
        self._last_published_target_stamp = None
        self.anchored_estimates = []

    def get_logger(self):
        return SilentLogger()

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 'stamp'))

    def _set_anchors(self, target_world=None, **kwargs):
        self.anchored_estimates.append(target_world)


def _sent_goals(node):
    return [
        (goal.pose.position.x, goal.pose.position.y, goal.pose.position.z)
        for goal in node.route_pub.messages[-1].poses
    ]


def _subject_estimate(position):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
        point=SimpleNamespace(x=position[0], y=position[1], z=position[2]),
    )


def _send_estimates(node, position, count):
    for _ in range(count):
        node.target_world_callback(_subject_estimate(position))


def test_route_goal_inside_the_subject_floor_is_sent_on_the_floor():
    node = RouteNode()

    node._reset_and_prefill_queue()

    inside_goal = _sent_goals(node)[0]
    assert subject_body_clearance_m(
        inside_goal,
        SUBJECT,
        *node._arc_subject_size(),
    ) == pytest.approx(CLEARANCE_FLOOR_M)


def test_route_goal_pushed_out_of_the_floor_keeps_its_height_and_bearing():
    node = RouteNode()

    node._reset_and_prefill_queue()

    inside_goal = _sent_goals(node)[0]
    bearing = math.atan2(inside_goal[1] - SUBJECT[1], inside_goal[0] - SUBJECT[0])
    assert (bearing, inside_goal[2]) == pytest.approx((0.0, GOAL_INSIDE_FLOOR[2]))


def test_route_goal_outside_the_subject_floor_is_sent_unchanged():
    node = RouteNode()

    node._reset_and_prefill_queue()

    assert _sent_goals(node)[1] == pytest.approx(ROUTE_THROUGH_SUBJECT[2])


def test_baseline_route_goal_inside_the_subject_floor_is_sent_as_written():
    node = RouteNode()
    node.baseline_mode = True

    node._reset_and_prefill_queue()

    assert _sent_goals(node)[0] == pytest.approx(GOAL_INSIDE_FLOOR)


class BaselineAnchorNode(RouteNode):
    """Anchors the first and last route waypoints, as the static pair does for this route."""

    def __init__(self):
        super().__init__()
        self.baseline_mode = True
        self.target_world = None
        self.last_target_world = None
        self.current_target_index = 0
        self.anchors_set = False
        self.anchor_start_world = None
        self.anchor_end_world = None

    def _set_anchors(self, target_world=None, **kwargs):
        self.anchored_estimates.append(target_world)
        self.anchor_start_world = ROUTE_THROUGH_SUBJECT[0]
        self.anchor_end_world = ROUTE_THROUGH_SUBJECT[2]
        self.anchor_start_idx = 0
        self.anchor_end_idx = 2
        self.anchors_set = True


def test_baseline_window_is_set_by_a_subject_estimate_that_arrives_after_the_route():
    node = BaselineAnchorNode()

    node.target_world_callback(_subject_estimate(SUBJECT))

    assert (node.framing_start_idx, node.framing_end_idx) == (0, 2)


def test_baseline_window_is_not_moved_while_the_baseline_films():
    node = BaselineAnchorNode()
    node.baseline_framing_active = True
    node.framing_start_idx = 1
    node.framing_end_idx = 2

    node.target_world_callback(_subject_estimate(SUBJECT))

    assert (node.framing_start_idx, node.framing_end_idx) == (1, 2)


def test_route_goal_is_sent_as_written_without_a_subject_estimate():
    node = RouteNode()
    node.target_world = None
    node.last_target_world = None

    node._reset_and_prefill_queue()

    assert _sent_goals(node)[0] == pytest.approx(GOAL_INSIDE_FLOOR)


def test_drone_at_the_pushed_out_goal_has_reached_that_waypoint():
    node = RouteNode()
    node._reset_and_prefill_queue()
    node.current_pos = _sent_goals(node)[0]

    assert node._current_target_reached()


def test_goal_straight_above_the_subject_estimate_is_pushed_out_to_the_floor():
    goal_above_subject = (SUBJECT[0], SUBJECT[1], 1.0)

    pushed = push_goal_out_of_subject_floor(goal_above_subject, SUBJECT, 0.28, 0.8, 0.9)

    assert subject_body_clearance_m(pushed, SUBJECT, 0.28, 0.8) == pytest.approx(0.9)


def test_goal_high_over_the_subject_head_is_left_where_it_is():
    goal_over_head = (SUBJECT[0] + 0.1, SUBJECT[1], 2.5)

    pushed = push_goal_out_of_subject_floor(goal_over_head, SUBJECT, 0.28, 0.8, 0.9)

    assert pushed == pytest.approx(goal_over_head)


def test_jump_filter_believes_a_jump_on_its_last_persisting_estimate():
    jump_filter = SubjectEstimateJumpFilter(jump_threshold_m=1.0, persistence_count=3)

    verdicts = [
        jump_filter.accepts(FALSE_OBJECT, SUBJECT),
        jump_filter.accepts(FALSE_OBJECT, SUBJECT),
        jump_filter.accepts(FALSE_OBJECT, SUBJECT),
    ]

    assert verdicts == [False, False, True]


def test_jump_filter_restarts_the_count_when_the_jumps_disagree():
    jump_filter = SubjectEstimateJumpFilter(jump_threshold_m=1.0, persistence_count=2)
    other_false_object = (-1.0, 5.0, 0.5)
    jump_filter.accepts(FALSE_OBJECT, SUBJECT)

    assert jump_filter.accepts(other_false_object, SUBJECT) is False


def test_first_subject_estimate_is_accepted_at_once():
    node = RouteNode()
    node.target_world = None
    node.last_target_world = None

    node.target_world_callback(_subject_estimate(FALSE_OBJECT))

    assert node.target_world == pytest.approx(FALSE_OBJECT)


def test_subject_estimate_moving_under_a_metre_is_accepted_at_once():
    node = RouteNode()
    nudged_subject = (2.6, 2.3, 0.5)

    node.target_world_callback(_subject_estimate(nudged_subject))

    assert node.target_world == pytest.approx(nudged_subject)


def test_subject_estimate_jumping_to_another_object_is_held_back_until_it_persists():
    node = RouteNode()

    _send_estimates(node, FALSE_OBJECT, WaypointParams.SUBJECT_ESTIMATE_JUMP_PERSISTENCE_COUNT - 1)

    assert (node.target_world, node.anchored_estimates) == (SUBJECT, [])


def test_subject_estimate_jump_that_persists_is_accepted():
    node = RouteNode()

    _send_estimates(node, FALSE_OBJECT, WaypointParams.SUBJECT_ESTIMATE_JUMP_PERSISTENCE_COUNT)

    assert node.target_world == pytest.approx(FALSE_OBJECT)


def test_subject_estimate_jump_interrupted_by_the_real_subject_starts_counting_again():
    node = RouteNode()
    _send_estimates(node, FALSE_OBJECT, WaypointParams.SUBJECT_ESTIMATE_JUMP_PERSISTENCE_COUNT - 1)
    node.target_world_callback(_subject_estimate(SUBJECT))

    _send_estimates(node, FALSE_OBJECT, WaypointParams.SUBJECT_ESTIMATE_JUMP_PERSISTENCE_COUNT - 1)

    assert node.target_world == SUBJECT


def test_object_beside_the_subject_never_replaces_it_while_the_arc_is_filmed():
    # Batch 316f: the detector's one box moved to a side table 1.2 m behind the subject for
    # 1.1 s of the shot; after five estimates it was believed, and the lens racked to the table.
    node = RouteNode()
    node.arc_center_world = SUBJECT
    node.framing_active = True
    side_table = (2.9, 2.8, 0.4)

    _send_estimates(node, side_table, 4 * WaypointParams.SUBJECT_ESTIMATE_JUMP_PERSISTENCE_COUNT)

    assert node.target_world == SUBJECT


def test_estimate_settling_near_the_arc_centre_is_still_followed_while_filming():
    node = RouteNode()
    node.arc_center_world = SUBJECT
    node.framing_active = True
    closer_reading = (2.3, 2.1, 0.5)

    node.target_world_callback(_subject_estimate(closer_reading))

    assert node.target_world == pytest.approx(closer_reading)
