"""The cost model picks the arc radius, and a moving subject rebuilds the arc only before filming.

A rebuilt route resumes where the drone is, within the same part of the route (before,
during or after filming), instead of at the route's first waypoint. A detection is placed in
the world through the camera's depth axis, and the arc's anchors sit where the route comes
nearest the framing distance, not at the drone's current range from the subject.

The pure-Python CI job has no ROS, and test_cost_calculator replaces rclpy and the message
packages in sys.modules during collection, so a real node is not available here. Small fakes
stand in for the ROS modules only while the mixins are imported, which leaves sys.modules as
found. The mixins and the cost model under them are the real code.
"""

import math
import re
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy  # noqa: F401  patch.dict would drop a numpy first imported inside it, forcing a reload.
import pytest
from cine_config.constants import BsplineFilterParams, CinematographyParams, WaypointParams

SUBJECT = (0.0, 10.45, 1.0)
ANCHOR_START = (-5.1, 6.0, 3.0)
ANCHOR_END = (-5.1, 13.0, 3.0)
ROUTE = [
    (-5.1, 0.0, 3.0),
    ANCHOR_START,
    (-5.1, 10.0, 3.0),
    ANCHOR_END,
    (-5.1, 16.0, 3.0),
]
ARC_CHOICE_PATTERN = re.compile(
    r'Arc radius chosen: (?P<chosen>[\d.]+) m; candidates: (?P<rest>.*)',
)


class FakeMessage:
    SPHERE = 2
    LINE_STRIP = 4
    ADD = 0
    DELETE = 2

    def __init__(self):
        self.header = SimpleNamespace(stamp=None, frame_id='')
        self.point = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.pose = SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )
        self.scale = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.color = SimpleNamespace(r=0.0, g=0.0, b=0.0, a=0.0)
        self.markers = []
        self.points = []
        self.data = None


def _fake_module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)

    return module


_MESSAGE_NAMES = (
    'Point',
    'PointStamped',
    'PolygonStamped',
    'PoseStamped',
    'Vector3Stamped',
)
_FAKE_ROS_MODULES = {
    'rclpy': _fake_module('rclpy'),
    'cv2': _fake_module('cv2'),
    'geometry_msgs': _fake_module('geometry_msgs'),
    'geometry_msgs.msg': _fake_module(
        'geometry_msgs.msg',
        **{name: FakeMessage for name in _MESSAGE_NAMES},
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
    'visualization_msgs': _fake_module('visualization_msgs'),
    'visualization_msgs.msg': _fake_module(
        'visualization_msgs.msg',
        Marker=FakeMessage,
        MarkerArray=FakeMessage,
    ),
}
with patch.dict(sys.modules, _FAKE_ROS_MODULES):
    from cine_agent.cost_functions.cost_calculator import (
        CostCalculator,
        ParameterNotDeclaredException,
    )
    from cine_agent.waypoint_automation.anchors.anchor_mixin import AnchorMixin
    from cine_agent.waypoint_automation.detection.detection_mixin import DetectionMixin
    from cine_agent.waypoint_automation.pathing.path_builder import (
        PathBuilderMixin,
        subject_body_clearance_m,
    )
    from cine_agent.waypoint_automation.pathing.room_arc_mixin import RoomArcMixin
    from cine_agent.waypoint_automation.sequencing.waypoint_sequencer import (
        WaypointSequencerMixin,
    )
    from cine_agent.waypoint_automation.utils.geometry_mixin import GeometryMixin
    from cine_agent.waypoint_automation.viz.visualization_mixin import VisualizationMixin


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class RecordingLogger:
    def __init__(self):
        self.info_messages = []
        self.warning_messages = []

    def info(self, message, **kwargs):
        self.info_messages.append(message)

    def debug(self, message, **kwargs):
        pass

    def warn(self, message, **kwargs):
        self.warning_messages.append(message)

    def warning(self, message, **kwargs):
        self.warning_messages.append(message)


class ConstantCost:
    def __init__(self, cost):
        self.cost = cost

    def estimate_position_cost_at_position(self, *args, **kwargs):
        return self.cost


class ArcPlanningNode(
    DetectionMixin,
    AnchorMixin,
    RoomArcMixin,
    PathBuilderMixin,
    WaypointSequencerMixin,
    VisualizationMixin,
    GeometryMixin,
):
    """The generator's planning mixins with their state, but no rclpy node underneath."""

    def __init__(self, enable_cost_optimization=True):
        self.parameters = {}
        self.logger = RecordingLogger()
        self.frame_id = 'world'
        self.static_waypoints = list(ROUTE)
        self.waypoint_xy_scale = 1.0
        self.waypoint_y_extra_scale = 1.0
        self.waypoint_z_scale = 1.0
        self.origin_offset = (0.0, 0.0, 0.0)
        self.start_pos = ROUTE[0]
        self.current_pos = ROUTE[0]
        self.current_yaw = 0.0
        self.current_orientation_xyzw = (0.0, 0.0, 0.0, 1.0)
        self.world_bounds_min = (-20.0, -20.0, 0.0)
        self.world_bounds_max = (20.0, 30.0, 4.0)
        self.enable_z_clamp = False
        self.min_altitude_m = float(BsplineFilterParams.MIN_ALTITUDE_M)
        self.max_altitude_m = float(BsplineFilterParams.MAX_ALTITUDE_M)
        self.focus_altitude_m = float(BsplineFilterParams.FOCUS_ALTITUDE_M)
        self.min_orbit_radius_m = float(WaypointParams.MIN_ORBIT_RADIUS_M)
        self.min_focus_distance_m = float(CinematographyParams().MIN_FOCUS_DISTANCE_M)
        self.arc_waypoint_spacing_m = float(WaypointParams.ARC_WAYPOINT_SPACING_M)
        self.anchor_min_gap = int(WaypointParams.ANCHOR_MIN_GAP)
        self.bezier_blend_length_m = float(WaypointParams.BEZIER_BLEND_LENGTH_M)
        self.bezier_transition_points = int(WaypointParams.BEZIER_TRANSITION_POINTS)
        self.min_waypoint_separation_m = float(WaypointParams.MIN_WAYPOINT_SEPARATION_M)
        self.candidate_radius_samples = int(WaypointParams.CANDIDATE_RADIUS_SAMPLES)
        self.candidate_radius_scale_range = [
            float(value) for value in WaypointParams.CANDIDATE_RADIUS_RANGE_M
        ]
        self.enable_cost_optimization = enable_cost_optimization
        self.use_dynamic_waypoints_on_detection = True
        self.use_dynamic_waypoints = True
        self.pending_detection_merge = False
        self.baseline_mode = False
        self.simulate_object = False
        self.debug_arc = False
        self.fx = 500.0
        self.fy = 500.0
        self.cx = 320.0
        self.cy = 240.0
        self.camera_mount_forward_m = 0.05
        self.image_width = 640
        self.image_height = 480
        self.detected_object = None
        self.target_world = None
        self.last_target_world = None
        self.focus_depth_m = None
        self.anchor_start_idx = None
        self.anchor_end_idx = None
        self.anchor_start_world = None
        self.anchor_end_world = None
        self.anchor_focus_distance = None
        self.anchor_source = None
        self.anchors_set = False
        self.anchor_marker_scale_m = 0.28
        self.anchor_start_pub = FakePublisher()
        self.anchor_end_pub = FakePublisher()
        self.anchor_marker_pub = FakePublisher()
        self.anchor_distance_pub = FakePublisher()
        self._last_published_target_stamp = None
        self.viz_data = {}
        self.generated_arc_length = 0
        self.dynamic_waypoints = None
        self.last_cinematic_waypoints = None
        self.active_waypoints = None
        self.current_target_index = 0
        self.last_published_index = -1
        self.waypoints_sent = False
        self.framing_start_idx = None
        self.framing_end_idx = None
        self.framing_active = False
        self.sequence_initializations = 0
        self.cost_calculator = CostCalculator(self)

    def declare_parameter(self, name, default):
        self.parameters.setdefault(name, default)

        return SimpleNamespace(value=self.parameters[name])

    def get_parameter(self, name):
        if name not in self.parameters:
            raise ParameterNotDeclaredException(name)

        return SimpleNamespace(value=self.parameters[name])

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 'stamp'))

    def _initialize_waypoint_sequence(self, resume_phase=None):
        self.sequence_initializations += 1


class RouteFlyingNode(ArcPlanningNode):
    """The planning node with the real sequence initializer, so a rebuild publishes goals."""

    _initialize_waypoint_sequence = WaypointSequencerMixin._initialize_waypoint_sequence

    def __init__(self):
        super().__init__()
        self.max_waypoint_jump_m = float(WaypointParams.MAX_WAYPOINT_JUMP_M)
        self.focus_entry_decel_waypoints = 0
        self.waypoint_radius_m = float(WaypointParams.WAYPOINT_RADIUS_M)
        self.min_goal_distance_m = float(WaypointParams.MIN_GOAL_DISTANCE_M)
        self.min_first_waypoint_distance_m = float(WaypointParams.MIN_FIRST_WAYPOINT_DISTANCE_M)
        self.PROGRESS_EPS_M = 0.05
        self.WAYPOINT_LOOKAHEAD = int(WaypointParams.WAYPOINT_LOOKAHEAD)
        self.dynamic_waypoint_lookahead = int(WaypointParams.DYNAMIC_WAYPOINT_LOOKAHEAD)
        self.light_avoidance_enabled = False
        self.route_pub = FakePublisher()
        self.route_goals_by_index = {}
        self.route_window_start = None
        self.framing_active_pub = FakePublisher()
        self.baseline_framing_pub = FakePublisher()
        self.filming_entry_pub = FakePublisher()
        self.filming_entry_sent = None
        self.baseline_framing_active = False
        self.sent_waypoints_history = []
        self.last_progress_time = None
        self.last_progress_dist = None
        self.stuck_attempts = 0
        self.enable_progress_skip = False


def _node_flying_the_route(passed_waypoint):
    """A node that started the route and is halfway from `passed_waypoint` to the next one.

    The route runs along +y; its filming range is waypoints 7-12 of 0-18.
    """

    node = RouteFlyingNode()
    node.target_world = SUBJECT
    node.generate_cinematographic_waypoints()
    node._initialize_waypoint_sequence()
    passed = node.active_waypoints[passed_waypoint]
    upcoming = node.active_waypoints[passed_waypoint + 1]
    node.current_pos = tuple(
        (passed_coordinate + upcoming_coordinate) / 2.0
        for passed_coordinate, upcoming_coordinate in zip(passed, upcoming)
    )
    node.current_target_index = passed_waypoint + 1
    node.route_pub.messages.clear()

    return node


def _subject_estimate(position):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
        point=SimpleNamespace(x=position[0], y=position[1], z=position[2]),
    )


def _node_flying_towards_the_arc():
    node = ArcPlanningNode()
    node.target_world = SUBJECT
    node.generate_cinematographic_waypoints()
    node.active_waypoints = list(node.dynamic_waypoints)
    node.framing_start_idx = 3
    node.framing_end_idx = 7
    node.current_target_index = 1

    return node


def _sharpest_turn_degrees(route):
    turns = []

    for before, here, after in zip(route, route[1:], route[2:]):
        incoming = [here[axis] - before[axis] for axis in range(3)]
        outgoing = [after[axis] - here[axis] for axis in range(3)]
        lengths = math.hypot(*incoming) * math.hypot(*outgoing)
        if lengths > 1e-9:
            cosine = sum(incoming[axis] * outgoing[axis] for axis in range(3)) / lengths
            turns.append(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))

    return max(turns)


def _logged_arc_choice(node):
    for message in node.logger.info_messages:
        match = ARC_CHOICE_PATTERN.match(message)
        if match:
            return match

    return None


def _candidate_costs(arc_choice):
    pairs = (entry.split('=') for entry in arc_choice.group('rest').split(', '))

    return {float(radius): float(cost) for radius, cost in pairs}


def test_candidate_radii_span_the_band_from_the_focus_minimum():
    node = ArcPlanningNode()

    assert node._candidate_arc_radii() == pytest.approx([1.0, 1.25, 1.5, 1.75, 2.0])


@pytest.mark.parametrize('radius', [1.0, 1.25, 1.5, 1.75, 2.0])
def test_every_candidate_arc_point_lies_at_its_radius_from_the_subject(radius):
    node = ArcPlanningNode()

    arc = node._build_candidate_arc(ANCHOR_START, ANCHOR_END, SUBJECT, radius)

    assert arc

    for point in arc:
        assert math.dist(point, SUBJECT) == pytest.approx(radius, abs=1e-6)
        assert point[2] > SUBJECT[2]


@pytest.mark.parametrize('radius', [1.0, 1.5, 2.0])
def test_candidate_arc_height_stays_between_its_end_heights(radius):
    # A great circle between two points bulges upward mid-arc (living room, 1.30 m anchors
    # flew up to 1.84 m), and the planner turns each bulge into vertical jerk.
    node = ArcPlanningNode()

    arc = node._build_candidate_arc(ANCHOR_START, ANCHOR_END, SUBJECT, radius)

    assert len(arc) >= 3
    end_heights = (arc[0][2], arc[-1][2])
    assert max(point[2] for point in arc) <= max(end_heights) + 1e-6
    assert min(point[2] for point in arc) >= min(end_heights) - 1e-6


def test_cheapest_candidate_is_kept_and_logged():
    node = ArcPlanningNode()
    node.target_world = SUBJECT

    node.generate_cinematographic_waypoints()

    arc_choice = _logged_arc_choice(node)
    assert arc_choice is not None
    costs = _candidate_costs(arc_choice)
    assert float(arc_choice.group('chosen')) == min(costs, key=costs.get)
    assert node.anchor_focus_distance == pytest.approx(
        max(math.dist(point, SUBJECT) for point in node.last_cinematic_waypoints),
    )


def test_cost_optimization_off_keeps_the_anchor_distance_arc():
    node = ArcPlanningNode(enable_cost_optimization=False)
    node.target_world = SUBJECT

    node.generate_cinematographic_waypoints()

    assert _logged_arc_choice(node) is None
    assert node.anchor_focus_distance == pytest.approx(math.dist(ANCHOR_START, SUBJECT))


def test_arc_score_is_mean_per_point_cost():
    node = ArcPlanningNode()
    node.cost_calculator = ConstantCost(3.0)
    subject = (0.0, 0.0, 1.0)
    short_arc = [(1.5, 0.0, 1.0), (0.0, 1.5, 1.0), (-1.5, 0.0, 1.0)]
    long_arc = [
        (1.5, 0.0, 1.0),
        (0.0, 1.5, 1.0),
        (-1.5, 0.0, 1.0),
        (0.0, -1.5, 1.0),
        (1.5, 0.0, 1.0),
        (0.0, 1.5, 1.0),
        (-1.5, 0.0, 1.0),
    ]

    assert node._score_arc_points(short_arc, subject) == pytest.approx(3.0)
    assert node._score_arc_points(long_arc, subject) == pytest.approx(3.0)


def test_arc_with_a_point_beyond_the_band_top_scores_infinite():
    node = ArcPlanningNode()
    subject = (0.0, 0.0, 1.0)
    arc_leaving_the_band = [(1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (0.0, 2.5, 1.0)]

    assert node._score_arc_points(arc_leaving_the_band, subject) == math.inf


def test_estimate_moving_more_than_half_a_metre_before_entry_rebuilds_arc():
    node = _node_flying_towards_the_arc()
    moved_subject = (0.0, 11.05, 1.0)

    node.target_world_callback(_subject_estimate(moved_subject))

    assert node.sequence_initializations == 1
    assert node.arc_center_world == pytest.approx(moved_subject)


def test_rebuild_before_entry_publishes_only_the_rebuilt_arc_focus_distance():
    node = _node_flying_towards_the_arc()
    published_before = len(node.anchor_distance_pub.messages)

    node.target_world_callback(_subject_estimate((0.0, 11.05, 1.0)))

    published = [message.data for message in node.anchor_distance_pub.messages[published_before:]]
    assert published == [pytest.approx(node.anchor_focus_distance)]


def test_estimate_moving_during_filming_leaves_arc_frozen():
    node = _node_flying_towards_the_arc()
    node.current_target_index = 4
    node.framing_active = True
    waypoints_before = list(node.dynamic_waypoints)
    focus_distance_before = node.anchor_focus_distance
    published_before = len(node.anchor_distance_pub.messages)

    node.target_world_callback(_subject_estimate((0.0, 11.05, 1.0)))

    assert node.sequence_initializations == 0
    assert node.dynamic_waypoints == waypoints_before
    assert node.anchor_focus_distance == focus_distance_before
    assert len(node.anchor_distance_pub.messages) == published_before


def test_cost_chosen_arc_publishes_its_radius_as_the_focus_target():
    node = ArcPlanningNode()
    node.target_world = SUBJECT

    node.generate_cinematographic_waypoints()

    chosen_radius = float(_logged_arc_choice(node).group('chosen'))
    assert node.anchor_distance_pub.messages[-1].data == pytest.approx(chosen_radius)


def test_fallback_rebuild_during_filming_keeps_the_published_focus_target():
    node = _node_flying_towards_the_arc()
    target_before_filming = node.anchor_distance_pub.messages[-1].data
    node.current_target_index = 4
    node.framing_active = True
    node.enable_cost_optimization = False

    node.generate_cinematographic_waypoints()

    assert node.anchor_distance_pub.messages[-1].data == pytest.approx(target_before_filming)


def test_focus_target_while_filming_is_the_live_distance_to_the_subject_estimate():
    node = _node_flying_towards_the_arc()
    node.framing_active = True
    node.current_pos = (0.0, 8.0, 1.0)
    node.target_world = (0.0, 10.45, 1.0)

    node._publish_tracked_focus_distance()

    assert node.anchor_distance_pub.messages[-1].data == pytest.approx(2.45)


def test_focus_target_before_filming_is_not_the_live_distance():
    node = _node_flying_towards_the_arc()
    published_before = len(node.anchor_distance_pub.messages)
    node.current_pos = (0.0, 8.0, 1.0)

    node._publish_tracked_focus_distance()

    assert len(node.anchor_distance_pub.messages) == published_before


def test_baseline_publishes_no_live_focus_target_while_filming():
    node = _node_flying_towards_the_arc()
    node.framing_active = True
    node.baseline_mode = True
    published_before = len(node.anchor_distance_pub.messages)

    node._publish_tracked_focus_distance()

    assert len(node.anchor_distance_pub.messages) == published_before


def test_baseline_publishes_no_focus_target_on_a_subject_estimate():
    node = ArcPlanningNode()
    node.baseline_mode = True

    node.target_world_callback(_subject_estimate(SUBJECT))

    assert node.anchor_distance_pub.messages == []


def test_rebuild_before_entry_sends_the_drone_forward_not_back_to_the_route_start():
    node = _node_flying_the_route(passed_waypoint=4)
    drone_y = node.current_pos[1]

    node.target_world_callback(_subject_estimate((0.0, 11.05, 1.0)))

    assert node.route_pub.messages[-1].poses[0].pose.position.y > drone_y
    assert node.current_target_index <= node.framing_start_idx


def test_rebuild_sends_the_planner_only_the_rebuilt_route_goals():
    node = _node_flying_the_route(passed_waypoint=4)

    node.target_world_callback(_subject_estimate((0.0, 11.05, 1.0)))

    sent = [
        (goal.pose.position.x, goal.pose.position.y, goal.pose.position.z)
        for goal in node.route_pub.messages[-1].poses
    ]
    expected = [
        node._rel_to_world(node.active_waypoints[index])
        for index in range(node.current_target_index, node.last_published_index + 1)
    ]
    assert sent == pytest.approx(expected)


def test_reaching_a_waypoint_sends_a_route_that_starts_at_the_next_one():
    node = _node_flying_the_route(passed_waypoint=4)
    node._reset_and_prefill_queue()
    next_target = node._rel_to_world(node.active_waypoints[node.current_target_index + 1])
    node.current_pos = node._rel_to_world(node.active_waypoints[node.current_target_index])

    node._step_waypoint_sequence()

    first_goal = node.route_pub.messages[-1].poses[0].pose.position
    assert (first_goal.x, first_goal.y, first_goal.z) == pytest.approx(next_target)


def test_a_step_without_progress_sends_no_new_route():
    node = _node_flying_the_route(passed_waypoint=4)
    node._reset_and_prefill_queue()
    routes_before = len(node.route_pub.messages)

    node._step_waypoint_sequence()

    assert len(node.route_pub.messages) == routes_before


def test_rebuild_before_entry_never_skips_into_the_arc_the_drone_is_beside():
    node = _node_flying_the_route(passed_waypoint=11)
    node.current_target_index = 5

    node.target_world_callback(_subject_estimate((0.0, 11.05, 1.0)))

    assert node.current_target_index <= node.framing_start_idx


def test_rebuild_during_filming_resumes_inside_the_arc():
    node = _node_flying_the_route(passed_waypoint=9)

    node._rebuild_active_with_detection()

    assert node.framing_start_idx <= node.current_target_index <= node.framing_end_idx
    assert node.framing_active


def test_rebuild_after_filming_does_not_fly_the_arc_again():
    node = _node_flying_the_route(passed_waypoint=15)

    node._rebuild_active_with_detection()

    assert node.current_target_index > node.framing_end_idx


def test_detection_right_of_image_centre_lies_ahead_and_right_of_the_drone():
    node = ArcPlanningNode()
    node.current_pos = (1.0, 2.0, 3.0)
    node.current_yaw = math.pi / 2
    node.current_orientation_xyzw = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    detection = {
        'center_x': 420.0,
        'center_y': 240.0,
        'depth': 5.0,
        'norm_x': None,
        'norm_y': None,
    }

    subject_world, _ = node._compute_object_world(detection)

    assert subject_world == pytest.approx((2.0, 7.05, 3.0))


def test_detection_is_placed_from_the_camera_mount_not_the_drone_centre():
    node = ArcPlanningNode()
    node.camera_mount_forward_m = 0.10
    node.current_pos = (0.0, 0.0, 2.0)
    detection = {
        'center_x': 320.0,
        'center_y': 240.0,
        'depth': 5.0,
        'norm_x': None,
        'norm_y': None,
    }

    subject_world, _ = node._compute_object_world(detection)

    assert subject_world == pytest.approx((5.10, 0.0, 2.0))


def test_anchors_bracket_the_nearest_route_stretch_while_the_drone_is_far_away():
    node = ArcPlanningNode()
    node.focus_depth_m = 11.8

    node._set_anchors(target_world=SUBJECT)

    assert node.anchor_start_world == ANCHOR_START
    assert node.anchor_end_world == ANCHOR_END


def test_route_whose_last_waypoint_is_nearest_the_subject_still_ends_at_that_waypoint():
    # The Gazebo mission ends north of the subject's walking loop, closer to it than any other
    # waypoint. An arc ending there replaced the mission's end with a hover 1 m from the subject.
    node = ArcPlanningNode()
    mission_end = (0.0, 14.0, 3.0)
    node.static_waypoints = [(0.0, 3.0, 2.5), (-5.1, 6.0, 3.0), (-5.1, 13.0, 3.0), mission_end]
    node.start_pos = node.current_pos = node.static_waypoints[0]
    node.target_world = (0.0, 10.0, 1.0)

    node.generate_cinematographic_waypoints()

    assert node.dynamic_waypoints[-1] == pytest.approx(mission_end)


def test_anchor_distance_route_never_turns_back_at_the_arc_ends():
    node = ArcPlanningNode(enable_cost_optimization=False)
    node.target_world = SUBJECT

    node.generate_cinematographic_waypoints()

    assert _sharpest_turn_degrees(node.dynamic_waypoints) < 90.0


class FartherIsCheaperCost:
    def estimate_position_cost_at_position(self, x, y, z, target_x, target_y, target_z, **kwargs):
        return -math.dist((x, y, z), (target_x, target_y, target_z))


def test_fallback_orbit_never_leaves_the_radius_band_in_metres():
    node = ArcPlanningNode()
    node.cost_calculator = FartherIsCheaperCost()

    orbit = node._build_orbit_segment(SUBJECT, radius=1.5, z=SUBJECT[2])

    assert max(math.dist(point, SUBJECT) for point in orbit) == pytest.approx(
        max(WaypointParams.CANDIDATE_RADIUS_RANGE_M),
    )


def test_arc_passing_beside_the_subject_inside_the_clearance_floor_scores_infinite():
    # Body clearance hypot(1.0 - 0.28, 1.5 - 0.8) - 0.25 (airframe) = 0.75 m, under the
    # 0.9 m floor: 0.28 m and 0.8 m are the chair's radius and height.
    node = ArcPlanningNode()
    node.cost_calculator = ConstantCost(3.0)
    subject = (0.0, 0.0, 0.9)
    arc_beside_the_subject = [(1.0, 0.0, 1.5), (0.0, 1.0, 1.5), (-1.0, 0.0, 1.5)]

    assert node._score_arc_points(arc_beside_the_subject, subject) == math.inf


def test_arc_beside_a_wider_subject_is_scored_infinite_though_a_default_subject_allows_it():
    node = ArcPlanningNode()
    node.cost_calculator = ConstantCost(3.0)
    subject = (0.0, 0.0, 0.9)
    arc_at_1_3_m = [(1.3, 0.0, 1.5), (0.0, 1.3, 1.5), (-1.3, 0.0, 1.5)]
    default_score = node._score_arc_points(arc_at_1_3_m, subject)
    node.arc_subject_radius_m = 0.5
    node.arc_subject_height_m = 1.17

    assert (default_score < math.inf, node._score_arc_points(arc_at_1_3_m, subject)) == (
        True,
        math.inf,
    )


def test_room_arc_solver_settings_take_the_nodes_subject_size():
    node = ArcPlanningNode()
    node.arc_subject_radius_m = 0.5
    node.arc_subject_height_m = 1.17

    node._init_room_arc_state(True)

    assert (node.room_arc_settings.subject_radius_m, node.room_arc_settings.subject_height_m) == (
        0.5,
        1.17,
    )


def test_subject_size_defaults_to_the_configured_chair_when_no_scenario_sets_one():
    node = ArcPlanningNode()

    assert node._arc_subject_size() == (
        float(WaypointParams.ARC_SUBJECT_RADIUS_M),
        float(WaypointParams.ARC_SUBJECT_HEIGHT_M),
    )


def test_chosen_arc_keeps_the_drone_out_of_the_clearance_floor_around_the_subject_body():
    # The floor is 0.5 m (minimum clearance) + 0.4 m (estimate margin) from the airframe's
    # edge to the chair's body, a cylinder on the ground.
    node = ArcPlanningNode()
    node.target_world = SUBJECT

    node.generate_cinematographic_waypoints()

    assert (
        min(
            subject_body_clearance_m(point, SUBJECT, *node._arc_subject_size())
            for point in node.last_cinematic_waypoints
        )
        >= 0.9 - 1e-6
    )


def _node_at_waypoint_about_to_be_reached(target_index):
    node = _node_flying_the_route(passed_waypoint=target_index - 1)
    node._reset_and_prefill_queue()
    node.current_pos = node._rel_to_world(node.active_waypoints[target_index])
    node.framing_active_pub.messages.clear()

    return node


def _node_far_from_the_arc_entry():
    probe = _node_flying_the_route(passed_waypoint=4)
    node = _node_flying_the_route(passed_waypoint=probe.framing_start_idx - 1)
    node._reset_and_prefill_queue()
    entry = node._rel_to_world(node.active_waypoints[node.framing_start_idx])
    node.current_pos = (entry[0] + 3.0, entry[1], entry[2])

    return node


def _published_values(publisher):
    return [message.data for message in publisher.messages]


def test_framing_flag_stays_off_until_the_drone_reaches_the_arc_entry():
    node = _node_far_from_the_arc_entry()

    node._step_waypoint_sequence()

    assert node.current_target_index == node.framing_start_idx
    assert not node.framing_active


def test_framing_flag_turns_on_when_the_arc_entry_is_reached():
    entry_index = _node_flying_the_route(passed_waypoint=4).framing_start_idx
    node = _node_at_waypoint_about_to_be_reached(entry_index)

    node._step_waypoint_sequence()
    node._step_waypoint_sequence()

    assert node.framing_active


def test_framing_flag_turns_off_when_the_arc_exit_is_reached():
    exit_index = _node_flying_the_route(passed_waypoint=4).framing_end_idx
    node = _node_at_waypoint_about_to_be_reached(exit_index)
    node.framing_active = True

    node._step_waypoint_sequence()
    node._step_waypoint_sequence()

    assert not node.framing_active


def test_baseline_framing_flag_stays_off_until_the_arc_entry_is_reached():
    node = _node_far_from_the_arc_entry()
    node.baseline_mode = True

    node._step_waypoint_sequence()

    assert not node.baseline_framing_active


def test_arc_waypoints_are_reached_within_nine_tenths_of_their_real_spacing():
    node = RouteFlyingNode()
    node.active_waypoints = [(0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 5.8, 0.0), (0.0, 6.6, 0.0)]
    node.framing_start_idx = 1
    node.framing_end_idx = 3
    node.current_target_index = 2

    assert node._current_distance_threshold() == pytest.approx(0.72)


def test_arc_reach_radius_never_exceeds_nine_tenths_of_the_configured_spacing():
    node = RouteFlyingNode()
    node.active_waypoints = [(0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 9.0, 0.0), (0.0, 9.8, 0.0)]
    node.framing_start_idx = 1
    node.framing_end_idx = 3
    node.current_target_index = 2

    assert node._current_distance_threshold() == pytest.approx(0.9)


def test_reaching_the_final_waypoint_publishes_framing_off_on_every_topic():
    final_index = len(_node_flying_the_route(passed_waypoint=4).active_waypoints) - 1
    node = _node_at_waypoint_about_to_be_reached(final_index)
    node.framing_start_idx = final_index - 1
    node.framing_end_idx = final_index

    node._step_waypoint_sequence()

    assert node.waypoints_sent
    assert not node.framing_active
    assert not node.baseline_framing_active


def _threshold_for_arc_point_spaced(spacing_m):
    node = RouteFlyingNode()
    node.active_waypoints = [
        (0.0, 0.0, 0.0),
        (0.0, 5.0, 0.0),
        (0.0, 5.0 + spacing_m, 0.0),
        (0.0, 5.0 + 2.0 * spacing_m, 0.0),
    ]
    node.framing_start_idx = 1
    node.framing_end_idx = 3
    node.current_target_index = 2

    return node._current_distance_threshold()


def test_closely_spaced_arc_point_is_reached_within_the_planner_goal_radius():
    assert _threshold_for_arc_point_spaced(0.2) == pytest.approx(0.3)


def test_widely_spaced_arc_point_is_reached_within_nine_tenths_of_its_spacing():
    assert _threshold_for_arc_point_spaced(0.5) == pytest.approx(0.45)


def test_arc_exit_is_reached_within_the_planner_goal_radius_whatever_the_spacing():
    node = RouteFlyingNode()
    node.active_waypoints = [(0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 6.0, 0.0)]
    node.framing_start_idx = 1
    node.framing_end_idx = 2
    node.current_target_index = 2

    assert node._current_distance_threshold() == pytest.approx(0.3)


def test_arc_entry_is_reached_within_the_planner_goal_radius_whatever_the_spacing():
    # Batch db38 office: reaching the entry from 0.9 of the spacing cued filming with the drone
    # 0.48 m off the focus radius.
    node = RouteFlyingNode()
    node.active_waypoints = [(0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 6.0, 0.0), (0.0, 7.0, 0.0)]
    node.framing_start_idx = 1
    node.framing_end_idx = 3
    node.current_target_index = 1

    assert node._current_distance_threshold() == pytest.approx(0.3)


def test_middle_arc_point_of_a_one_metre_spaced_arc_keeps_nine_tenths_of_the_spacing():
    node = RouteFlyingNode()
    node.active_waypoints = [(0.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 6.0, 0.0), (0.0, 7.0, 0.0)]
    node.framing_start_idx = 1
    node.framing_end_idx = 3
    node.current_target_index = 2

    assert node._current_distance_threshold() == pytest.approx(0.9)
