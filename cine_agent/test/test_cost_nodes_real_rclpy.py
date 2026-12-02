"""The cost nodes start and compute against real rclpy, not a MagicMock.

Each check runs in a fresh interpreter because test_cost_calculator.py replaces rclpy in
sys.modules for the rest of the session. The package source goes first on PYTHONPATH so
the check sees this tree rather than the last colcon install.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    shutil.which('ros2') is None,
    reason='needs ROS 2; runs inside cine-gazebo-sim:dev',
)

PACKAGE_SOURCE = Path(__file__).resolve().parents[1]

CONSTRUCT_COST_FUNCTION_NODE = """
import rclpy
from cine_agent.cost_functions.cost_functions import CostFunctionCalculatorNode

rclpy.init()
CostFunctionCalculatorNode().destroy_node()
rclpy.shutdown()
"""

CALCULATE_COST_WITH_NODE_LOGGER = """
import numpy as np
import rclpy
from geometry_msgs.msg import Point32, PolygonStamped
from rclpy.node import Node
from cine_agent.cost_functions.cost_calculator import CostCalculator

rclpy.init()
node = Node('cost_calculator_check')
calculator = CostCalculator(node)
calculator.orientation = np.array([0.0, 0.0, 0.0, 1.0])
calculator.depth_image = np.zeros((10, 10))
calculator.center_depth = 5.0
center = PolygonStamped()
center.polygon.points = [Point32(x=320.0, y=240.0)]
calculator.center_point = center
assert calculator.calculate_cost() is not None
node.destroy_node()
rclpy.shutdown()
"""

TICK_FORGETS_STALE_SUBJECT = """
import rclpy
from geometry_msgs.msg import Point32, PolygonStamped
from rclpy.parameter import Parameter
from cine_agent.cost_functions.cost_functions import CostFunctionCalculatorNode

rclpy.init()
node = CostFunctionCalculatorNode()
node.set_parameters([Parameter('subject_detection_stale_s', Parameter.Type.DOUBLE, -1.0)])
center = PolygonStamped()
center.polygon.points = [Point32(x=320.0, y=240.0)]
node._center_cb(center)
node._tick()
assert node.cost_calculator.center_point is None
node.destroy_node()
rclpy.shutdown()
"""

NO_SUBJECT_ESTIMATE_FROM_A_NON_FINITE_POSE = """
import rclpy
from geometry_msgs.msg import Point32, PolygonStamped
from nav_msgs.msg import Odometry
from cine_agent.cost_functions.cost_functions import CostFunctionCalculatorNode

rclpy.init()
node = CostFunctionCalculatorNode()
odometry = Odometry()
odometry.pose.pose.position.x = float('nan')
odometry.pose.pose.orientation.w = 1.0
center = PolygonStamped()
center.polygon.points = [Point32(x=320.0, y=240.0)]
assert node._estimate_target_world_position(center, 5.0, odometry) is None
node.destroy_node()
rclpy.shutdown()
"""

SUBJECT_ESTIMATE_FROM_THE_CAMERA_MOUNT = """
import rclpy
from geometry_msgs.msg import Point32, PolygonStamped
from nav_msgs.msg import Odometry
from cine_agent.cost_functions.cost_functions import CostFunctionCalculatorNode

rclpy.init(args=['--ros-args', '-p', 'camera_mount_forward_m:=0.10'])
node = CostFunctionCalculatorNode()
odometry = Odometry()
odometry.pose.pose.orientation.w = 1.0
center = PolygonStamped()
center.polygon.points = [
    Point32(
        x=float(node.get_parameter('camera_cx').value),
        y=float(node.get_parameter('camera_cy').value),
    ),
]
estimate = node._estimate_target_world_position(center, 5.0, odometry)
assert abs(estimate[0] - 5.10) < 1e-6, estimate
node.destroy_node()
rclpy.shutdown()
"""


# The node publishes through a recorder so a check can count what reached the topic.
TIMED_FRAMES_PRELUDE = """
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge
from geometry_msgs.msg import Point32, PolygonStamped
from nav_msgs.msg import Odometry
from cine_agent.cost_functions.cost_functions import CostFunctionCalculatorNode


class RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def stamp(seconds):
    return Time(sec=int(seconds), nanosec=round((seconds - int(seconds)) * 1e9))


rclpy.init()
node = CostFunctionCalculatorNode()
published = RecordingPublisher()
node._target_world_pub = published
width = int(node.get_parameter('detection_image_width').value)
height = int(node.get_parameter('detection_image_height').value)


def send_depth(seconds):
    image = np.full((height, width), 5.0, dtype=np.float32)
    message = CvBridge().cv2_to_imgmsg(image, encoding='32FC1')
    message.header.stamp = stamp(seconds)
    node._depth_cb(message)


def send_odometry(seconds):
    odometry = Odometry()
    odometry.header.stamp = stamp(seconds)
    odometry.pose.pose.orientation.w = 1.0
    node._odom_cb(odometry)


def send_detection(seconds):
    center = PolygonStamped()
    center.header.stamp = stamp(seconds)
    center.polygon.points = [Point32(x=width / 2.0, y=height / 2.0)]
    node._center_cb(center)
"""

ESTIMATE_STAMPED_WITH_DETECTION_TIME = (
    TIMED_FRAMES_PRELUDE
    + """
send_depth(12.5)
send_odometry(12.5)
send_detection(12.5)
node._tick()
stamp_published = published.messages[0].header.stamp
assert (stamp_published.sec, stamp_published.nanosec) == (12, 500_000_000), stamp_published
node.destroy_node()
rclpy.shutdown()
"""
)

OLD_DETECTION_NOT_REPROJECTED = (
    TIMED_FRAMES_PRELUDE
    + """
send_depth(12.5)
send_odometry(12.5)
send_detection(12.5)
node._tick()
send_depth(12.6)
send_odometry(12.6)
node._tick()
assert len(published.messages) == 1, published.messages
node.destroy_node()
rclpy.shutdown()
"""
)

# Batch db38: waiting for the 10 Hz tick aged the estimate up to 0.217 s against a 0.200 s
# freshness limit.
ESTIMATE_PUBLISHED_WHEN_THE_PAIR_COMPLETES = (
    TIMED_FRAMES_PRELUDE
    + """
send_depth(12.5)
send_odometry(12.4)
send_detection(12.5)
assert published.messages == [], published.messages
send_odometry(12.55)
assert len(published.messages) == 1, published.messages
node.destroy_node()
rclpy.shutdown()
"""
)

NO_ESTIMATE_WHEN_DEPTH_FAR_FROM_DETECTION = (
    TIMED_FRAMES_PRELUDE
    + """
send_depth(12.0)
send_depth(13.0)
send_odometry(12.5)
send_detection(12.5)
node._tick()
assert published.messages == [], published.messages
node.destroy_node()
rclpy.shutdown()
"""
)


COLOUR_IMAGE_REACHES_THE_SATURATION_FACTOR = """
import rclpy
from sensor_msgs.msg import Image
from cine_agent.cost_functions.cost_functions import CostFunctionCalculatorNode

rclpy.init()
node = CostFunctionCalculatorNode()
image_subscription = next(
    subscription for subscription in node.subscriptions if subscription.topic_name == '/camera/image_raw'
)
red = Image(height=2, width=3, encoding='rgb8', step=9, data=bytes([255, 0, 0] * 6))
image_subscription.callback(red)
bgr = node.cost_calculator.bgr_image
assert bgr.shape == (2, 3, 3), bgr.shape
assert (int(bgr[0, 0, 2]), int(bgr[0, 0, 0])) == (255, 0), bgr[0, 0]
node.destroy_node()
rclpy.shutdown()
"""


def _run_against_package_source(script):
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(PACKAGE_SOURCE), os.environ.get('PYTHONPATH', '')]),
    )

    return subprocess.run(
        [sys.executable, '-c', script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_cost_function_node_starts_with_real_rclpy():
    result = _run_against_package_source(CONSTRUCT_COST_FUNCTION_NODE)

    assert result.returncode == 0, result.stderr


def test_calculate_cost_completes_with_real_rclpy_node_logger():
    result = _run_against_package_source(CALCULATE_COST_WITH_NODE_LOGGER)

    assert result.returncode == 0, result.stderr


def test_cost_node_tick_forgets_subject_once_detection_is_stale():
    result = _run_against_package_source(TICK_FORGETS_STALE_SUBJECT)

    assert result.returncode == 0, result.stderr


def test_cost_node_places_the_subject_from_the_camera_mount_it_is_given():
    result = _run_against_package_source(SUBJECT_ESTIMATE_FROM_THE_CAMERA_MOUNT)

    assert result.returncode == 0, result.stderr


def test_cost_node_never_estimates_a_subject_position_from_a_non_finite_pose():
    result = _run_against_package_source(NO_SUBJECT_ESTIMATE_FROM_A_NON_FINITE_POSE)

    assert result.returncode == 0, result.stderr


def test_cost_node_estimate_is_stamped_with_detection_time():
    result = _run_against_package_source(ESTIMATE_STAMPED_WITH_DETECTION_TIME)

    assert result.returncode == 0, result.stderr


def test_cost_node_does_not_reproject_an_old_detection_on_later_ticks():
    result = _run_against_package_source(OLD_DETECTION_NOT_REPROJECTED)

    assert result.returncode == 0, result.stderr


def test_cost_node_publishes_the_estimate_as_soon_as_its_depth_and_pose_arrive():
    result = _run_against_package_source(ESTIMATE_PUBLISHED_WHEN_THE_PAIR_COMPLETES)

    assert result.returncode == 0, result.stderr


def test_cost_node_publishes_no_estimate_when_depth_is_far_from_detection_time():
    result = _run_against_package_source(NO_ESTIMATE_WHEN_DEPTH_FAR_FROM_DETECTION)

    assert result.returncode == 0, result.stderr


def test_cost_node_hands_the_camera_colour_image_to_the_saturation_factor():
    result = _run_against_package_source(COLOUR_IMAGE_REACHES_THE_SATURATION_FACTOR)

    assert result.returncode == 0, result.stderr
