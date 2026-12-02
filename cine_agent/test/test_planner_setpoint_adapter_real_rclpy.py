"""The setpoint adapter slows filming commands to the room-shaped arc's speed caps.

The check runs in a fresh interpreter against real rclpy, because test_cost_calculator.py
replaces rclpy in sys.modules for the rest of the session. The package source goes first on
PYTHONPATH so the check sees this tree rather than the last colcon install.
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

FILMING_STEP_KEEPS_THE_LATCHED_ARC_SPEED_CAP = """
import math
import time

import rclpy
from cine_config.constants import WaypointParams
from quadrotor_msgs.msg import PositionCommand
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import Float32MultiArray

from cine_agent.setpoint_sender.planner_setpoint_adapter import PlannerSetpointAdapter

ARC_SPEED_CAP_MPS = 0.1
STEP_S = 0.05

rclpy.init()
sender = rclpy.create_node('arc_speed_cap_sender')
latched = QoSProfile(
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)
caps_publisher = sender.create_publisher(
    Float32MultiArray,
    WaypointParams.ROOM_ARC_SPEED_CAPS_TOPIC,
    latched,
)
caps = Float32MultiArray()
caps.data = [0.0, 0.0, 1.0, ARC_SPEED_CAP_MPS, 5.0, 0.0, 1.0, ARC_SPEED_CAP_MPS]
caps_publisher.publish(caps)

adapter = PlannerSetpointAdapter()
deadline_s = time.monotonic() + 10.0
while adapter._arc_speed_caps is None and time.monotonic() < deadline_s:
    rclpy.spin_once(adapter, timeout_sec=0.1)

published = []
adapter._publisher.publish = published.append
adapter._filming = True
for step, x_position in enumerate((0.0, 5.0)):
    command = PositionCommand()
    command.header.stamp.sec = 10
    command.header.stamp.nanosec = int(step * STEP_S * 1e9)
    command.position.x = x_position
    command.position.z = 1.0
    adapter._on_position_command(command)

first, second = (message.pose.position for message in published)
step_length_m = math.dist((first.x, first.y, first.z), (second.x, second.y, second.z))
assert step_length_m <= ARC_SPEED_CAP_MPS * STEP_S + 1e-9, step_length_m
adapter.destroy_node()
sender.destroy_node()
rclpy.shutdown()
"""


BASELINE_CUE_CAPS_STEPS_AT_THE_FOCUS_SPEED = """
import math

import rclpy
from cine_config.constants import CinematicConstraints
from quadrotor_msgs.msg import PositionCommand
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import Bool

from cine_agent.setpoint_sender.planner_setpoint_adapter import PlannerSetpointAdapter

STEP_S = 0.05

rclpy.init()
sender = rclpy.create_node('baseline_cue_sender')
latched = QoSProfile(
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)
framing_publisher = sender.create_publisher(Bool, '/cinematography/framing_active', latched)
baseline_publisher = sender.create_publisher(
    Bool,
    '/cinematography/baseline_framing_active',
    latched,
)
framing_publisher.publish(Bool(data=False))
baseline_publisher.publish(Bool(data=True))

adapter = PlannerSetpointAdapter()
for _ in range(20):
    rclpy.spin_once(adapter, timeout_sec=0.1)

published = []
adapter._publisher.publish = published.append
for step, x_position in enumerate((0.0, 5.0)):
    command = PositionCommand()
    command.header.stamp.sec = 10
    command.header.stamp.nanosec = int(step * STEP_S * 1e9)
    command.position.x = x_position
    command.position.z = 1.0
    adapter._on_position_command(command)

first, second = (message.pose.position for message in published)
step_length_m = math.dist((first.x, first.y, first.z), (second.x, second.y, second.z))
focus_speed_mps = CinematicConstraints().FOCUS_MAX_VELOCITY_MPS
assert step_length_m <= focus_speed_mps * STEP_S + 1e-9, step_length_m
adapter.destroy_node()
sender.destroy_node()
rclpy.shutdown()
"""


APPROACH_CAP_SLOWS_STEPS_BEFORE_THE_CUE = """
import math

import rclpy
from cine_config.constants import CinematicConstraints, config
from geometry_msgs.msg import PointStamped
from quadrotor_msgs.msg import PositionCommand
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

from cine_agent.setpoint_sender.filming_speed_limit import approach_speed_cap
from cine_agent.setpoint_sender.planner_setpoint_adapter import PlannerSetpointAdapter

STEP_S = 0.05
ENTRY_DISTANCE_M = 1.0

rclpy.init()
sender = rclpy.create_node('filming_entry_sender')
latched = QoSProfile(
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)
entry_publisher = sender.create_publisher(
    PointStamped,
    config.get('focus', 'filming_approach', 'entry_topic'),
    latched,
)
entry = PointStamped()
entry.point.x = ENTRY_DISTANCE_M
entry.point.z = 1.0
entry_publisher.publish(entry)

adapter = PlannerSetpointAdapter()
for _ in range(20):
    rclpy.spin_once(adapter, timeout_sec=0.1)

published = []
adapter._publisher.publish = published.append
for step, x_position in enumerate((0.0, 5.0)):
    command = PositionCommand()
    command.header.stamp.sec = 10
    command.header.stamp.nanosec = int(step * STEP_S * 1e9)
    command.position.x = x_position
    command.position.z = 1.0
    adapter._on_position_command(command)

first, second = (message.pose.position for message in published)
step_length_m = math.dist((first.x, first.y, first.z), (second.x, second.y, second.z))
cap_mps = approach_speed_cap(
    ENTRY_DISTANCE_M,
    CinematicConstraints().FOCUS_MAX_VELOCITY_MPS,
    config.get('focus', 'filming_approach', 'braking_decel_mps2'),
    config.get('focus', 'filming_approach', 'response_lag_s'),
)
assert step_length_m <= cap_mps * STEP_S + 1e-9, (step_length_m, cap_mps)
adapter.destroy_node()
sender.destroy_node()
rclpy.shutdown()
"""


APPROACH_HOLDS_FILMING_SPEED_WHILE_THE_DRONE_IS_IN_THE_SLOW_IN_ZONE = """
import math

import rclpy
from cine_config.constants import CinematicConstraints, config
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand

from cine_agent.setpoint_sender.planner_setpoint_adapter import PlannerSetpointAdapter

STEP_S = 0.05
ENTRY_X_M = 10.0

rclpy.init()
adapter = PlannerSetpointAdapter()
entry = PointStamped()
entry.point.x = ENTRY_X_M
entry.point.z = 1.0
adapter._on_filming_entry(entry)
drone = Odometry()
drone.pose.pose.position.x = (
    ENTRY_X_M - 0.5 * config.get('focus', 'filming_approach', 'slow_in_distance_m')
)
drone.pose.pose.position.z = 1.0
adapter._on_odometry(drone)

published = []
adapter._publisher.publish = published.append
for step in range(40):
    command = PositionCommand()
    command.header.stamp.sec = 10
    command.header.stamp.nanosec = int(step * STEP_S * 1e9)
    command.position.x = 0.0 if step == 0 else 5.0
    command.position.z = 1.0
    adapter._on_position_command(command)

positions = [(message.pose.position.x, message.pose.position.z) for message in published]
fastest_mps = max(math.dist(a, b) / STEP_S for a, b in zip(positions, positions[1:]))
assert fastest_mps <= CinematicConstraints().FOCUS_MAX_VELOCITY_MPS + 1e-9, fastest_mps
adapter.destroy_node()
rclpy.shutdown()
"""


APPROACH_HOLDS_FILMING_SPEED_AFTER_THE_DRONE_PASSES_THE_ENTRY = """
import math

import rclpy
from cine_config.constants import CinematicConstraints
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand

from cine_agent.setpoint_sender.planner_setpoint_adapter import PlannerSetpointAdapter

STEP_S = 0.05


def drone_at(x_m):
    message = Odometry()
    message.pose.pose.position.x = x_m
    message.pose.pose.position.z = 1.0

    return message


rclpy.init()
adapter = PlannerSetpointAdapter()
entry = PointStamped()
entry.point.x = 0.5
entry.point.z = 1.0
adapter._on_filming_entry(entry)

published = []
adapter._publisher.publish = published.append
for step in range(40):
    # On the entry for the first step, then well past it with the cue still off.
    adapter._on_odometry(drone_at(0.5 if step == 0 else 6.0))
    command = PositionCommand()
    command.header.stamp.sec = 10
    command.header.stamp.nanosec = int(step * STEP_S * 1e9)
    command.position.x = 0.0 if step == 0 else 20.0
    command.position.z = 1.0
    adapter._on_position_command(command)

positions = [(message.pose.position.x, message.pose.position.z) for message in published]
fastest_mps = max(math.dist(a, b) / STEP_S for a, b in zip(positions, positions[1:]))
assert fastest_mps <= CinematicConstraints().FOCUS_MAX_VELOCITY_MPS + 1e-9, fastest_mps
adapter.destroy_node()
rclpy.shutdown()
"""


SENT_ORIENTATION_TURNS_WITHIN_THE_YAW_ACCELERATION_LIMIT = """
import math

import rclpy
from cine_config.constants import CameraYawParams
from quadrotor_msgs.msg import PositionCommand

from cine_agent.setpoint_sender.planner_setpoint_adapter import PlannerSetpointAdapter

STEP_S = 0.01

rclpy.init()
adapter = PlannerSetpointAdapter()
published = []
adapter._publisher.publish = published.append
for step in range(200):
    command = PositionCommand()
    command.header.stamp.sec = 10 + step // 100
    command.header.stamp.nanosec = (step % 100) * 10_000_000
    command.position.z = 1.0
    command.yaw = 0.0 if step == 0 else math.pi / 2
    adapter._on_position_command(command)

yaws = [2.0 * math.atan2(message.pose.orientation.z, message.pose.orientation.w) for message in published]
rates = [0.0] + [math.remainder(after - before, math.tau) / STEP_S for before, after in zip(yaws, yaws[1:])]
peak_acceleration = max(abs(after - before) / STEP_S for before, after in zip(rates, rates[1:]))
assert peak_acceleration <= math.radians(CameraYawParams.MAX_ACCEL_DEG_S2) + 1e-3, peak_acceleration
assert yaws[-1] > 0.0, yaws[-1]
adapter.destroy_node()
rclpy.shutdown()
"""


SENT_ORIENTATION_TURNS_BACK_TO_THE_PLANNER_HEADING_AFTER_FILMING = """
import math

import rclpy
from geometry_msgs.msg import PointStamped
from quadrotor_msgs.msg import PositionCommand
from std_msgs.msg import Bool

from cine_agent.setpoint_sender.planner_setpoint_adapter import PlannerSetpointAdapter

SUBJECT = (-2.0, 0.0, 1.0)


def send_command(step):
    command = PositionCommand()
    command.header.stamp.sec = 10 + step // 100
    command.header.stamp.nanosec = (step % 100) * 10_000_000
    command.position.z = 1.0
    command.yaw = 0.0
    adapter._on_position_command(command)


def sent_yaw_deg():
    orientation = published[-1].pose.orientation

    return math.degrees(2.0 * math.atan2(orientation.z, orientation.w))


rclpy.init()
adapter = PlannerSetpointAdapter()
published = []
adapter._publisher.publish = published.append
estimate = PointStamped()
estimate.header.stamp.sec = 10
estimate.point.x, estimate.point.y, estimate.point.z = SUBJECT
adapter._on_subject_position(estimate)
adapter._on_framing_active(Bool(data=True))
for step in range(600):
    send_command(step)

assert abs(math.remainder(sent_yaw_deg() - 180.0, 360.0)) <= 3.0, sent_yaw_deg()
adapter._on_framing_active(Bool(data=False))
for step in range(600, 1200):
    send_command(step)

assert abs(sent_yaw_deg()) <= 3.0, sent_yaw_deg()
adapter.destroy_node()
rclpy.shutdown()
"""


BASELINE_SENDS_THE_PLANNER_YAW_UNCHANGED = """
import math

import rclpy
from quadrotor_msgs.msg import PositionCommand

from cine_agent.setpoint_sender.planner_setpoint_adapter import PlannerSetpointAdapter

rclpy.init(args=['--ros-args', '-p', 'cinematic_yaw:=false'])
adapter = PlannerSetpointAdapter()
published = []
adapter._publisher.publish = published.append
for step, yaw in enumerate((0.0, math.pi / 2)):
    command = PositionCommand()
    command.header.stamp.sec = 10
    command.header.stamp.nanosec = step * 10_000_000
    command.position.z = 1.0
    command.yaw = yaw
    adapter._on_position_command(command)

last = published[-1]
sent_yaw = 2.0 * math.atan2(last.pose.orientation.z, last.pose.orientation.w)
assert abs(sent_yaw - math.pi / 2) <= 1e-9, sent_yaw
adapter.destroy_node()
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


def test_filming_step_never_exceeds_the_latched_arc_speed_cap():
    result = _run_against_package_source(FILMING_STEP_KEEPS_THE_LATCHED_ARC_SPEED_CAP)

    assert result.returncode == 0, result.stderr


def test_limiter_caps_speed_while_baseline_framing_cue_is_active():
    result = _run_against_package_source(BASELINE_CUE_CAPS_STEPS_AT_THE_FOCUS_SPEED)

    assert result.returncode == 0, result.stderr


def test_limiter_slows_steps_approaching_the_filming_entry_before_the_cue():
    result = _run_against_package_source(APPROACH_CAP_SLOWS_STEPS_BEFORE_THE_CUE)

    assert result.returncode == 0, result.stderr


def test_approach_holds_the_filming_speed_while_the_drone_is_in_the_slow_in_zone():
    result = _run_against_package_source(
        APPROACH_HOLDS_FILMING_SPEED_WHILE_THE_DRONE_IS_IN_THE_SLOW_IN_ZONE,
    )

    assert result.returncode == 0, result.stderr


def test_approach_holds_the_filming_speed_after_the_drone_passes_the_entry_before_the_cue():
    result = _run_against_package_source(
        APPROACH_HOLDS_FILMING_SPEED_AFTER_THE_DRONE_PASSES_THE_ENTRY,
    )

    assert result.returncode == 0, result.stderr


def test_sent_orientation_turns_within_the_yaw_acceleration_limit():
    result = _run_against_package_source(SENT_ORIENTATION_TURNS_WITHIN_THE_YAW_ACCELERATION_LIMIT)

    assert result.returncode == 0, result.stderr


def test_sent_orientation_turns_back_to_the_planner_heading_after_filming():
    result = _run_against_package_source(
        SENT_ORIENTATION_TURNS_BACK_TO_THE_PLANNER_HEADING_AFTER_FILMING,
    )

    assert result.returncode == 0, result.stderr


def test_baseline_sends_the_planner_yaw_unchanged():
    result = _run_against_package_source(BASELINE_SENDS_THE_PLANNER_YAW_UNCHANGED)

    assert result.returncode == 0, result.stderr
