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
