"""The B-spline filter switches to its slow focus limits only near the subject.

The slow cap shows up as stretched knots: both trajectories below move at 0.5 m/s, which
is under the 0.83 m/s default cap and over the 0.315 m/s damped focus cap. Each check runs
in a fresh interpreter against real rclpy, with the package source first on PYTHONPATH,
because test_cost_calculator.py replaces rclpy in sys.modules for the rest of the session.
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

# 21 control points 0.1 m apart and knots 0.2 s apart: 0.5 m/s over a 4.8 s knot span.
FILTER_PRELUDE = """
import math

import rclpy
from geometry_msgs.msg import Point
from traj_utils.msg import Bspline
from cine_agent.setpoint_adjustment.nodes.cinematic_bspline_filter import (
    CinematicBsplineFilter,
)

rclpy.init(args=ROS_ARGUMENTS)
node = CinematicBsplineFilter()
node.target_world = [0.0, 0.0, 1.0]


def filtered_knot_span_s(control_points):
    message = Bspline()
    message.order = 3
    message.pos_pts = [Point(x=x, y=y, z=z) for x, y, z in control_points]
    message.knots = [0.2 * index for index in range(len(control_points) + 4)]
    knots = node.adjust_bspline(message).knots

    return knots[-1] - knots[0]
"""

FAR_TRAJECTORY_KEEPS_ITS_TIMING = (
    'ROS_ARGUMENTS = None\n'
    + FILTER_PRELUDE
    + """
straight_line_5_m_away = [(5.0, -1.0 + 0.1 * index, 1.0) for index in range(21)]
span_s = filtered_knot_span_s(straight_line_5_m_away)
assert abs(span_s - 4.8) < 1e-6, span_s
node.destroy_node()
rclpy.shutdown()
"""
)

TRAJECTORY_AT_FILMING_DISTANCE_IS_SLOWED = (
    'ROS_ARGUMENTS = None\n'
    + FILTER_PRELUDE
    + """
arc_1_m_around_subject = [
    (math.cos(0.1 * index), math.sin(0.1 * index), 1.0) for index in range(21)
]
span_s = filtered_knot_span_s(arc_1_m_around_subject)
assert span_s > 7.0, span_s
node.destroy_node()
rclpy.shutdown()
"""
)

# 21 control points 0.24 m apart, knots 0.2 s apart: 1.2 m/s, between the 0.83 m/s configured
# cruise cap and a 1.5 m/s default_max_vel override.
FAST_LINE_5_M_AWAY = """
fast_straight_line_5_m_away = [(5.0, -2.4 + 0.24 * index, 1.0) for index in range(21)]
span_s = filtered_knot_span_s(fast_straight_line_5_m_away)
"""

FAST_TRAJECTORY_IS_SLOWED_TO_THE_CONFIGURED_CRUISE_CAP = (
    'ROS_ARGUMENTS = None\n'
    + FILTER_PRELUDE
    + FAST_LINE_5_M_AWAY
    + """
assert span_s > 6.5, span_s
node.destroy_node()
rclpy.shutdown()
"""
)

FAST_TRAJECTORY_KEEPS_ITS_TIMING_UNDER_A_RAISED_CRUISE_CAP = (
    "ROS_ARGUMENTS = ['--ros-args', '-p', 'default_max_vel:=1.5']\n"
    + FILTER_PRELUDE
    + FAST_LINE_5_M_AWAY
    + """
assert abs(span_s - 4.8) < 1e-6, span_s
node.destroy_node()
rclpy.shutdown()
"""
)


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


def test_trajectory_far_from_subject_gets_no_slow_focus_cap():
    result = _run_against_package_source(FAR_TRAJECTORY_KEEPS_ITS_TIMING)

    assert result.returncode == 0, result.stderr


def test_trajectory_within_filming_distance_gets_slow_focus_cap():
    result = _run_against_package_source(TRAJECTORY_AT_FILMING_DISTANCE_IS_SLOWED)

    assert result.returncode == 0, result.stderr


def test_trajectory_faster_than_the_configured_cruise_cap_is_slowed_to_it():
    result = _run_against_package_source(FAST_TRAJECTORY_IS_SLOWED_TO_THE_CONFIGURED_CRUISE_CAP)

    assert result.returncode == 0, result.stderr


def test_default_max_vel_parameter_raises_the_cruise_cap():
    result = _run_against_package_source(
        FAST_TRAJECTORY_KEEPS_ITS_TIMING_UNDER_A_RAISED_CRUISE_CAP,
    )

    assert result.returncode == 0, result.stderr
