"""The flight starter node hands its ROS parameters to the pure starter logic.

The node imports rclpy and MAVROS messages, so its source is read instead of imported.
"""

import ast
from pathlib import Path

NODE_FILE = Path(__file__).resolve().parents[1] / 'cine_gazebo' / 'sitl_flight_starter.py'


def _calls(function_name):
    return [
        node
        for node in ast.walk(ast.parse(NODE_FILE.read_text()))
        if isinstance(node, ast.Call)
        and (getattr(node.func, 'id', None) or getattr(node.func, 'attr', None)) == function_name
    ]


def test_the_node_declares_a_takeoff_altitude_parameter():
    declared = {
        call.args[0].value
        for call in _calls('declare_parameter')
        if isinstance(call.args[0], ast.Constant)
    }

    assert 'takeoff_altitude_m' in declared


def test_the_node_passes_the_takeoff_altitude_to_the_starter():
    (config_call,) = _calls('StarterConfig')

    assert 'takeoff_altitude_m' in {keyword.arg for keyword in config_call.keywords}
