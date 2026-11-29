"""The Gazebo launch starts VINS only when VINS navigates the drone.

Runs the launch file's own VINS selector with a fake launch Node, so it needs no ROS install.
"""

import ast
from pathlib import Path

LAUNCH_FILE = Path(__file__).resolve().parents[1] / 'launch' / 'gazebo_sim.launch.py'
SELECTOR_NAME = '_visual_inertial_odometry'


class FakeNode:
    def __init__(self, **arguments):
        self.arguments = arguments


def _launched_nodes(nav_source):
    tree = ast.parse(LAUNCH_FILE.read_text())
    selector = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == SELECTOR_NAME
    )
    namespace = {
        'Node': FakeNode,
        'VINS_CONFIG_PATH': Path('vins_config.yaml'),
        '_render_vins_config': lambda: None,
    }
    exec(compile(ast.Module(body=[selector], type_ignores=[]), str(LAUNCH_FILE), 'exec'), namespace)

    return namespace[SELECTOR_NAME](nav_source)


def test_sim_nav_source_does_not_start_vins():
    # Under sim the autopilot flies on simulated GPS and nothing reads the VINS estimate, while
    # vins_node segfaulted mid-flight in every cloud run and failed it as process_died.
    executables = [node.arguments['executable'] for node in _launched_nodes('sim')]

    assert executables == []


def test_vins_nav_source_starts_vins():
    executables = [node.arguments['executable'] for node in _launched_nodes('vins')]

    assert executables == ['vins_node', 'vio_publisher']


def test_vins_nav_source_forwards_vio_poses_to_the_autopilot():
    vio_publisher = next(
        node for node in _launched_nodes('vins') if node.arguments['executable'] == 'vio_publisher'
    )

    assert vio_publisher.arguments['parameters'] == [{'forward_to_autopilot': True}]
