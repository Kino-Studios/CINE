"""The simulated RGB camera's frame rate, run from the launch file's own source."""

import ast
from pathlib import Path
from types import SimpleNamespace

LAUNCH_FILE = Path(__file__).resolve().parents[1] / 'launch' / 'gazebo_sim.launch.py'
RATE_NAMES = {'SIMULATED_RGB_CAMERA_RATE_HZ', 'REAL_CAMERA_RATE_NAV_SOURCES', '_camera_rate_hz'}
REAL_CAMERA_CONFIG = {'camera_publisher': {'ros__parameters': {'fps': 30.0}}}


def _camera_rate_hz():
    """The launch file's `_camera_rate_hz`, reading a stand-in for the real camera's config."""

    tree = ast.parse(LAUNCH_FILE.read_text())
    rate_nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in RATE_NAMES)
        or (
            isinstance(node, ast.Assign)
            and any(getattr(target, 'id', None) in RATE_NAMES for target in node.targets)
        )
    ]
    sensing_config = SimpleNamespace(load=lambda name: {'camera': REAL_CAMERA_CONFIG}[name])
    namespace = {'cine_sensing_config': sensing_config}
    exec(compile(ast.Module(body=rate_nodes, type_ignores=[]), str(LAUNCH_FILE), 'exec'), namespace)

    return namespace['_camera_rate_hz']


def test_ground_truth_runs_render_the_camera_at_half_the_real_rate():
    assert _camera_rate_hz()('sim') == 15.0


def test_vins_runs_render_the_camera_at_the_real_camera_rate():
    assert _camera_rate_hz()('vins') == 30.0
