"""Every Gazebo launch runs the glare meter and the light vector publisher, for both methods."""

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_FILE = PACKAGE_ROOT / 'launch' / 'gazebo_sim.launch.py'
SETUP_FILE = PACKAGE_ROOT / 'setup.py'


def _launched_executables():
    return [
        keyword.value.value
        for call in ast.walk(ast.parse(LAUNCH_FILE.read_text()))
        if isinstance(call, ast.Call) and getattr(call.func, 'id', None) == 'Node'
        for keyword in call.keywords
        if keyword.arg == 'executable' and isinstance(keyword.value, ast.Constant)
    ]


def test_the_sim_runs_the_glare_meter_and_the_light_vector_publisher():
    assert {'glare_meter', 'light_vector_publisher'} <= set(_launched_executables())


def test_the_package_installs_the_glare_meter_and_the_light_vector_publisher():
    setup_text = SETUP_FILE.read_text()

    assert (
        'glare_meter = cine_gazebo.glare_meter:main' in setup_text,
        'light_vector_publisher = cine_gazebo.light_vector_publisher:main' in setup_text,
    ) == (True, True)
