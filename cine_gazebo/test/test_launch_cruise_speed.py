"""The Modal runner's cruise speed override reaches cinematic_run.launch.py as default_max_vel."""

import ast
from pathlib import Path

LAUNCH_FILE = Path(__file__).resolve().parents[1] / 'launch' / 'gazebo_sim.launch.py'


def _tree():
    return ast.parse(LAUNCH_FILE.read_text())


def _declared_default_source(name):
    for call in ast.walk(_tree()):
        if (
            isinstance(call, ast.Call)
            and getattr(call.func, 'id', None) == 'DeclareLaunchArgument'
            and getattr(call.args[0], 'value', None) == name
        ):
            return next(
                ast.unparse(keyword.value)
                for keyword in call.keywords
                if keyword.arg == 'default_value'
            )

    return None


def _function_source(name):
    function = next(
        node for node in _tree().body if isinstance(node, ast.FunctionDef) and node.name == name
    )

    return ast.unparse(function)


def _module_constant(name):
    for node in _tree().body:
        if isinstance(node, ast.Assign) and [target.id for target in node.targets] == [name]:
            return ast.literal_eval(node.value)

    raise AssertionError(f'{name} is not a module-level literal in {LAUNCH_FILE}')


def test_cruise_speed_defaults_to_the_variable_the_modal_runner_sets_and_empty_otherwise():
    assert _declared_default_source('default_max_vel') == (
        "EnvironmentVariable('CINE_DEFAULT_MAX_VEL', default_value='')"
    )


def test_the_mission_hands_the_cruise_speed_to_cinematic_run():
    assert "'default_max_vel'" in _function_source('_start_mission')


def test_run_record_names_the_cruise_speed():
    assert 'default_max_vel' in _module_constant('RECORDED_LAUNCH_ARGUMENTS')
