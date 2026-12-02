"""What the simulator launch changes to fly the baseline instead of CINE."""

import ast
from pathlib import Path

import pytest
from cine_gazebo.method_switches import BASELINE_FRAMING_TOPIC, method_switches

LAUNCH_FILE = Path(__file__).resolve().parents[1] / 'launch' / 'gazebo_sim.launch.py'


def _tree():
    return ast.parse(LAUNCH_FILE.read_text())


def _declaration(name):
    for call in ast.walk(_tree()):
        if (
            isinstance(call, ast.Call)
            and getattr(call.func, 'id', None) == 'DeclareLaunchArgument'
            and getattr(call.args[0], 'value', None) == name
        ):
            return next(
                keyword.value for keyword in call.keywords if keyword.arg == 'default_value'
            )

    raise AssertionError(f'{name} is not declared in {LAUNCH_FILE}')


def _module_constant(name):
    for node in _tree().body:
        if isinstance(node, ast.Assign) and [target.id for target in node.targets] == [name]:
            return ast.literal_eval(node.value)

    raise AssertionError(f'{name} is not a module-level literal in {LAUNCH_FILE}')


def test_cine_changes_nothing_in_the_launch():
    switches = method_switches('cine')

    assert (
        switches.generator_parameters,
        switches.cinematic_run_arguments,
        switches.extra_recorded_topics,
    ) == ({}, {}, ())


def test_the_baseline_puts_the_waypoint_generator_in_baseline_mode():
    assert method_switches('baseline').generator_parameters == {'baseline_mode': True}


def test_the_baseline_follows_the_planner_bspline_without_the_cinematic_filter():
    assert method_switches('baseline').cinematic_run_arguments == {
        'use_cinematic_bspline': 'false',
    }


def test_the_baseline_keeps_the_planner_yaw_in_the_setpoint_adapter():
    assert method_switches('baseline').adapter_parameters == {'cinematic_yaw': False}


def test_cine_leaves_the_setpoint_adapter_on_its_defaults():
    assert method_switches('cine').adapter_parameters == {}


def test_the_baseline_records_its_filming_window_for_the_scorer():
    assert method_switches('baseline').extra_recorded_topics == (BASELINE_FRAMING_TOPIC,)


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="method 'magic'"):
        method_switches('magic')


@pytest.mark.parametrize(
    ('name', 'variable', 'fallback'),
    [
        ('world', 'CINE_WORLD', ''),
        ('seed', 'CINE_SEED', ''),
        ('method', 'CINE_METHOD', 'cine'),
    ],
)
def test_a_scenario_argument_defaults_to_its_environment_variable_then_its_fallback(
    name,
    variable,
    fallback,
):
    default = _declaration(name)

    assert ast.unparse(default) == (
        f'EnvironmentVariable({variable!r}, default_value={fallback!r})'
    )


def test_run_json_records_the_method():
    assert 'method' in _module_constant('RECORDED_LAUNCH_ARGUMENTS')


def _spread_dictionaries():
    return {
        ast.unparse(value)
        for node in ast.walk(_tree())
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if key is None
    }


def test_the_launch_hands_the_method_switches_to_the_generator_and_cinematic_run():
    assert {
        'switches.generator_parameters',
        'switches.cinematic_run_arguments',
        'switches.adapter_parameters',
    } <= _spread_dictionaries()
