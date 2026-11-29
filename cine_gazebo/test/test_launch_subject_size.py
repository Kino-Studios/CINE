"""The waypoint generator plans around each scenario's own subject, not one global size."""

import ast
from pathlib import Path

import pytest
from cine_gazebo.scenario_catalog import load_catalog, subject_size_parameters

PACKAGE_DIRECTORY = Path(__file__).resolve().parents[1]
LAUNCH_FILE = PACKAGE_DIRECTORY / 'launch' / 'gazebo_sim.launch.py'
CATALOG = load_catalog(PACKAGE_DIRECTORY / 'config' / 'sim_scenarios.json')
SCENARIOS_WITH_SUBJECT = sorted(name for name, entry in CATALOG.items() if entry.subject)
SCENARIOS_WITHOUT_SUBJECT = sorted(name for name, entry in CATALOG.items() if not entry.subject)


def _generator_parameter_dictionaries():
    return [
        dictionary
        for call in ast.walk(ast.parse(LAUNCH_FILE.read_text()))
        if isinstance(call, ast.Call)
        and getattr(call.func, 'id', None) == 'Node'
        and any(
            keyword.arg == 'executable'
            and getattr(keyword.value, 'value', None) == 'cinematic_waypoint_generator'
            for keyword in call.keywords
        )
        for keyword in call.keywords
        if keyword.arg == 'parameters'
        for dictionary in ast.walk(keyword.value)
        if isinstance(dictionary, ast.Dict)
    ]


@pytest.mark.parametrize('name', SCENARIOS_WITH_SUBJECT)
def test_generator_gets_the_catalog_subject_size_of_each_scenario(name):
    subject = CATALOG[name].subject

    assert subject_size_parameters(CATALOG[name]) == {
        'subject_radius_m': subject.radius_m,
        'subject_height_m': subject.height_m,
    }


def test_launch_passes_the_scenario_subject_size_to_the_generator_node():
    spread_calls = [
        ast.unparse(value)
        for dictionary in _generator_parameter_dictionaries()
        for key, value in zip(dictionary.keys, dictionary.values, strict=True)
        if key is None
    ]

    assert 'subject_size_parameters(scenario)' in spread_calls


@pytest.mark.parametrize('name', SCENARIOS_WITHOUT_SUBJECT)
def test_scenario_without_a_subject_leaves_the_generator_defaults(name):
    assert subject_size_parameters(CATALOG[name]) == {}
