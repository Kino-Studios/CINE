"""Tests for the scenario and method a Modal run flies, and the catalog they come from."""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pytest
from sim_plan import (
    DEFAULT_SCENARIO,
    DEFAULT_WORLD,
    BuildParallelism,
    Scenario,
    SimRunPlan,
    make_run_id,
    parse_scenarios,
    stack_environment,
    validate_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / 'cine_gazebo' / 'config' / 'sim_scenarios.json'
WORLDS_DIRECTORY = REPO_ROOT / 'cine_gazebo' / 'worlds'
WIND_PROFILES_PATH = REPO_ROOT / 'cine_gazebo' / 'config' / 'wind_profiles.yaml'
WIND_NAMES = ['calm', 'gusty']
NOW = datetime(2026, 11, 20, 12, 0, 0)
PARALLELISM = BuildParallelism(package_workers=3, make_jobs=4)


def _plan(**overrides):
    fields = {
        'mode': 'mission',
        'cpu_cores': 8.0,
        'memory_gib': 16.0,
        'gpu': None,
        'flight_seconds': 600,
        'nav_source': 'sim',
        'wind': 'calm',
        'run_id': '2026-11-20_12-00-00_mission_sim_calm_ab12',
    }
    fields.update(overrides)

    return SimRunPlan(**fields)


def test_a_plan_made_without_a_scenario_flies_the_living_room_with_cine():
    plan = _plan()

    assert (plan.scenario, plan.method, plan.world, plan.seed) == (
        'living_room',
        'cine',
        'living_room',
        None,
    )


def test_plan_json_records_the_scenario_and_the_method():
    recorded = asdict(_plan(scenario='windy', method='baseline'))

    assert (recorded['scenario'], recorded['method']) == ('windy', 'baseline')


def test_an_unknown_method_is_reported():
    assert validate_plan(_plan(method='magic'), WIND_NAMES) == [
        "method 'magic' is not one of cine, baseline",
    ]


def test_a_negative_seed_is_reported():
    assert validate_plan(_plan(seed=-1), WIND_NAMES) == ['seed -1 is negative']


def test_the_default_run_id_keeps_its_old_form():
    assert (
        make_run_id(NOW, 'mission', 'sim', 'calm', 'ab12')
        == '2026-11-20_12-00-00_mission_sim_calm_ab12'
    )


def test_a_run_id_names_a_scenario_other_than_the_default_and_its_method():
    run_id = make_run_id(
        NOW,
        'mission',
        'sim',
        'gusty',
        'ab12',
        scenario='windy',
        method='cine',
    )

    assert run_id == '2026-11-20_12-00-00_mission_sim_gusty_windy_cine_ab12'


def test_a_run_id_names_the_baseline_method_on_the_default_scenario():
    run_id = make_run_id(NOW, 'mission', 'sim', 'calm', 'ab12', method='baseline')

    assert run_id == '2026-11-20_12-00-00_mission_sim_calm_living_room_baseline_ab12'


def test_stack_environment_hands_the_launch_the_scenario_world_and_method():
    environment = stack_environment(
        _plan(scenario='open_field', world='open_field', method='baseline'),
        PARALLELISM,
        '/tmp/colcon.yaml',
    )

    assert (
        environment['CINE_SCENARIO'],
        environment['CINE_WORLD'],
        environment['CINE_METHOD'],
    ) == ('open_field', 'open_field', 'baseline')


def test_stack_environment_passes_a_seed_only_when_the_plan_has_one():
    without_seed = stack_environment(_plan(), PARALLELISM, '/tmp/colcon.yaml')
    with_seed = stack_environment(_plan(seed=7), PARALLELISM, '/tmp/colcon.yaml')

    assert ('CINE_SEED' in without_seed, with_seed['CINE_SEED']) == (False, '7')


def test_a_scenario_entry_becomes_a_named_scenario():
    text = json.dumps(
        {
            'windy': {
                'label': 'gusty field',
                'world': 'cine_field',
                'wind': 'gusty',
            },
        },
    )

    assert parse_scenarios(text) == {
        'windy': Scenario(
            name='windy',
            label='gusty field',
            world='cine_field',
            wind='gusty',
        ),
    }


def test_a_scenario_entry_missing_its_world_is_rejected():
    text = json.dumps({'windy': {'label': 'gusty', 'wind': 'gusty'}})

    with pytest.raises(ValueError, match="scenario 'windy' is missing world"):
        parse_scenarios(text)


def test_the_catalog_keeps_the_default_scenario_as_it_flew_before():
    scenarios = parse_scenarios(CATALOG_PATH.read_text(encoding='utf-8'))

    default = scenarios['cine_field_mission']

    assert (default.world, default.wind) == ('cine_field', 'calm')


def test_the_default_scenario_is_in_the_catalog_with_the_default_world():
    # The launch refuses a CINE_WORLD that contradicts CINE_SCENARIO's world.
    scenarios = parse_scenarios(CATALOG_PATH.read_text(encoding='utf-8'))

    assert scenarios[DEFAULT_SCENARIO].world == DEFAULT_WORLD


def test_every_catalog_world_has_a_template():
    scenarios = parse_scenarios(CATALOG_PATH.read_text(encoding='utf-8'))

    missing = [
        scenario.world
        for scenario in scenarios.values()
        if not (WORLDS_DIRECTORY / f'{scenario.world}.sdf.template').is_file()
    ]

    assert missing == []


def test_every_catalog_wind_is_a_wind_profile():
    scenarios = parse_scenarios(CATALOG_PATH.read_text(encoding='utf-8'))
    profile_text = WIND_PROFILES_PATH.read_text(encoding='utf-8')

    assert all(f'\n{scenario.wind}:' in f'\n{profile_text}' for scenario in scenarios.values())


def test_the_catalog_offers_open_obstacle_and_wind_variants():
    scenarios = parse_scenarios(CATALOG_PATH.read_text(encoding='utf-8'))

    assert {'open_field', 'obstacles_near_subject', 'windy'} <= set(scenarios)
