"""The scenario catalog the launch reads: which world, route, map and takeoff a scenario flies."""

import json
from pathlib import Path

import pytest
from cine_gazebo.scenario_catalog import (
    DEFAULT_SCENARIO,
    load_catalog,
    load_scenario,
    resolve_world,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CATALOG_FILE = PACKAGE_ROOT / 'config' / 'sim_scenarios.json'
OUTDOOR_SCENARIOS = ('cine_field_mission', 'open_field', 'obstacles_near_subject', 'windy')


def test_the_default_scenario_is_the_living_room():
    assert DEFAULT_SCENARIO == 'living_room'


def test_the_catalog_offers_the_three_rooms():
    assert {'living_room', 'office', 'hall'} <= set(load_catalog(CATALOG_FILE))


def test_a_scenario_names_the_world_it_flies():
    assert load_scenario(CATALOG_FILE, 'office').world == 'office'


@pytest.mark.parametrize('name', sorted(json.loads(CATALOG_FILE.read_text())))
def test_every_scenario_names_a_world_file_that_exists(name):
    world = load_scenario(CATALOG_FILE, name).world

    assert (PACKAGE_ROOT / 'worlds' / f'{world}.sdf.template').is_file()


@pytest.mark.parametrize('name', sorted(json.loads(CATALOG_FILE.read_text())))
def test_every_scenario_names_a_waypoint_file_that_exists(name):
    waypoints = load_scenario(CATALOG_FILE, name).waypoints

    assert (PACKAGE_ROOT / 'config' / waypoints).is_file()


@pytest.mark.parametrize('name', OUTDOOR_SCENARIOS)
def test_the_outdoor_scenarios_keep_the_map_and_route_they_flew_before(name):
    scenario = load_scenario(CATALOG_FILE, name)

    assert (
        scenario.waypoints,
        scenario.planner_map.size_x,
        scenario.planner_map.size_y,
        scenario.planner_map.size_z,
        scenario.planner_map.virtual_ceiling,
        scenario.flight_bounds_min,
        scenario.flight_bounds_max,
        scenario.takeoff_altitude_m,
    ) == (
        'mission_waypoints.yaml',
        30.0,
        56.0,
        5.0,
        4.5,
        (-10.0, -10.0, 0.0),
        (10.0, 20.0, 3.5),
        2.5,
    )


def test_an_unknown_scenario_is_refused_with_the_names_on_offer():
    with pytest.raises(ValueError, match="scenario 'garage'.*living_room"):
        load_scenario(CATALOG_FILE, 'garage')


def test_a_scenario_missing_a_field_is_refused(tmp_path):
    catalog = json.loads(CATALOG_FILE.read_text())
    del catalog['hall']['takeoff_altitude_m']
    broken = tmp_path / 'sim_scenarios.json'
    broken.write_text(json.dumps(catalog))

    with pytest.raises(ValueError, match="scenario 'hall' is missing takeoff_altitude_m"):
        load_catalog(broken)


def test_an_empty_world_argument_flies_the_scenario_world():
    assert resolve_world(load_scenario(CATALOG_FILE, 'hall'), '') == 'hall'


def test_a_world_argument_that_matches_the_scenario_is_kept():
    assert resolve_world(load_scenario(CATALOG_FILE, 'hall'), 'hall') == 'hall'


def test_a_world_argument_that_contradicts_the_scenario_is_refused():
    with pytest.raises(ValueError, match="world 'office'.*scenario 'hall' flies 'hall'"):
        resolve_world(load_scenario(CATALOG_FILE, 'hall'), 'office')


def test_hall_scenario_targets_the_sofa_class():
    assert load_scenario(CATALOG_FILE, 'hall').subject.class_id == 1


def test_living_room_scenario_targets_the_chair_class():
    assert load_scenario(CATALOG_FILE, 'living_room').subject.class_id == 2


def test_office_scenario_targets_the_potted_plant_class():
    assert load_scenario(CATALOG_FILE, 'office').subject.class_id == 10


@pytest.mark.parametrize('name', OUTDOOR_SCENARIOS)
def test_the_outdoor_scenarios_keep_the_default_subject(name):
    assert load_scenario(CATALOG_FILE, name).subject is None


def test_a_subject_missing_a_field_is_refused(tmp_path):
    catalog = json.loads(CATALOG_FILE.read_text())
    del catalog['hall']['subject']['radius_m']
    broken = tmp_path / 'sim_scenarios.json'
    broken.write_text(json.dumps(catalog))

    with pytest.raises(ValueError, match="scenario 'hall' is missing subject.radius_m"):
        load_catalog(broken)
