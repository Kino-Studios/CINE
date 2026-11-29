"""Every scenario's route survives the launch steps that read it, whatever its length."""

from pathlib import Path

import pytest
from cine_bringup.mission_waypoints import load_mission_waypoints, planner_waypoint_args
from cine_gazebo.scenario_catalog import load_catalog

PACKAGE_DIRECTORY = Path(__file__).resolve().parents[1]
CATALOG = load_catalog(PACKAGE_DIRECTORY / 'config' / 'sim_scenarios.json')
# gazebo_sim.launch.py flies the waypoint generator's route, not ego-planner's preset points.
SIM_FLIGHT_TYPE = '1'


def _route_path(name):
    return str(PACKAGE_DIRECTORY / 'config' / CATALOG[name].waypoints)


@pytest.mark.parametrize('name', sorted(CATALOG))
def test_scenario_route_loads_for_the_run_record_without_a_length_limit(name):
    assert load_mission_waypoints(_route_path(name), max_waypoints=None)


@pytest.mark.parametrize('name', sorted(CATALOG))
def test_scenario_route_becomes_planner_arguments_for_the_sim_flight_type(name):
    waypoints = load_mission_waypoints(_route_path(name), max_waypoints=None)

    assert int(planner_waypoint_args(waypoints, SIM_FLIGHT_TYPE)['point_num']) >= 1
