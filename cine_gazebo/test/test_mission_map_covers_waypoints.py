"""Every scenario's planner map holds its whole route, under a ceiling inside the map."""

from pathlib import Path

import pytest
import yaml
from cine_gazebo.scenario_catalog import load_catalog

PACKAGE_DIRECTORY = Path(__file__).resolve().parents[1]
CATALOG = load_catalog(PACKAGE_DIRECTORY / 'config' / 'sim_scenarios.json')
OUTDOOR_SCENARIOS = sorted(name for name, scenario in CATALOG.items() if scenario.room is None)
# GridMap centres x and y on the origin and starts z at grid_map/ground_height, which
# advanced_param.launch.py sets to this.
PLANNER_GROUND_HEIGHT = -0.01
MARGIN_M = 1.0


def _waypoints(scenario):
    return yaml.safe_load((PACKAGE_DIRECTORY / 'config' / scenario.waypoints).read_text())


@pytest.mark.parametrize('name', sorted(CATALOG))
def test_every_waypoint_lies_inside_the_planner_map_horizontally_with_margin(name):
    scenario = CATALOG[name]
    half_x = scenario.planner_map.size_x / 2.0
    half_y = scenario.planner_map.size_y / 2.0

    assert all(
        abs(x) <= half_x - MARGIN_M and abs(y) <= half_y - MARGIN_M
        for x, y, _ in _waypoints(scenario)
    )


# A room's ceiling leaves no metre of margin; test_room_worlds holds the room scenarios to
# their own ceiling instead.
@pytest.mark.parametrize('name', OUTDOOR_SCENARIOS)
def test_every_outdoor_waypoint_lies_below_the_planner_ceiling_with_margin(name):
    scenario = CATALOG[name]

    assert (
        max(z for _, _, z in _waypoints(scenario))
        <= scenario.planner_map.virtual_ceiling - MARGIN_M
    )


@pytest.mark.parametrize('name', sorted(CATALOG))
def test_the_planner_ceiling_lies_inside_the_planner_map(name):
    planner_map = CATALOG[name].planner_map

    assert planner_map.virtual_ceiling <= PLANNER_GROUND_HEIGHT + planner_map.size_z
