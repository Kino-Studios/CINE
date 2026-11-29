"""The outdoor scenario worlds: each varies the surroundings, never the subject.

The indoor rooms are held to their own walls and furniture in test_room_worlds.
"""

import math
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest
import yaml
from cine_gazebo.fixed_subject import subject_pose
from cine_gazebo.model_rendering import WindProfile, render_world
from cine_gazebo.scenario_catalog import load_catalog

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
WORLDS = sorted((PACKAGE_ROOT / 'worlds').glob('*.sdf.template'))
CATALOG = load_catalog(PACKAGE_ROOT / 'config' / 'sim_scenarios.json')
OUTDOOR_SCENARIOS = sorted(name for name, scenario in CATALOG.items() if scenario.room is None)
OUTDOOR_WORLDS = sorted(
    {PACKAGE_ROOT / 'worlds' / f'{CATALOG[name].world}.sdf.template' for name in OUTDOOR_SCENARIOS},
)
WAYPOINTS_FILE = PACKAGE_ROOT / 'config' / 'mission_waypoints.yaml'
CINE_FIELD = PACKAGE_ROOT / 'worlds' / 'cine_field.sdf.template'
# Where the chair's include stands; its measured centre sits 0.02 m behind, under the seat.
SUBJECT_STANDING_POINT = (0.0, 10.0)
SUBJECT_CENTRE = (0.0, 10.02, 0.3955)
CALM = WindProfile(
    linear_velocity=(0.0, 0.0, 0.0),
    horizontal_magnitude_stddev=0.0,
    horizontal_direction_stddev=0.0,
    vertical_stddev=0.0,
)
# The drone's own radius plus a margin: a pillar closer than this to a route leg would be a
# collision the route itself asks for.
ROUTE_CLEARANCE_M = 1.5


def _world_element(template_path):
    return ElementTree.fromstring(render_world(template_path.read_text(), CALM)).find('world')


def _static_obstacles(template_path):
    """(name, x, y, radius, half_size_x, half_size_y): a cylinder has a radius, a box half sizes."""

    obstacles = []

    for model in _world_element(template_path).findall('model'):
        pose = [float(value) for value in model.findtext('pose').split()]
        geometry = model.find('link/collision/geometry')
        if geometry.find('cylinder') is not None:
            radius = float(geometry.findtext('cylinder/radius'))
            obstacles.append((model.get('name'), pose[0], pose[1], radius, 0.0, 0.0))
        else:
            size_x, size_y, _ = (float(value) for value in geometry.findtext('box/size').split())
            obstacles.append((model.get('name'), pose[0], pose[1], 0.0, size_x / 2, size_y / 2))

    return obstacles


def _gap_to_obstacle(point, obstacle):
    _, x, y, radius, half_size_x, half_size_y = obstacle
    outside_x = max(abs(point[0] - x) - half_size_x, 0.0)
    outside_y = max(abs(point[1] - y) - half_size_y, 0.0)

    return math.hypot(outside_x, outside_y) - radius


def _gap_between_leg_and_obstacle(start, end, obstacle):
    samples = 200
    points = [
        (
            start[0] + (end[0] - start[0]) * step / samples,
            start[1] + (end[1] - start[1]) * step / samples,
        )
        for step in range(samples + 1)
    ]

    return min(_gap_to_obstacle(point, obstacle) for point in points)


@pytest.mark.parametrize('template_path', WORLDS, ids=lambda path: path.name)
def test_a_world_is_named_after_its_file_since_run_json_and_the_pose_frame_use_that_name(
    template_path,
):
    assert _world_element(template_path).get('name') == template_path.name.removesuffix(
        '.sdf.template',
    )


@pytest.mark.parametrize('template_path', OUTDOOR_WORLDS, ids=lambda path: path.name)
def test_every_outdoor_world_keeps_the_chair_on_the_same_spot(template_path):
    position = subject_pose(render_world(template_path.read_text(), CALM)).position

    assert position == pytest.approx(SUBJECT_CENTRE)


@pytest.mark.parametrize('name', OUTDOOR_SCENARIOS)
def test_every_obstacle_lies_inside_the_planner_map(name):
    template_path = PACKAGE_ROOT / 'worlds' / f'{CATALOG[name].world}.sdf.template'
    half_x = CATALOG[name].planner_map.size_x / 2.0
    half_y = CATALOG[name].planner_map.size_y / 2.0

    outside = [
        name
        for name, x, y, radius, half_size_x, half_size_y in _static_obstacles(template_path)
        if abs(x) + max(radius, half_size_x) > half_x or abs(y) + max(radius, half_size_y) > half_y
    ]

    assert outside == []


@pytest.mark.parametrize('template_path', OUTDOOR_WORLDS, ids=lambda path: path.name)
def test_no_obstacle_stands_on_a_leg_of_the_mission_route(template_path):
    waypoints = [(0.0, 0.0), *[(x, y) for x, y, _ in yaml.safe_load(WAYPOINTS_FILE.read_text())]]
    legs = list(zip(waypoints, waypoints[1:]))

    blocking = [
        obstacle[0]
        for obstacle in _static_obstacles(template_path)
        for start, end in legs
        if _gap_between_leg_and_obstacle(start, end, obstacle) < ROUTE_CLEARANCE_M
    ]

    assert blocking == []


def test_the_open_field_has_no_obstacles():
    assert _static_obstacles(PACKAGE_ROOT / 'worlds' / 'open_field.sdf.template') == []


def test_the_obstacle_world_adds_three_pillars_within_three_and_a_half_metres_of_the_subject():
    gaps = [
        _gap_to_obstacle(SUBJECT_STANDING_POINT, obstacle)
        for obstacle in _static_obstacles(
            PACKAGE_ROOT / 'worlds' / 'cine_field_obstacles.sdf.template',
        )
    ]

    assert len([gap for gap in gaps if gap <= 3.5]) == 3


def test_the_obstacle_world_leaves_room_for_a_two_metre_filming_arc():
    gaps = [
        _gap_to_obstacle(SUBJECT_STANDING_POINT, obstacle)
        for obstacle in _static_obstacles(
            PACKAGE_ROOT / 'worlds' / 'cine_field_obstacles.sdf.template',
        )
    ]

    assert min(gaps) > 2.5
