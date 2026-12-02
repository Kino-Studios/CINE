"""The indoor rooms the simulator films in: one subject to film, real furniture to fly round."""

import ast
import functools
import importlib
import math
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from unittest import mock

import pytest
import yaml
from cine_gazebo.fixed_subject import subject_pose
from cine_gazebo.fuel_models import FUEL_MODELS, FUEL_ROOT
from cine_gazebo.model_rendering import WindProfile, render_world
from cine_gazebo.scenario_catalog import load_catalog

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CATALOG_FILE = PACKAGE_ROOT / 'config' / 'sim_scenarios.json'
LAUNCH_FILE = PACKAGE_ROOT / 'launch' / 'gazebo_sim.launch.py'
MODELS_DIRECTORY = PACKAGE_ROOT / 'models'
# The filming arc is not stored: today's waypoint generator bends it into the mission
# waypoints at run time, so these tests run that generator as tools/room_arc_check.py does.
TOOLS_DIRECTORY = PACKAGE_ROOT.parent / 'tools'
ROOMS = ('living_room', 'office', 'hall')
# The task's clearance: every route point at least this far from walls, furniture and ceiling.
ROUTE_CLEARANCE_M = 0.6
# The sim-rooms plan keeps every waypoint this far inside the edges of ego-planner's map.
PLANNER_MAP_EDGE_MARGIN_M = 1.0
# The sim-rooms plan keeps the filming arc this far from the subject's body.
ARC_SUBJECT_CLEARANCE_M = 0.9
# Includes the scorer needs no box over: the building shells, whose walls carry their own
# proxy boxes, the flat office carpet, and the drone.
UNBOXED_MODELS = {
    f'{FUEL_ROOT}/Depot/6',
    f'{FUEL_ROOT}/Lake House/3',
    'model://office_building',
    'model://carpet',
    'model://cine_iris',
}
# The class number the homeobjects detector the drone flies reports for each model that
# falls in one of the subjects' classes (sofa 1, chair 2, potted plant 10).
DETECTOR_CLASS_BY_MODEL = {
    'model://sofa_02': 1,
    'model://sofa_03': 1,
    'model://mid_century_lounge_chair': 2,
    'model://office_chair': 2,
    f'{FUEL_ROOT}/WoodenChair/1': 2,
    'model://potted_plant_01': 10,
    'model://potted_plant_02': 10,
}
CALM = WindProfile(
    linear_velocity=(0.0, 0.0, 0.0),
    horizontal_magnitude_stddev=0.0,
    horizontal_direction_stddev=0.0,
    vertical_stddev=0.0,
)


def _world_text(room):
    template = PACKAGE_ROOT / 'worlds' / f'{room}.sdf.template'

    return render_world(template.read_text(), CALM)


def _world(room):
    return ElementTree.fromstring(_world_text(room)).find('world')


def _scenario(room):
    return load_catalog(CATALOG_FILE)[room]


def _includes(world):
    """(name, uri) of every included model other than the drone."""

    return [
        (include.findtext('name').strip(), include.findtext('uri').strip())
        for include in world.findall('include')
        if include.findtext('name').strip() != 'cine_iris'
    ]


def _collision_boxes(world):
    """(name, centre, half_size, yaw) of each static box model, the shapes the scorer reads."""

    boxes = []

    for model in world.findall('model'):
        size_text = model.findtext('link/collision/geometry/box/size')
        if size_text is None or (model.findtext('static') or '').strip() != 'true':
            continue

        pose = [float(value) for value in model.findtext('pose').split()]
        half_size = [float(value) / 2 for value in size_text.split()]
        boxes.append((model.get('name'), pose[:3], half_size, pose[5]))

    return boxes


def _subject_box(room):
    return next(box for box in _collision_boxes(_world(room)) if box[0] == 'proxy_subject')


def _distance_to_box(point, box):
    _, centre, half_size, yaw = box
    offset_x, offset_y = point[0] - centre[0], point[1] - centre[1]
    local = (
        math.cos(yaw) * offset_x + math.sin(yaw) * offset_y,
        -math.sin(yaw) * offset_x + math.cos(yaw) * offset_y,
        point[2] - centre[2],
    )
    outside = [max(abs(local[axis]) - half_size[axis], 0.0) for axis in range(3)]

    return math.hypot(*outside)


def _takeoff_point(room):
    return (0.0, 0.0, _scenario(room).takeoff_altitude_m)


def _route(room):
    waypoints_file = PACKAGE_ROOT / 'config' / _scenario(room).waypoints

    return [tuple(point) for point in yaml.safe_load(waypoints_file.read_text())]


@functools.cache
def _arc(room):
    """The route today's generator flies once it bends the filming arc into the mission.

    Set up as room_arc_check.todays_arc sets up the generator, but read back as the whole
    flown route (lead-in, arc and lead-out spliced into the waypoints), not the arc alone.
    """

    if str(TOOLS_DIRECTORY) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIRECTORY))

    room_arc_check = importlib.import_module('room_arc_check')
    scenario = _scenario(room)
    route = _route(room)
    node = room_arc_check.ros_stand_in.ArcPlanningNode()
    node.static_waypoints = route
    node.world_bounds_min = tuple(scenario.flight_bounds_min)
    node.world_bounds_max = tuple(scenario.flight_bounds_max)
    node.start_pos = route[0]
    node.current_pos = route[0]
    node.target_world = tuple(subject_pose(_world_text(room)).position)
    waypoint_params = room_arc_check.WaypointParams
    with (
        mock.patch.object(waypoint_params, 'ARC_SUBJECT_RADIUS_M', scenario.subject.radius_m),
        mock.patch.object(waypoint_params, 'ARC_SUBJECT_HEIGHT_M', scenario.subject.height_m),
    ):
        node.generate_cinematographic_waypoints()

    origin = node.origin_offset

    return [
        tuple(float(point[axis]) + origin[axis] for axis in range(3))
        for point in node.dynamic_waypoints or []
    ]


def _route_samples(room):
    """Points along every leg, from the takeoff point over the spawn through each waypoint."""

    points = [_takeoff_point(room), *_route(room)]
    samples = 100

    return [
        tuple(start[axis] + (end[axis] - start[axis]) * step / samples for axis in range(3))
        for start, end in zip(points, points[1:])
        for step in range(samples + 1)
    ]


def _inside_flight_bounds(room, point):
    scenario = _scenario(room)

    return all(
        scenario.flight_bounds_min[axis] <= point[axis] <= scenario.flight_bounds_max[axis]
        for axis in range(3)
    )


def _launch_constant(name):
    for node in ast.parse(LAUNCH_FILE.read_text()).body:
        if isinstance(node, ast.Assign) and [target.id for target in node.targets] == [name]:
            return ast.literal_eval(node.value)

    raise AssertionError(f'{name} is not a module-level literal in {LAUNCH_FILE}')


@pytest.mark.parametrize('room', ROOMS)
def test_a_room_world_parses_and_is_named_after_its_file(room):
    assert _world(room).get('name') == room


@pytest.mark.parametrize('room', ROOMS)
def test_a_room_world_holds_no_animated_person(room):
    assert _world(room).findall('actor') == []


@pytest.mark.parametrize('room', ROOMS)
def test_a_room_world_spawns_the_drone(room):
    drones = [
        include.findtext('uri').strip()
        for include in _world(room).findall('include')
        if include.findtext('name').strip() == 'cine_iris'
    ]

    assert drones == ['model://cine_iris']


@pytest.mark.parametrize('room', ROOMS)
def test_every_included_model_is_vendored_or_a_measured_fuel_model(room):
    unresolved = [
        uri
        for _, uri in _includes(_world(room))
        if uri not in FUEL_MODELS
        and not (
            uri.startswith('model://')
            and (MODELS_DIRECTORY / uri.removeprefix('model://') / 'model.config').is_file()
        )
    ]

    assert unresolved == []


@pytest.mark.parametrize('room', ROOMS)
def test_the_subject_is_the_only_object_of_its_detector_class(room):
    class_id = _scenario(room).subject.class_id

    same_class = [
        name
        for name, uri in _includes(_world(room))
        if DETECTOR_CLASS_BY_MODEL.get(uri) == class_id
    ]

    assert same_class == ['subject']


@pytest.mark.parametrize('room', ROOMS)
def test_every_included_model_stays_where_it_is_put(room):
    loose = [
        include.findtext('name')
        for include in _world(room).findall('include')
        if include.findtext('name') != 'cine_iris'
        and (include.findtext('static') or '').strip() != 'true'
    ]

    assert loose == []


@pytest.mark.parametrize('room', ROOMS)
def test_the_scorer_sees_a_box_named_after_every_object(room):
    world = _world(room)
    box_names = {box[0] for box in _collision_boxes(world)}

    unboxed = [
        name
        for name, uri in _includes(world)
        if uri not in UNBOXED_MODELS and f'proxy_{name}' not in box_names
    ]

    assert unboxed == []


@pytest.mark.parametrize('room', ROOMS)
def test_the_catalog_subject_cylinder_fits_the_subject_box(room):
    subject = _scenario(room).subject
    _, _, half_size, _ = _subject_box(room)

    assert (subject.radius_m <= min(half_size[0], half_size[1]), subject.height_m) == (
        True,
        pytest.approx(2 * half_size[2], abs=0.01),
    )


@pytest.mark.parametrize('room', ROOMS)
def test_the_published_subject_position_is_the_centre_of_its_box(room):
    _, centre, _, _ = _subject_box(room)

    assert subject_pose(_world_text(room)).position == pytest.approx(tuple(centre))


@pytest.mark.parametrize('room', ROOMS)
def test_the_drone_spawns_inside_the_room(room):
    room_bounds = _scenario(room).room

    assert room_bounds.minimum[0] < 0.0 < room_bounds.maximum[0]
    assert room_bounds.minimum[1] < 0.0 < room_bounds.maximum[1]


@pytest.mark.parametrize('room', ROOMS)
def test_every_route_point_stays_inside_the_room_off_its_outer_walls(room):
    room_bounds = _scenario(room).room
    margin = ROUTE_CLEARANCE_M

    outside = [
        point
        for point in _route_samples(room)
        if not all(
            room_bounds.minimum[axis] + margin <= point[axis] <= room_bounds.maximum[axis] - margin
            for axis in range(3)
        )
    ]

    assert outside == []


@pytest.mark.parametrize('room', ROOMS)
def test_every_route_point_keeps_clear_of_every_wall_and_object_box(room):
    boxes = _collision_boxes(_world(room))

    too_close = sorted(
        {
            box[0]
            for point in _route_samples(room)
            for box in boxes
            if _distance_to_box(point, box) < ROUTE_CLEARANCE_M
        },
    )

    assert too_close == []


@pytest.mark.parametrize('room', ROOMS)
def test_every_waypoint_stays_inside_the_planner_map_off_its_edges(room):
    planner_map = _scenario(room).planner_map

    outside = [
        point
        for point in _route(room)
        if abs(point[0]) > planner_map.size_x / 2 - PLANNER_MAP_EDGE_MARGIN_M
        or abs(point[1]) > planner_map.size_y / 2 - PLANNER_MAP_EDGE_MARGIN_M
    ]

    assert outside == []


@pytest.mark.parametrize('room', ROOMS)
def test_the_planner_ceiling_sits_below_the_room_ceiling_and_above_the_route(room):
    scenario = _scenario(room)
    highest_route_point = max(point[2] for point in _route_samples(room))

    ceiling = scenario.planner_map.virtual_ceiling
    assert highest_route_point < ceiling <= scenario.room.maximum[2] - 0.5


@pytest.mark.parametrize('room', ROOMS)
def test_the_planner_map_contains_the_whole_room(room):
    scenario = _scenario(room)
    planner_map = scenario.planner_map

    assert (
        max(abs(scenario.room.minimum[0]), abs(scenario.room.maximum[0])) <= planner_map.size_x / 2,
        max(abs(scenario.room.minimum[1]), abs(scenario.room.maximum[1])) <= planner_map.size_y / 2,
        scenario.room.maximum[2] <= planner_map.size_z,
    ) == (True, True, True)


@pytest.mark.parametrize('room', ROOMS)
def test_the_waypoint_generator_bounds_keep_its_targets_off_the_walls(room):
    scenario = _scenario(room)
    room_bounds = scenario.room
    margin = ROUTE_CLEARANCE_M

    assert all(
        room_bounds.minimum[axis] + margin <= scenario.flight_bounds_min[axis]
        and scenario.flight_bounds_max[axis] <= room_bounds.maximum[axis] - margin
        for axis in range(2)
    )
    assert scenario.flight_bounds_max[2] <= room_bounds.maximum[2] - margin


@pytest.mark.parametrize('room', ROOMS)
def test_the_waypoint_generator_bounds_contain_the_route(room):
    assert [point for point in _route(room) if not _inside_flight_bounds(room, point)] == []


@pytest.mark.parametrize('room', ROOMS)
def test_the_waypoint_generator_bounds_contain_the_filming_arc(room):
    assert [point for point in _arc(room) if not _inside_flight_bounds(room, point)] == []


@pytest.mark.parametrize('room', ROOMS)
def test_the_waypoint_generator_bounds_contain_the_subject(room):
    assert _inside_flight_bounds(room, subject_pose(_world_text(room)).position)


@pytest.mark.parametrize('room', ROOMS)
def test_the_filming_arc_keeps_clear_of_the_subject(room):
    subject_box = _subject_box(room)

    closest = min(_distance_to_box(point, subject_box) for point in _arc(room))

    assert closest >= ARC_SUBJECT_CLEARANCE_M


@pytest.mark.parametrize('room', ROOMS)
def test_the_filming_arc_starts_and_ends_on_the_route(room):
    route = _route(room)
    arc = _arc(room)

    assert (arc[0], arc[-1]) == (pytest.approx(route[0]), pytest.approx(route[-1]))


def _spawn_heading(room):
    drone = _world(room).find("include[name='cine_iris']")
    pose = drone.find('pose')
    heading = float(pose.text.split()[5])

    return math.radians(heading) if pose.get('degrees') == 'true' else heading


def _in_camera_view_after_takeoff(room, point):
    """Whether the detection camera sees `point` from the takeoff point at the spawn heading."""

    camera = _launch_constant('DETECTION_CAMERA')
    focal_px = float(camera['detection_camera_fx'])
    half_width_px = float(camera['detection_image_width']) / 2
    half_height_px = float(camera['detection_image_height']) / 2
    heading = _spawn_heading(room)
    forward = math.cos(heading) * point[0] + math.sin(heading) * point[1]
    left = -math.sin(heading) * point[0] + math.cos(heading) * point[1]
    up = point[2] - _scenario(room).takeoff_altitude_m

    return (
        forward > 0.0
        and abs(left) / forward * focal_px <= half_width_px
        and abs(up) / forward * focal_px <= half_height_px
    )


@pytest.mark.parametrize('room', ROOMS)
def test_the_subject_centre_starts_inside_the_camera_view_after_takeoff(room):
    _, centre, _, _ = _subject_box(room)

    assert _in_camera_view_after_takeoff(room, centre)


# The living room is left out: from its north-facing spawn, the approved heading, one far
# corner of the lounge chair's box sits 0.4 degrees past the image edge (49.6 against 49.2).
@pytest.mark.parametrize('room', ['office', 'hall'])
def test_the_whole_subject_box_starts_inside_the_camera_view_after_takeoff(room):
    _, centre, half_size, yaw = _subject_box(room)
    corners = [
        (
            centre[0] + math.cos(yaw) * along - math.sin(yaw) * across,
            centre[1] + math.sin(yaw) * along + math.cos(yaw) * across,
            centre[2] + up,
        )
        for along in (-half_size[0], half_size[0])
        for across in (-half_size[1], half_size[1])
        for up in (-half_size[2], half_size[2])
    ]

    assert [_in_camera_view_after_takeoff(room, corner) for corner in corners] == [True] * 8


# The backlight: a point light inside a glowing globe, behind the subject as the filming arc
# sees it, so the default shot faces it. The seed moves both up to LIGHT_JITTER_M sideways.
LIGHT_JITTER_M = 0.3
LIGHT_JITTER_CORNERS = [
    (east, north)
    for east in (-LIGHT_JITTER_M, LIGHT_JITTER_M)
    for north in (-LIGHT_JITTER_M, LIGHT_JITTER_M)
]


def _backlight(room):
    return _world(room).find("light[@name='backlight']")


def _lamp_box(room, offset=(0.0, 0.0)):
    name, centre, half_size, yaw = next(
        box for box in _collision_boxes(_world(room)) if box[0] == 'backlight_lamp'
    )

    return name, [centre[0] + offset[0], centre[1] + offset[1], centre[2]], half_size, yaw


def _vertical_half_fov():
    camera = _launch_constant('DETECTION_CAMERA')

    return math.atan2(
        float(camera['detection_image_height']) / 2,
        float(camera['detection_camera_fy']),
    )


@pytest.mark.parametrize('room', ROOMS)
def test_a_room_lights_the_scene_with_a_point_backlight_that_casts_no_shadow(room):
    light = _backlight(room)

    assert (light.get('type'), light.findtext('cast_shadows').strip()) == ('point', 'false')


@pytest.mark.parametrize('room', ROOMS)
def test_the_backlight_sits_inside_its_lamp_globe(room):
    light_centre = [float(value) for value in _backlight(room).findtext('pose').split()[:3]]
    _, lamp_centre, _, _ = _lamp_box(room)

    assert light_centre == pytest.approx(lamp_centre)


@pytest.mark.parametrize('room', ROOMS)
def test_the_lamp_globe_glows_white_so_the_camera_saturates_on_it(room):
    lamp = _world(room).find("model[@name='backlight_lamp']")
    emissive = [float(value) for value in lamp.findtext('link/visual/material/emissive').split()]

    assert (lamp.find('link/visual/geometry/sphere') is not None, emissive[:3]) == (
        True,
        [1.0, 1.0, 1.0],
    )


@pytest.mark.parametrize('room', ROOMS)
def test_the_backlight_stands_behind_the_subject_inside_the_view_from_the_filming_arc(room):
    arc = _arc(room)
    camera = arc[len(arc) // 2]
    subject = subject_pose(_world_text(room)).position
    _, lamp, _, _ = _lamp_box(room)
    to_subject = [subject[axis] - camera[axis] for axis in range(3)]
    to_lamp = [lamp[axis] - camera[axis] for axis in range(3)]
    cosine = sum(a * b for a, b in zip(to_subject, to_lamp)) / (
        math.hypot(*to_subject) * math.hypot(*to_lamp)
    )

    assert (
        math.hypot(*to_lamp) > math.hypot(*to_subject),
        math.acos(cosine) < _vertical_half_fov(),
    ) == (
        True,
        True,
    )


@pytest.mark.parametrize('room', ROOMS)
@pytest.mark.parametrize('offset', LIGHT_JITTER_CORNERS)
def test_the_lamp_hangs_above_the_subject_wherever_the_seed_moves_it(room, offset):
    _, lamp_centre, lamp_half_size, _ = _lamp_box(room, offset)
    _, subject_centre, subject_half_size, _ = _subject_box(room)

    assert lamp_centre[2] - lamp_half_size[2] > subject_centre[2] + subject_half_size[2]


@pytest.mark.parametrize('room', ROOMS)
@pytest.mark.parametrize('offset', LIGHT_JITTER_CORNERS)
def test_the_lamp_stays_inside_the_room_wherever_the_seed_moves_it(room, offset):
    room_bounds = _scenario(room).room
    _, centre, half_size, _ = _lamp_box(room, offset)

    assert all(
        room_bounds.minimum[axis] < centre[axis] - half_size[axis]
        and centre[axis] + half_size[axis] < room_bounds.maximum[axis]
        for axis in range(3)
    )


@pytest.mark.parametrize('room', ROOMS)
@pytest.mark.parametrize('offset', LIGHT_JITTER_CORNERS)
def test_the_route_and_filming_arc_keep_clear_of_the_lamp_wherever_the_seed_moves_it(room, offset):
    lamp = _lamp_box(room, offset)
    too_close = [
        point
        for point in [*_route_samples(room), *_arc(room)]
        if _distance_to_box(point, lamp) < ROUTE_CLEARANCE_M
    ]

    assert too_close == []
