import dataclasses
import json

import numpy
import pytest
import room_arc_check
from cine_agent.waypoint_automation.pathing.clearance_field import ClearanceField
from cine_eval.scene import Box, Cylinder, distance_to_obstacle

# A subject at the origin, a route running north 3 m west of it, and a pillar standing on
# the west side of the orbit where today's arc passes.
TOY_WORLD = """<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="toy">
    <model name="floor">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>
        </collision>
      </link>
    </model>
    <model name="floor_slab">
      <static>true</static>
      <pose>0 0 0.005 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>20 20 0.01</size></box></geometry>
        </collision>
      </link>
    </model>
    <model name="proxy_subject">
      <static>true</static>
      <pose>0 0 0.5 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>0.5 0.5 1.0</size></box></geometry>
        </collision>
      </link>
    </model>
    <model name="pillar">
      <static>true</static>
      <pose>-1.75 0 1.0 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>0.2 0.2 2.0</size></box></geometry>
        </collision>
      </link>
    </model>
  </world>
</sdf>
"""
TOY_ROUTE = """- [-3.0, -4.0, 1.2]
- [-3.0, -1.5, 1.2]
- [-3.0, 0.0, 1.2]
- [-3.0, 1.5, 1.2]
- [-3.0, 4.0, 1.2]
"""
TOY_SUBJECT = room_arc_check.Subject(
    position=numpy.array([0.0, 0.0, 0.5]),
    radius_m=0.3,
    height_m=1.0,
)
CAMERA = room_arc_check.Camera(
    horizontal_fov_rad=numpy.radians(98.3),
    vertical_fov_rad=numpy.radians(66.1),
    max_range_m=4.5,
)
SHORT_SIGHTED_CAMERA = room_arc_check.Camera(
    horizontal_fov_rad=numpy.radians(98.3),
    vertical_fov_rad=numpy.radians(66.1),
    max_range_m=0.5,
)
# Half the diagonal of one 0.05 m sample cell: the farthest a surface point can be from a sample.
SAMPLING_ERROR_M = 0.05 * numpy.sqrt(2.0) / 2.0
# Flight bounds whose north edge falls below the exit waypoint, so today's generator
# must clamp it.
NORTH_CUT_BOUNDS = room_arc_check.FlightBounds(
    low=numpy.array([-5.0, -5.0, 0.0]),
    high=numpy.array([5.0, 0.5, 3.0]),
    source='test',
)
# Flight bounds whose east edge cuts through the north-west stretch the unbounded solver
# flies to dodge the pillar, while both anchors stay inside.
EAST_CUT_BOUNDS = room_arc_check.FlightBounds(
    low=numpy.array([-5.0, -5.0, 0.0]),
    high=numpy.array([-0.8, 5.0, 3.0]),
    source='test',
)


@pytest.fixture(scope='module')
def toy_files(tmp_path_factory):
    directory = tmp_path_factory.mktemp('toy_room')
    world_path = directory / 'toy.sdf'
    route_path = directory / 'toy_waypoints.yaml'
    world_path.write_text(TOY_WORLD)
    route_path.write_text(TOY_ROUTE)

    return world_path, route_path


@pytest.fixture(scope='module')
def toy_report(toy_files):
    world_path, route_path = toy_files

    return room_arc_check.run_check(
        world_path,
        room_arc_check.read_route(route_path),
        TOY_SUBJECT,
        CAMERA,
    )


@pytest.fixture(scope='module')
def short_sighted_report(toy_files):
    world_path, route_path = toy_files

    return room_arc_check.run_check(
        world_path,
        room_arc_check.read_route(route_path),
        TOY_SUBJECT,
        SHORT_SIGHTED_CAMERA,
    )


@pytest.fixture(scope='module')
def north_cut_report(toy_files):
    world_path, route_path = toy_files

    return room_arc_check.run_check(
        world_path,
        room_arc_check.read_route(route_path),
        TOY_SUBJECT,
        CAMERA,
        flight_bounds=NORTH_CUT_BOUNDS,
    )


@pytest.fixture(scope='module')
def east_cut_report(toy_files):
    world_path, route_path = toy_files

    return room_arc_check.run_check(
        world_path,
        room_arc_check.read_route(route_path),
        TOY_SUBJECT,
        CAMERA,
        flight_bounds=EAST_CUT_BOUNDS,
    )


def _row(report, method, map_mode):
    return next(
        row for row in report['results'] if row['method'] == method and row['map_mode'] == map_mode
    )


def test_floor_slab_is_left_out_of_the_obstacles(toy_files):
    room = room_arc_check.load_room(toy_files[0])

    assert room.floor_names == ['floor_slab']


def test_subject_box_is_found_by_name(toy_files):
    room = room_arc_check.load_room(toy_files[0])

    assert room.subject_obstacle.name == 'proxy_subject'


def test_box_surface_samples_lie_on_the_box_surface():
    box = Box(
        name='box',
        centre=numpy.array([1.0, 2.0, 0.5]),
        size=numpy.array([0.4, 0.3, 1.0]),
        yaw=0.6,
    )

    samples = room_arc_check.sample_surface_points(box)

    assert numpy.abs(distance_to_obstacle(samples, box)).max() < 1e-9


def test_cylinder_surface_samples_lie_on_the_cylinder_surface():
    cylinder = Cylinder(name='barrel', centre=numpy.array([0.0, 0.0, 0.4]), radius=0.3, length=0.8)

    samples = room_arc_check.sample_surface_points(cylinder)

    assert numpy.abs(distance_to_obstacle(samples, cylinder)).max() < 1e-9


def test_box_samples_are_no_farther_apart_than_the_spacing():
    box = Box(name='box', centre=numpy.zeros(3), size=numpy.array([1.0, 1.0, 1.0]), yaw=0.0)
    face_points = numpy.array([[0.5, 0.013, 0.021], [0.233, 0.5, -0.377], [-0.11, 0.42, 0.5]])

    samples = room_arc_check.sample_surface_points(box)
    offsets = samples[None, :, :] - face_points[:, None, :]
    nearest_m = numpy.linalg.norm(offsets, axis=2).min(axis=1)

    assert nearest_m.max() <= SAMPLING_ERROR_M


def test_check_reports_three_methods_on_two_maps(toy_report):
    pairs = {(row['method'], row['map_mode']) for row in toy_report['results']}

    assert pairs == {
        ('todays_five_radii', 'full_map'),
        ('todays_five_radii', 'approach_visible'),
        ('best_constant_radius', 'full_map'),
        ('best_constant_radius', 'approach_visible'),
        ('room_shaped_arc', 'full_map'),
        ('room_shaped_arc', 'approach_visible'),
    }


def test_todays_arc_passes_the_pillar_closer_than_half_a_metre(toy_report):
    row = _row(toy_report, 'todays_five_radii', 'full_map')

    assert row['clearance_analytic_min_m'] < 0.5


def test_room_shaped_arc_keeps_half_a_metre_from_the_sampled_pillar(toy_report):
    row = _row(toy_report, 'room_shaped_arc', 'full_map')

    assert row['clearance_sampled_min_m'] >= 0.5


def test_room_shaped_arc_stays_within_sampling_error_of_half_a_metre_exactly(toy_report):
    row = _row(toy_report, 'room_shaped_arc', 'full_map')

    assert row['clearance_analytic_min_m'] >= 0.5 - SAMPLING_ERROR_M


def test_room_shaped_arc_leaves_the_anchors_to_dodge_the_pillar(toy_report):
    row = _row(toy_report, 'room_shaped_arc', 'full_map')

    assert abs(row['entry_drift_deg']) > 5.0


def test_constant_radius_arc_keeps_one_radius(toy_report):
    row = _row(toy_report, 'best_constant_radius', 'full_map')

    assert row['radius_max_m'] - row['radius_min_m'] < 1e-6


def test_constant_radius_arc_keeps_half_a_metre_from_the_sampled_pillar(toy_report):
    row = _row(toy_report, 'best_constant_radius', 'full_map')

    assert row['clearance_sampled_min_m'] >= 0.5


def test_ring_names_the_pillar_as_what_closes_the_west_side(toy_report):
    west = next(entry for entry in toy_report['ring']['full_map'] if entry['bearing_deg'] == 180.0)

    assert west['nearest_obstacle'] == 'pillar'


def test_arc_beyond_the_camera_range_counts_as_unseen(short_sighted_report):
    row = _row(short_sighted_report, 'todays_five_radii', 'approach_visible')

    assert row['unseen_fraction'] == 1.0


def test_arc_within_the_camera_range_is_partly_seen(toy_report):
    row = _row(toy_report, 'todays_five_radii', 'approach_visible')

    assert row['unseen_fraction'] < 1.0


def test_gate_fails_a_sweep_short_of_the_required_sweep():
    rows = [
        {
            'method': 'todays_five_radii',
            'map_mode': 'full_map',
            'feasible': True,
            'sweep_deg': 30.0,
            'clearance_analytic_min_m': 0.8,
            'clearance_sampled_min_m': 0.8,
        },
        {
            'method': 'room_shaped_arc',
            'map_mode': 'full_map',
            'feasible': True,
            'sweep_deg': 85.0,
            'clearance_analytic_min_m': 0.8,
            'clearance_sampled_min_m': 0.8,
        },
    ]

    gated = room_arc_check.evaluate_gate(rows, required_sweep_deg=90.0, obstacle_floor_m=0.5)

    assert gated[1]['gate']['sweep'] is False


def test_gate_without_a_required_sweep_fails_a_sweep_shorter_than_todays():
    rows = [
        {
            'method': 'todays_five_radii',
            'map_mode': 'full_map',
            'feasible': True,
            'sweep_deg': 40.0,
            'clearance_analytic_min_m': 0.8,
            'clearance_sampled_min_m': 0.8,
        },
        {
            'method': 'room_shaped_arc',
            'map_mode': 'full_map',
            'feasible': True,
            'sweep_deg': 30.0,
            'clearance_analytic_min_m': 0.8,
            'clearance_sampled_min_m': 0.8,
        },
    ]

    gated = room_arc_check.evaluate_gate(rows, required_sweep_deg=None, obstacle_floor_m=0.5)

    assert gated[1]['gate']['sweep'] is False


def test_gate_passes_a_sweep_within_half_an_angle_step_of_todays():
    rows = [
        {
            'method': 'todays_five_radii',
            'map_mode': 'full_map',
            'feasible': True,
            'sweep_deg': 37.0,
            'clearance_analytic_min_m': 0.8,
            'clearance_sampled_min_m': 0.8,
        },
        {
            'method': 'room_shaped_arc',
            'map_mode': 'full_map',
            'feasible': True,
            'sweep_deg': 35.0,
            'clearance_analytic_min_m': 0.8,
            'clearance_sampled_min_m': 0.8,
        },
    ]

    gated = room_arc_check.evaluate_gate(rows, required_sweep_deg=None, obstacle_floor_m=0.5)

    assert gated[1]['gate']['pass'] is True


def test_gate_fails_an_arc_closer_than_the_obstacle_floor():
    rows = [
        {
            'method': 'room_shaped_arc',
            'map_mode': 'full_map',
            'feasible': True,
            'sweep_deg': 120.0,
            'clearance_analytic_min_m': 0.48,
            'clearance_sampled_min_m': 0.51,
        },
    ]

    gated = room_arc_check.evaluate_gate(rows, required_sweep_deg=90.0, obstacle_floor_m=0.5)

    assert gated[0]['gate']['obstacle_floor'] is False


def test_command_line_writes_every_result_to_the_json_file(toy_files, tmp_path):
    world_path, route_path = toy_files
    output_path = tmp_path / 'toy_check.json'

    exit_code = room_arc_check.main(
        [
            '--world',
            str(world_path),
            '--route',
            str(route_path),
            '--subject-position',
            '0',
            '0',
            '0.5',
            '--subject-radius-m',
            '0.3',
            '--subject-height-m',
            '1.0',
            '--output',
            str(output_path),
        ],
    )

    assert exit_code == 0
    assert len(json.loads(output_path.read_text())['results']) == 6


def _wall_and_hidden_box_field():
    front_wall = Box(
        name='front',
        centre=numpy.array([2.0, 0.0, 0.0]),
        size=numpy.array([0.2, 6.0, 6.0]),
        yaw=0.0,
    )
    hidden_box = Box(
        name='hidden',
        centre=numpy.array([4.0, 0.0, 0.0]),
        size=numpy.array([0.2, 1.0, 1.0]),
        yaw=0.0,
    )
    points = numpy.concatenate(
        [
            room_arc_check.sample_surface_points(front_wall),
            room_arc_check.sample_surface_points(hidden_box),
        ],
    )
    field = ClearanceField(
        points,
        subject_center=numpy.array([100.0, 100.0, 0.0]),
        subject_radius_m=0.0,
    )
    field.add_view(
        numpy.zeros(3),
        numpy.array([1.0, 0.0, 0.0]),
        numpy.radians(98.3),
        numpy.radians(66.1),
        4.5,
    )

    return field, points


def test_seen_obstacle_points_keep_the_face_the_camera_saw():
    field, points = _wall_and_hidden_box_field()

    seen = room_arc_check.seen_obstacle_points(field, points)

    assert (seen[:, 0] < 2.0).any()


def test_seen_obstacle_points_drop_a_box_hidden_behind_a_wall():
    field, points = _wall_and_hidden_box_field()

    seen = room_arc_check.seen_obstacle_points(field, points)

    assert not (seen[:, 0] > 3.0).any()


def test_approach_visible_solver_plans_through_a_pillar_it_never_saw(short_sighted_report):
    row = _row(short_sighted_report, 'room_shaped_arc', 'approach_visible')

    assert row['clearance_analytic_min_m'] < 0.5


def test_full_map_solver_dodges_the_pillar_whatever_the_camera_saw(short_sighted_report):
    row = _row(short_sighted_report, 'room_shaped_arc', 'full_map')

    assert row['clearance_analytic_min_m'] >= 0.5 - SAMPLING_ERROR_M


def test_todays_arc_stays_inside_the_flight_bounds(north_cut_report):
    row = _row(north_cut_report, 'todays_five_radii', 'full_map')

    assert row['outside_bounds_count'] == 0


def test_constant_radius_arc_stays_inside_the_flight_bounds(east_cut_report):
    row = _row(east_cut_report, 'best_constant_radius', 'full_map')

    assert row['outside_bounds_count'] == 0


def test_room_shaped_arc_stays_inside_the_flight_bounds(east_cut_report):
    row = _row(east_cut_report, 'room_shaped_arc', 'full_map')

    assert row['outside_bounds_count'] == 0


def test_ring_closes_a_bearing_outside_the_flight_bounds(east_cut_report):
    east = next(
        entry for entry in east_cut_report['ring']['full_map'] if entry['bearing_deg'] == 0.0
    )

    assert east['reach_m'] is None


def test_clear_windows_measure_a_run_that_wraps_through_east():
    bearings_deg = [5.0 * step for step in range(72)]
    open_flags = [bearing >= 340.0 or bearing <= 55.0 for bearing in bearings_deg]

    windows = room_arc_check.clear_windows(bearings_deg, open_flags, step_deg=5.0)

    assert windows == [{'from_deg': 340.0, 'to_deg': 55.0, 'width_deg': 75.0}]


def test_gate_fails_an_arc_that_leaves_the_flight_bounds():
    rows = [
        {
            'method': 'room_shaped_arc',
            'map_mode': 'full_map',
            'feasible': True,
            'sweep_deg': 120.0,
            'clearance_analytic_min_m': 0.8,
            'clearance_sampled_min_m': 0.8,
            'outside_bounds_count': 3,
        },
    ]

    gated = room_arc_check.evaluate_gate(rows, required_sweep_deg=90.0, obstacle_floor_m=0.5)

    assert gated[0]['gate']['in_bounds'] is False


def test_gate_sweep_target_stays_at_zero_when_today_has_no_arc():
    rows = [
        {
            'method': 'todays_five_radii',
            'map_mode': 'full_map',
            'feasible': False,
            'sweep_deg': 0.0,
        },
        {
            'method': 'room_shaped_arc',
            'map_mode': 'full_map',
            'feasible': True,
            'sweep_deg': 30.0,
            'clearance_analytic_min_m': 0.8,
            'clearance_sampled_min_m': 0.8,
        },
    ]

    gated = room_arc_check.evaluate_gate(rows, required_sweep_deg=None, obstacle_floor_m=0.5)

    assert gated[1]['gate']['sweep_target_deg'] == 0.0


def test_command_line_records_the_flight_bounds(toy_files, tmp_path):
    world_path, route_path = toy_files
    output_path = tmp_path / 'toy_bounded_check.json'

    room_arc_check.main(
        [
            '--world',
            str(world_path),
            '--route',
            str(route_path),
            '--subject-position',
            '0',
            '0',
            '0.5',
            '--subject-radius-m',
            '0.3',
            '--subject-height-m',
            '1.0',
            '--flight-bounds-min',
            '-5',
            '-5',
            '0',
            '--flight-bounds-max',
            '5',
            '0.5',
            '3',
            '--output',
            str(output_path),
        ],
    )

    assert json.loads(output_path.read_text())['flight_bounds']['max'] == [5.0, 0.5, 3.0]


def test_solver_finds_no_arc_when_the_whole_orbit_lies_outside_the_flight_bounds(toy_files):
    world_path, route_path = toy_files
    far_west_bounds = room_arc_check.FlightBounds(
        low=numpy.array([-5.0, -5.0, 0.0]),
        high=numpy.array([-2.6, 5.0, 3.0]),
        source='test',
    )

    report = room_arc_check.run_check(
        world_path,
        room_arc_check.read_route(route_path),
        TOY_SUBJECT,
        CAMERA,
        flight_bounds=far_west_bounds,
    )

    assert _row(report, 'room_shaped_arc', 'full_map')['feasible'] is False


def test_constant_radius_arc_segments_keep_half_a_metre_from_an_obstacle_inside_the_ring():
    # The point sits 0.53 m inside the 1.7 m ring at bearing 0, so the ring itself clears
    # it, but the straight segment between the waypoints at -15 and +15 deg cuts to 0.47 m.
    settings = dataclasses.replace(
        room_arc_check.ArcProfileSettings.from_constants(),
        subject_radius_m=0.2,
        subject_height_m=0.8,
        desired_distance_m=1.7,
    )
    subject = room_arc_check.Subject(
        position=numpy.array([0.0, 0.0, 0.4]),
        radius_m=0.2,
        height_m=0.8,
    )
    elevation_rad = numpy.radians(15.0)
    frame = room_arc_check.ArcFrame.from_anchors(
        subject.position,
        subject.position + 1.7 * room_arc_check.directions(numpy.radians(-45.0), elevation_rad),
        subject.position + 1.7 * room_arc_check.directions(numpy.radians(45.0), elevation_rad),
        settings.angle_step_rad,
    )
    obstacle_point = numpy.array(
        [[1.7 * numpy.cos(elevation_rad) - 0.53, 0.0, 0.4 + 1.7 * numpy.sin(elevation_rad)]],
    )
    field = room_arc_check.build_clearance_field(obstacle_point, subject.position, settings)
    bounds = room_arc_check.FlightBounds(
        low=numpy.full(3, -8.0),
        high=numpy.full(3, 8.0),
        source='test',
    )

    _, points = room_arc_check.best_constant_radius_arc(field, frame, subject, settings, bounds)

    segment_midpoints = 0.5 * (points[:-1] + points[1:])
    assert field.distance_to_obstacle(segment_midpoints).min() >= settings.obstacle_floor_m


def test_constant_radius_arc_segments_keep_the_subject_floor():
    # d* at the subject floor makes the search pick the smallest allowed radius, where the
    # straight segments between 1.0 m-spaced waypoints cut inside the floor.
    settings = dataclasses.replace(
        room_arc_check.ArcProfileSettings.from_constants(),
        subject_radius_m=0.2,
        subject_height_m=0.8,
        desired_distance_m=1.4,
    )
    subject = room_arc_check.Subject(
        position=numpy.array([0.0, 0.0, 0.4]),
        radius_m=0.2,
        height_m=0.8,
    )
    elevation_rad = numpy.radians(15.0)
    frame = room_arc_check.ArcFrame.from_anchors(
        subject.position,
        subject.position + 1.7 * room_arc_check.directions(numpy.radians(-60.0), elevation_rad),
        subject.position + 1.7 * room_arc_check.directions(numpy.radians(60.0), elevation_rad),
        settings.angle_step_rad,
    )
    far_point = numpy.array([[7.0, 7.0, 1.0]])
    field = room_arc_check.build_clearance_field(far_point, subject.position, settings)
    bounds = room_arc_check.FlightBounds(
        low=numpy.full(3, -8.0),
        high=numpy.full(3, 8.0),
        source='test',
    )

    _, points = room_arc_check.best_constant_radius_arc(field, frame, subject, settings, bounds)

    segment_midpoints = 0.5 * (points[:-1] + points[1:])
    gaps_m = room_arc_check.subject_body_gap_m(
        segment_midpoints,
        subject,
        settings.airframe_radius_m,
    )
    assert gaps_m.min() >= settings.subject_clearance_m
