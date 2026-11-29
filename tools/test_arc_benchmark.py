import csv
import math

import arc_benchmark
import numpy
import pytest
import room_arc_check
from cine_eval.scene import Cylinder, distance_to_obstacle

SETUP = arc_benchmark.make_setup()
SUBJECT_AXIS_POINT = numpy.array([[0.0, 0.0, 0.5 * arc_benchmark.OBSTACLE_HEIGHT_M]])


def _layout(obstacles):
    return arc_benchmark.Layout(
        seed=0,
        subject=arc_benchmark.subject_obstacle('cylinder'),
        obstacles=obstacles,
    )


def _axis_distances(layout):
    return [
        float(distance_to_obstacle(SUBJECT_AXIS_POINT, obstacle)[0])
        for obstacle in layout.obstacles
    ]


def _method_row(safe, on_target, framing_error_m, drift_deg, solve_time_s=0.1):
    return {
        'feasible': framing_error_m is not None,
        'safe_arc_success': safe,
        'on_target_success': on_target,
        'worst_drift_deg': drift_deg,
        'sweep_fraction': 1.0 if framing_error_m is not None else 0.0,
        'framing_error_m': framing_error_m,
        'peak_radial_speed_mps': 0.0 if framing_error_m is not None else None,
        'peak_turn_rate_dps': 14.0 if framing_error_m is not None else None,
        'clearance_min_m': 0.8 if framing_error_m is not None else None,
        'solve_time_s': solve_time_s,
    }


def _summary_rows():
    return [
        {
            'seed': 0,
            'obstacle_count': 2,
            'requested_sweep_deg': 90.0,
            'methods': {'room_shaped_arc': _method_row(True, True, 0.1, 2.0)},
        },
        {
            'seed': 1,
            'obstacle_count': 2,
            'requested_sweep_deg': 90.0,
            'methods': {'room_shaped_arc': _method_row(False, False, None, None)},
        },
        {
            'seed': 2,
            'obstacle_count': 2,
            'requested_sweep_deg': 90.0,
            'methods': {'room_shaped_arc': _method_row(True, False, 0.3, 40.0)},
        },
    ]


def _success_flags(
    sweep_deg=90.0,
    true_clearance_m=0.8,
    subject_gap_m=1.0,
    entry_drift_deg=0.0,
    exit_drift_deg=0.0,
):
    return arc_benchmark.success_flags(
        {
            'sweep_deg': sweep_deg,
            'clearance_analytic_min_m': true_clearance_m,
            'outside_bounds_count': 0,
            'subject_body_gap_min_m': subject_gap_m,
            'entry_drift_deg': entry_drift_deg,
            'exit_drift_deg': exit_drift_deg,
        },
        90.0,
        SETUP.settings,
        arc_benchmark.SuccessRule(on_target_drift_deg=15.0, sampler_tolerance_m=0.005),
    )


def test_same_seed_and_count_give_the_same_layout():
    first = arc_benchmark.generate_layout(7, 6, SETUP)
    second = arc_benchmark.generate_layout(7, 6, SETUP)

    assert arc_benchmark.layout_description(first) == arc_benchmark.layout_description(second)


def test_different_seeds_give_different_layouts():
    first = arc_benchmark.generate_layout(7, 6, SETUP)
    second = arc_benchmark.generate_layout(8, 6, SETUP)

    assert arc_benchmark.layout_description(first) != arc_benchmark.layout_description(second)


def test_a_denser_layout_keeps_the_sparser_layouts_obstacles_for_the_same_seed():
    sparse = arc_benchmark.layout_description(arc_benchmark.generate_layout(3, 2, SETUP))
    dense = arc_benchmark.layout_description(arc_benchmark.generate_layout(3, 8, SETUP))

    assert dense['obstacles'][:2] == sparse['obstacles']


def test_layout_holds_the_requested_number_of_obstacles():
    layout = arc_benchmark.generate_layout(4, 12, SETUP)

    assert len(layout.obstacles) == 12


def test_obstacles_come_no_closer_to_the_subject_axis_than_the_annulus_inner_edge():
    distances = _axis_distances(arc_benchmark.generate_layout(5, 12, SETUP))

    assert min(distances) >= SETUP.annulus_inner_m - 1e-9


def test_obstacles_come_within_the_annulus_outer_edge():
    distances = _axis_distances(arc_benchmark.generate_layout(5, 12, SETUP))

    assert max(distances) <= SETUP.annulus_outer_m + 1e-9


def test_annulus_outer_edge_is_the_arcs_horizontal_reach_plus_the_obstacle_floor():
    horizontal_reach_m = SETUP.settings.radius_cap_m * math.cos(SETUP.elevation_rad)

    assert SETUP.annulus_outer_m == pytest.approx(
        horizontal_reach_m + SETUP.settings.obstacle_floor_m + arc_benchmark.ANNULUS_OUTER_GAP_M,
    )


def test_obstacles_stay_outside_the_zone_the_clearance_field_strips_as_subject():
    distances = _axis_distances(arc_benchmark.generate_layout(6, 12, SETUP))

    assert min(distances) > SETUP.settings.subject_radius_m + SETUP.settings.subject_point_margin_m


def test_layout_mixes_boxes_pillars_and_walls():
    description = arc_benchmark.layout_description(arc_benchmark.generate_layout(1, 12, SETUP))

    kinds = {entry['kind'] for entry in description['obstacles']}

    assert kinds == {'box', 'pillar', 'wall'}


def test_desired_distance_lies_above_the_subject_floor():
    band = arc_benchmark.feasible_band(SETUP, 90.0)

    assert band.subject_floor_m < SETUP.settings.desired_distance_m


def test_desired_distance_lies_below_the_radius_cap():
    band = arc_benchmark.feasible_band(SETUP, 90.0)

    assert SETUP.settings.desired_distance_m < band.radius_cap_m


def test_route_anchors_request_the_chosen_sweep():
    row = arc_benchmark.run_layout(_layout([]), 90.0, SETUP)

    assert row['requested_sweep_deg'] == pytest.approx(90.0)


def test_empty_layout_room_shaped_arc_films_at_the_desired_distance():
    row = arc_benchmark.run_layout(_layout([]), 90.0, SETUP)

    assert row['methods']['room_shaped_arc']['framing_error_m'] == pytest.approx(0.0, abs=0.026)


def test_empty_layout_room_shaped_arc_is_a_safe_arc():
    row = arc_benchmark.run_layout(_layout([]), 90.0, SETUP)

    assert row['methods']['room_shaped_arc']['safe_arc_success'] is True


def test_empty_layout_room_shaped_arc_covers_the_whole_requested_sweep():
    row = arc_benchmark.run_layout(_layout([]), 90.0, SETUP)

    assert row['methods']['room_shaped_arc']['sweep_fraction'] == pytest.approx(1.0)


def test_pillar_on_the_arc_midpoint_makes_todays_arc_pass_too_close():
    pillar = Cylinder(name='pillar', centre=numpy.array([1.75, 0.0, 1.0]), radius=0.15, length=2.0)

    row = arc_benchmark.run_layout(_layout([pillar]), 90.0, SETUP)

    assert row['methods']['todays_five_radii']['safe_arc_success'] is False


def test_pillar_on_the_arc_midpoint_leaves_the_room_shaped_arc_a_safe_full_sweep():
    pillar = Cylinder(name='pillar', centre=numpy.array([1.75, 0.0, 1.0]), radius=0.15, length=2.0)

    row = arc_benchmark.run_layout(_layout([pillar]), 90.0, SETUP)

    assert row['methods']['room_shaped_arc']['safe_arc_success'] is True


def test_constant_radius_profile_has_no_radial_speed():
    motion = arc_benchmark.profile_motion(
        numpy.radians([0.0, 5.0, 10.0]),
        numpy.array([1.6, 1.6, 1.6]),
        0.0,
        SETUP.settings,
    )

    assert motion['peak_radial_speed_mps'] == pytest.approx(0.0)


def test_constant_radius_profile_turns_at_the_pan_rate_limit():
    motion = arc_benchmark.profile_motion(
        numpy.radians([0.0, 5.0, 10.0]),
        numpy.array([1.6, 1.6, 1.6]),
        0.0,
        SETUP.settings,
    )

    assert motion['peak_turn_rate_dps'] == pytest.approx(math.degrees(0.25))


def test_push_out_profile_reports_radial_speed_from_the_filming_speed():
    # 1.6 -> 1.7 m over 5 deg at 0.25 x 1.65 m/s: 0.1 m in 0.4250 s.
    motion = arc_benchmark.profile_motion(
        numpy.radians([0.0, 5.0]),
        numpy.array([1.6, 1.7]),
        0.0,
        SETUP.settings,
    )

    assert motion['peak_radial_speed_mps'] == pytest.approx(0.2353, abs=1e-4)


def test_profile_framing_error_is_the_mean_distance_from_the_desired_distance():
    motion = arc_benchmark.profile_motion(
        numpy.radians([0.0, 5.0, 10.0]),
        numpy.array([1.5, 1.7, 1.9]),
        0.0,
        SETUP.settings,
    )

    assert motion['framing_error_m'] == pytest.approx(0.4 / 3.0)


def test_summary_safe_arc_success_rate_counts_every_layout():
    summary = arc_benchmark.summarise(_summary_rows())

    assert summary[0]['safe_arc_success_rate'] == pytest.approx(2.0 / 3.0)


def test_summary_framing_error_averages_only_layouts_with_an_arc():
    summary = arc_benchmark.summarise(_summary_rows())

    assert summary[0]['framing_error_m_mean'] == pytest.approx(0.2)


def test_summary_sweep_fraction_counts_a_missing_arc_as_zero():
    summary = arc_benchmark.summarise(_summary_rows())

    assert summary[0]['sweep_fraction_mean'] == pytest.approx(2.0 / 3.0)


def test_csv_holds_one_row_per_sweep_density_and_method(tmp_path):
    path = tmp_path / 'summary.csv'

    arc_benchmark.write_summary_csv(arc_benchmark.summarise(_summary_rows()), path)

    with path.open(newline='') as file_handle:
        rows = list(csv.DictReader(file_handle))

    assert [(row['requested_sweep_deg'], row['obstacle_count'], row['method']) for row in rows] == [
        ('90.0', '2', 'room_shaped_arc'),
    ]


def test_csv_writes_the_safe_arc_success_rate(tmp_path):
    path = tmp_path / 'summary.csv'

    arc_benchmark.write_summary_csv(arc_benchmark.summarise(_summary_rows()), path)

    with path.open(newline='') as file_handle:
        row = next(csv.DictReader(file_handle))

    assert float(row['safe_arc_success_rate']) == pytest.approx(2.0 / 3.0)


def test_csv_writes_a_computed_sweep_as_a_round_number(tmp_path):
    path = tmp_path / 'summary.csv'
    row = arc_benchmark.run_layout(_layout([]), 60.0, SETUP)

    arc_benchmark.write_summary_csv(arc_benchmark.summarise([row]), path)

    with path.open(newline='') as file_handle:
        csv_row = next(csv.DictReader(file_handle))

    assert csv_row['requested_sweep_deg'] == '60.0'


def test_summary_on_target_success_rate_counts_every_layout():
    summary = arc_benchmark.summarise(_summary_rows())

    assert summary[0]['on_target_success_rate'] == pytest.approx(1.0 / 3.0)


def test_summary_drift_averages_only_the_safe_arcs():
    summary = arc_benchmark.summarise(_summary_rows())

    assert summary[0]['drift_deg_mean_over_successes'] == pytest.approx(21.0)


def test_summary_relocated_share_counts_safe_arcs_drifting_past_five_degrees():
    summary = arc_benchmark.summarise(_summary_rows())

    assert summary[0]['relocated_share_over_successes'] == pytest.approx(0.5)


def test_arc_passing_the_gate_with_room_to_the_subject_is_a_safe_arc():
    assert _success_flags()['safe_arc_success'] is True


def test_arc_closer_to_the_subject_than_its_floor_is_not_a_safe_arc():
    flags = _success_flags(subject_gap_m=SETUP.settings.subject_clearance_m - 0.05)

    assert flags['safe_arc_success'] is False


def test_arc_short_of_the_requested_sweep_is_not_a_safe_arc():
    assert _success_flags(sweep_deg=80.0)['safe_arc_success'] is False


def test_arc_within_the_sampler_tolerance_under_the_obstacle_floor_is_a_safe_arc():
    assert _success_flags(true_clearance_m=0.497)['safe_arc_success'] is True


def test_arc_within_the_sampler_tolerance_still_counts_as_under_the_obstacle_floor():
    assert _success_flags(true_clearance_m=0.497)['below_obstacle_floor_true_shape'] is True


def test_arc_past_the_sampler_tolerance_under_the_obstacle_floor_is_not_a_safe_arc():
    assert _success_flags(true_clearance_m=0.49)['safe_arc_success'] is False


def test_safe_arc_ending_within_the_drift_limit_is_on_target():
    assert _success_flags(entry_drift_deg=10.0, exit_drift_deg=-10.0)['on_target_success'] is True


def test_safe_arc_ending_past_the_drift_limit_is_not_on_target():
    assert _success_flags(exit_drift_deg=-20.0)['on_target_success'] is False


def test_worst_drift_is_the_larger_end_drift_in_size():
    assert _success_flags(entry_drift_deg=5.0, exit_drift_deg=-20.0)['worst_drift_deg'] == 20.0


def test_method_arc_whose_segment_passes_045_m_from_a_pillar_is_not_a_safe_arc():
    # Waypoints every 30 deg at d* clear the pillar by 0.6 m; the straight segment
    # between the -15 and +15 deg waypoints passes 0.45 m from it.
    centre = SETUP.subject_position
    bearings_rad = numpy.radians([-45.0, -15.0, 15.0, 45.0])
    points = numpy.array(
        [
            centre
            + SETUP.settings.desired_distance_m
            * room_arc_check.directions(bearing_rad, SETUP.elevation_rad)
            for bearing_rad in bearings_rad
        ],
    )
    segment_horizontal_m = float(numpy.hypot(*(0.5 * (points[1] + points[2]))[:2]))
    pillar = Cylinder(
        name='pillar',
        centre=numpy.array([segment_horizontal_m - 0.45 - 0.1, 0.0, 1.0]),
        radius=0.1,
        length=2.0,
    )
    subject = arc_benchmark.subject_obstacle('cylinder')
    field = room_arc_check.build_clearance_field(
        numpy.concatenate(
            [room_arc_check.sample_surface_points(shape) for shape in (subject, pillar)],
        ),
        centre,
        SETUP.settings,
    )
    frame = room_arc_check.ArcFrame.from_anchors(
        centre,
        points[0],
        points[-1],
        SETUP.settings.angle_step_rad,
    )
    room = room_arc_check.Room(
        obstacles=[pillar, subject],
        subject_obstacle=subject,
        floor_names=[],
        skipped=[],
    )
    arc = (points, *arc_benchmark._profile_of_points(points, centre))

    result = arc_benchmark._method_result(arc, (frame, field, room, SETUP.bounds), SETUP, 90.0, 0.0)

    assert result['safe_arc_success'] is False
