"""The arc profile solver picks a filming distance at every angle around the subject."""

import dataclasses
import math

import numpy
from cine_agent.waypoint_automation.pathing.arc_profile_solver import (
    ArcProfileSettings,
    ProfileProblem,
    build_clearance_field,
    profile_costs,
    solve_arc_profile,
    solve_profile,
)
from cine_config.constants import WaypointParams

SUBJECT_CENTER = numpy.array([0.0, 0.0, 0.4])
SPACING_M = 0.05
SETTINGS = ArcProfileSettings(
    angle_step_rad=math.radians(5.0),
    radius_step_m=0.05,
    dense_check_step_m=0.05,
    obstacle_floor_m=0.5,
    wall_band_outer_m=0.9,
    radius_cap_m=2.0,
    desired_distance_m=1.0,
    framing_tolerance_m=0.1,
    radial_speed_tolerance_mps=0.1,
    turn_rate_tolerance_rps=math.radians(15.0),
    deviation_tolerance_m=0.1,
    wall_penalty_weight=1.0,
    unknown_penalty_fraction=0.5,
    pan_rate_limit_rps=0.25,
    max_speed_mps=0.45,
    subject_radius_m=0.1,
    subject_height_m=0.8,
    airframe_radius_m=0.1,
    subject_clearance_m=0.3,
    subject_point_margin_m=0.2,
    waypoint_spacing_m=0.25,
    max_dense_check_reruns=5,
)


def anchor_at(bearing_deg, distance_m=1.2):
    bearing = math.radians(bearing_deg)

    return SUBJECT_CENTER + distance_m * numpy.array([math.cos(bearing), math.sin(bearing), 0.0])


def grid_points(min_corner, max_corner):
    axes = [
        numpy.arange(low, high + SPACING_M / 2, SPACING_M)
        for low, high in zip(min_corner, max_corner)
    ]
    grid = numpy.meshgrid(*axes, indexing='ij')

    return numpy.stack([axis.ravel() for axis in grid], axis=1)


def empty_field(settings=SETTINGS):
    return build_clearance_field(numpy.empty((0, 3)), SUBJECT_CENTER, settings)


def south_blocked_field():
    face = grid_points((-3.0, -0.4, 0.0), (3.0, -0.4, 1.2))

    return build_clearance_field(face, SUBJECT_CENTER, SETTINGS)


def west_wall_field():
    wall = grid_points((-1.3, -3.0, 0.0), (-1.3, 3.0, 1.2))

    return build_clearance_field(wall, SUBJECT_CENTER, SETTINGS)


def solve_beside_west_wall():
    return solve_arc_profile(
        west_wall_field(),
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(170.0),
        dataclasses.replace(SETTINGS, desired_distance_m=1.5),
        map_fully_known=True,
    )


def test_the_arc_flies_level_at_the_anchors_height_while_the_distance_changes():
    raised_entry = anchor_at(0.0, distance_m=1.5) + numpy.array([0.0, 0.0, 0.6])
    raised_exit = anchor_at(170.0, distance_m=1.5) + numpy.array([0.0, 0.0, 0.6])
    result = solve_arc_profile(
        west_wall_field(),
        SUBJECT_CENTER,
        raised_entry,
        raised_exit,
        dataclasses.replace(SETTINGS, desired_distance_m=1.5),
        map_fully_known=True,
    )

    assert result.radii_m.max() - result.radii_m.min() > 0.2
    # 0.957 m is where the anchors' elevation angle meets the desired 1.5 m distance.
    numpy.testing.assert_allclose(result.points[:, 2], 0.957086, atol=1e-6)


def test_a_replan_keeps_the_previous_arcs_height():
    raised_entry = anchor_at(0.0, distance_m=1.5) + numpy.array([0.0, 0.0, 0.6])
    raised_exit = anchor_at(170.0, distance_m=1.5) + numpy.array([0.0, 0.0, 0.6])
    settings = dataclasses.replace(SETTINGS, desired_distance_m=1.5)
    previous = solve_arc_profile(
        west_wall_field(),
        SUBJECT_CENTER,
        raised_entry,
        raised_exit,
        settings,
        map_fully_known=True,
    )
    lowered_exit = raised_exit - numpy.array([0.0, 0.0, 0.5])

    result = solve_arc_profile(
        west_wall_field(),
        SUBJECT_CENTER,
        previous.points[3],
        lowered_exit,
        settings,
        previous_profile=previous,
        map_fully_known=True,
    )

    numpy.testing.assert_allclose(result.points[:, 2], 0.957086, atol=1e-6)


def test_without_obstacles_the_profile_holds_the_desired_distance():
    result = solve_arc_profile(
        empty_field(),
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        SETTINGS,
    )

    numpy.testing.assert_allclose(result.radii_m, numpy.full(19, 1.0))


def test_without_obstacles_the_arc_keeps_the_requested_sweep():
    result = solve_arc_profile(
        empty_field(),
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        SETTINGS,
    )

    assert math.isclose(result.sweep_rad, math.radians(90.0))


def test_an_obstacle_across_the_south_half_moves_the_arc_to_the_north_half():
    result = solve_arc_profile(
        south_blocked_field(),
        SUBJECT_CENTER,
        anchor_at(-20.0),
        anchor_at(-160.0),
        SETTINGS,
        map_fully_known=True,
    )

    assert numpy.sin(result.angles_rad).min() > 0.0


def test_the_arc_moved_around_an_obstacle_keeps_the_obstacle_floor():
    field = south_blocked_field()
    result = solve_arc_profile(
        field,
        SUBJECT_CENTER,
        anchor_at(-20.0),
        anchor_at(-160.0),
        SETTINGS,
        map_fully_known=True,
    )

    assert field.distance_to_obstacle(result.points).min() >= 0.5


def test_a_wall_on_one_side_keeps_the_far_side_out_near_the_desired_distance():
    result = solve_beside_west_wall()

    assert result.radii_m[0] >= 1.2


def test_a_wall_on_one_side_pulls_the_near_side_in_to_its_limit():
    result = solve_beside_west_wall()

    assert result.radii_m[-1] <= 0.8 + 1e-9


def test_filming_speed_never_exceeds_the_pan_rule_or_the_cap():
    result = solve_beside_west_wall()
    distances = numpy.linalg.norm(result.points - SUBJECT_CENTER, axis=1)

    assert (result.speed_caps_mps - numpy.minimum(0.25 * distances, 0.45)).max() <= 1e-9


def test_an_obstacle_ring_around_the_subject_reports_no_feasible_arc():
    bearings = numpy.radians(numpy.arange(0.0, 360.0, 2.0))
    ring = numpy.stack(
        [0.6 * numpy.cos(bearings), 0.6 * numpy.sin(bearings), numpy.full_like(bearings, 0.4)],
        axis=1,
    )
    field = build_clearance_field(ring, SUBJECT_CENTER, SETTINGS)

    result = solve_arc_profile(field, SUBJECT_CENTER, anchor_at(0.0), anchor_at(90.0), SETTINGS)

    assert not result.feasible


def test_a_previous_plan_pulls_the_profile_halfway_towards_it():
    previous = solve_arc_profile(
        empty_field(),
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        dataclasses.replace(SETTINGS, desired_distance_m=1.3),
    )

    result = solve_arc_profile(
        empty_field(),
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        SETTINGS,
        previous_profile=previous,
    )

    numpy.testing.assert_allclose(result.radii_m, numpy.full(19, 1.15))


def seen_up_close_field(settings):
    field = empty_field(settings)
    field.add_view(SUBJECT_CENTER, (1.0, 0.0, 0.0), math.radians(100.0), math.radians(60.0), 0.7)
    field.add_view(SUBJECT_CENTER, (0.0, 1.0, 0.0), math.radians(100.0), math.radians(60.0), 0.7)

    return field


def test_unseen_space_pulls_the_arc_into_seen_space():
    settings = dataclasses.replace(SETTINGS, wall_penalty_weight=20.0)

    result = solve_arc_profile(
        seen_up_close_field(settings),
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        settings,
    )

    assert result.radii_m.max() < 1.0


def test_a_fully_known_map_ignores_unseen_space():
    settings = dataclasses.replace(SETTINGS, wall_penalty_weight=20.0)

    result = solve_arc_profile(
        seen_up_close_field(settings),
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        settings,
        map_fully_known=True,
    )

    numpy.testing.assert_allclose(result.radii_m, numpy.full(19, 1.0))


def small_problem():
    unary = numpy.random.default_rng(7).uniform(0.0, 5.0, size=(5, 4))
    unary[1, 0] = numpy.inf
    unary[3, 2] = numpy.inf

    return ProfileProblem(
        radius_values_m=numpy.array([0.8, 0.9, 1.0, 1.1]),
        unary_costs=unary,
        angle_step_rad=math.radians(5.0),
        height_offset_m=0.0,
        settings=SETTINGS,
    )


def every_profile(sample_count, radius_count):
    return numpy.indices((radius_count,) * sample_count).reshape(sample_count, -1).T


def test_dynamic_programming_finds_the_brute_force_optimum():
    problem = small_problem()
    profiles = every_profile(5, 4)

    brute_force_best = profiles[numpy.argmin(profile_costs(problem, profiles))]

    assert numpy.array_equal(solve_profile(problem), brute_force_best)


def test_settings_built_from_config_cap_the_radius_at_the_candidate_range_top():
    settings = ArcProfileSettings.from_constants()

    assert settings.radius_cap_m == WaypointParams.CANDIDATE_RADIUS_RANGE_M[1]


def test_an_obstacle_between_two_samples_closes_an_angle_and_reruns():
    obstacle = SUBJECT_CENTER + 1.499 * numpy.array(
        [math.cos(math.radians(47.5)), math.sin(math.radians(47.5)), 0.0],
    )
    field = build_clearance_field(obstacle[None, :], SUBJECT_CENTER, SETTINGS)

    result = solve_arc_profile(
        field,
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        SETTINGS,
        map_fully_known=True,
    )

    assert result.dense_check_reruns == 1


def test_the_rerun_arc_keeps_the_obstacle_floor():
    obstacle = SUBJECT_CENTER + 1.499 * numpy.array(
        [math.cos(math.radians(47.5)), math.sin(math.radians(47.5)), 0.0],
    )
    field = build_clearance_field(obstacle[None, :], SUBJECT_CENTER, SETTINGS)

    result = solve_arc_profile(
        field,
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        SETTINGS,
        map_fully_known=True,
    )

    assert field.distance_to_obstacle(flown_path(result.points)).min() >= 0.5


def flown_path(points, pieces_per_segment=100):
    """The straight segments between consecutive points, sampled finely."""

    fractions = numpy.linspace(0.0, 1.0, pieces_per_segment + 1)

    segments = numpy.diff(points, axis=0)[:, None, :] * fractions[:, None]

    return (points[:-1, None, :] + segments).reshape(-1, 3)


SPARSE_HUGGING_SETTINGS = dataclasses.replace(
    SETTINGS,
    desired_distance_m=0.5,
    waypoint_spacing_m=1.0,
    wall_penalty_weight=0.0,
)


def test_a_segment_between_sparse_points_keeps_the_obstacle_floor_the_curve_keeps():
    below_the_chord = SUBJECT_CENTER + numpy.array(
        [0.354 * math.cos(math.radians(45.0)), 0.354 * math.sin(math.radians(45.0)), -0.49],
    )
    field = build_clearance_field(
        below_the_chord[None, :],
        SUBJECT_CENTER,
        SPARSE_HUGGING_SETTINGS,
    )

    result = solve_arc_profile(
        field,
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        SPARSE_HUGGING_SETTINGS,
        map_fully_known=True,
    )

    assert field.distance_to_obstacle(flown_path(result.points)).min() >= 0.5


def test_a_segment_between_sparse_points_keeps_the_subject_floor_the_curve_keeps():
    settings = dataclasses.replace(SPARSE_HUGGING_SETTINGS, subject_clearance_m=0.28)

    result = solve_arc_profile(
        empty_field(settings),
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        settings,
        map_fully_known=True,
    )
    path = flown_path(result.points) - SUBJECT_CENTER

    assert numpy.hypot(path[:, 0], path[:, 1]).min() - 0.2 >= 0.28


def test_points_refined_for_the_floor_stay_evenly_spaced():
    settings = dataclasses.replace(SPARSE_HUGGING_SETTINGS, subject_clearance_m=0.28)

    result = solve_arc_profile(
        empty_field(settings),
        SUBJECT_CENTER,
        anchor_at(0.0),
        anchor_at(90.0),
        settings,
        map_fully_known=True,
    )
    gaps = numpy.linalg.norm(numpy.diff(result.points, axis=0), axis=1)

    numpy.testing.assert_allclose(gaps, numpy.full(len(gaps), gaps[0]), rtol=1e-3)
