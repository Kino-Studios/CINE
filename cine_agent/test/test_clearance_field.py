"""The clearance field answers how far a point is from walls and whether the camera has seen it."""

import math

import numpy
import pytest
from cine_agent.waypoint_automation.pathing.clearance_field import ClearanceField

SUBJECT_CENTER = numpy.array([0.0, 0.0, 0.5])
SPACING_M = 0.05


def box_points(min_corner, max_corner):
    axes = [
        numpy.arange(low, high + SPACING_M / 2, SPACING_M)
        for low, high in zip(min_corner, max_corner)
    ]
    grid = numpy.meshgrid(*axes, indexing='ij')

    return numpy.stack([axis.ravel() for axis in grid], axis=1)


def wall_in_front_of_camera():
    return box_points((2.0, -2.0, -2.0), (2.2, 2.0, 2.0))


def field_with_wall(wall):
    return ClearanceField(wall, numpy.array([-10.0, 0.0, 0.0]), subject_radius_m=0.3)


def test_distance_to_a_box_is_the_gap_to_its_nearest_face():
    box = box_points((2.0, -1.0, -1.0), (3.0, 1.0, 1.0))
    field = ClearanceField(box, numpy.array([-10.0, 0.0, 0.0]), subject_radius_m=0.3)

    distance_m = field.distance_to_obstacle(numpy.array([[1.0, 0.0, 0.0]]))

    assert distance_m[0] == pytest.approx(1.0, abs=1e-6)


def test_distance_is_computed_for_every_query_point_at_once():
    box = box_points((2.0, -1.0, -1.0), (3.0, 1.0, 1.0))
    field = ClearanceField(box, numpy.array([-10.0, 0.0, 0.0]), subject_radius_m=0.3)
    queries = numpy.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])

    distance_m = field.distance_to_obstacle(queries)

    assert distance_m.tolist() == pytest.approx([1.0, 2.0, 0.5], abs=1e-6)


def test_distance_accepts_a_single_point():
    box = box_points((2.0, -1.0, -1.0), (3.0, 1.0, 1.0))
    field = ClearanceField(box, numpy.array([-10.0, 0.0, 0.0]), subject_radius_m=0.3)

    distance_m = field.distance_to_obstacle(numpy.array([1.0, 0.0, 0.0]))

    assert distance_m == pytest.approx(1.0, abs=1e-6)


def test_distance_to_a_far_lone_obstacle_is_exact():
    field = ClearanceField(
        numpy.array([[40.0, 0.0, 0.0]]),
        numpy.array([-10.0, 0.0, 0.0]),
        subject_radius_m=0.3,
    )

    distance_m = field.distance_to_obstacle(numpy.array([[0.0, 0.0, 0.0]]))

    assert distance_m[0] == pytest.approx(40.0)


def test_nearest_obstacle_is_found_when_a_farther_one_shares_the_query_cell_neighbourhood():
    obstacles = numpy.array([[0.9, 0.1, 0.1], [-0.55, 0.1, 0.1]])
    field = ClearanceField(obstacles, numpy.array([-10.0, 0.0, 0.0]), subject_radius_m=0.3)

    distance_m = field.distance_to_obstacle(numpy.array([[0.1, 0.1, 0.1]]))

    assert distance_m[0] == pytest.approx(0.65)


def test_distance_matches_brute_force_on_a_random_cloud_near_and_far():
    generator = numpy.random.default_rng(7)
    cloud = generator.uniform([-6.0, -6.0, 0.0], [6.0, 6.0, 3.0], size=(3000, 3))
    queries = generator.uniform([-8.0, -8.0, -1.0], [8.0, 8.0, 4.0], size=(200, 3))
    field = ClearanceField(cloud, numpy.array([-50.0, 0.0, 0.0]), subject_radius_m=0.3)
    expected_m = numpy.linalg.norm(queries[:, None, :] - cloud[None, :, :], axis=2).min(axis=1)

    distance_m = field.distance_to_obstacle(queries)

    assert distance_m.tolist() == pytest.approx(expected_m.tolist(), abs=1e-9)


def test_non_finite_obstacle_points_do_not_change_distances():
    wall = box_points((2.0, -1.0, -1.0), (3.0, 1.0, 1.0))
    broken = numpy.array([[numpy.nan, 0.0, 0.0], [numpy.inf, 0.0, 0.0], [0.0, -numpy.inf, 1.0]])
    field = ClearanceField(
        numpy.vstack([broken, wall]),
        numpy.array([-10.0, 0.0, 0.0]),
        subject_radius_m=0.3,
    )

    distance_m = field.distance_to_obstacle(numpy.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))

    assert distance_m.tolist() == pytest.approx([3.0, 1.0], abs=1e-6)


def test_distance_is_infinite_without_obstacles():
    field = ClearanceField(numpy.empty((0, 3)), SUBJECT_CENTER, subject_radius_m=0.3)

    distance_m = field.distance_to_obstacle(numpy.array([[1.0, 0.0, 0.0]]))

    assert math.isinf(distance_m[0])


def test_points_on_the_subject_are_not_obstacles():
    subject_surface = numpy.array([[0.45, 0.0, 0.5], [0.0, -0.45, 0.9]])
    wall = box_points((3.0, -1.0, -1.0), (3.2, 1.0, 1.0))
    field = ClearanceField(
        numpy.vstack([subject_surface, wall]),
        SUBJECT_CENTER,
        subject_radius_m=0.3,
    )

    distance_m = field.distance_to_obstacle(SUBJECT_CENTER[None, :])

    assert distance_m[0] == pytest.approx(3.0, abs=1e-6)


def test_obstacle_just_outside_the_subject_margin_is_kept():
    near_wall = numpy.array([[0.6, 0.0, 0.5]])
    field = ClearanceField(near_wall, SUBJECT_CENTER, subject_radius_m=0.3)

    distance_m = field.distance_to_obstacle(SUBJECT_CENTER[None, :])

    assert distance_m[0] == pytest.approx(0.6)


def test_ceiling_above_the_subject_stays_an_obstacle_when_height_is_given():
    ceiling = numpy.array([[0.0, 0.0, 2.9]])
    field = ClearanceField(
        ceiling,
        SUBJECT_CENTER,
        subject_radius_m=0.3,
        subject_height_m=1.8,
    )

    distance_m = field.distance_to_obstacle(SUBJECT_CENTER[None, :])

    assert distance_m[0] == pytest.approx(2.4)


def test_space_in_front_of_a_wall_is_seen():
    field = field_with_wall(wall_in_front_of_camera())

    field.add_view(numpy.zeros(3), numpy.array([1.0, 0.0, 0.0]), 1.0, 1.0, 6.0)

    assert field.is_seen(numpy.array([[1.0, 0.0, 0.0]]))[0]


def test_space_behind_a_wall_is_unseen():
    field = field_with_wall(wall_in_front_of_camera())

    field.add_view(numpy.zeros(3), numpy.array([1.0, 0.0, 0.0]), 1.0, 1.0, 6.0)

    assert not field.is_seen(numpy.array([[3.0, 0.0, 0.0]]))[0]


def test_space_beyond_the_camera_range_is_unseen():
    field = ClearanceField(numpy.empty((0, 3)), SUBJECT_CENTER, subject_radius_m=0.3)

    field.add_view(numpy.zeros(3), numpy.array([1.0, 0.0, 0.0]), 1.0, 1.0, 3.0)

    assert not field.is_seen(numpy.array([[4.0, 0.0, 0.0]]))[0]


def test_space_outside_the_field_of_view_is_unseen():
    field = ClearanceField(numpy.empty((0, 3)), SUBJECT_CENTER, subject_radius_m=0.3)

    field.add_view(numpy.zeros(3), numpy.array([1.0, 0.0, 0.0]), 1.0, 1.0, 6.0)

    assert not field.is_seen(numpy.array([[-1.0, 0.0, 0.0]]))[0]


def test_nothing_is_seen_before_any_view_is_added():
    field = ClearanceField(numpy.empty((0, 3)), SUBJECT_CENTER, subject_radius_m=0.3)

    assert not field.is_seen(numpy.array([[1.0, 0.0, 0.0]]))[0]


def test_a_second_view_adds_the_space_it_sees():
    field = ClearanceField(numpy.empty((0, 3)), SUBJECT_CENTER, subject_radius_m=0.3)
    field.add_view(numpy.zeros(3), numpy.array([1.0, 0.0, 0.0]), 1.0, 1.0, 3.0)

    field.add_view(numpy.zeros(3), numpy.array([-1.0, 0.0, 0.0]), 1.0, 1.0, 3.0)

    assert field.is_seen(numpy.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])).tolist() == [True, True]
