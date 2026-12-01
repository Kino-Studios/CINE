"""The smooth reference path through the route, and the carrot goal that moves along it.

The path is a centripetal Catmull-Rom spline through every route waypoint, resampled by arc
length; the carrot sits a lookahead ahead of the drone's progress along it.
"""

import math

import numpy
import pytest
from cine_agent.waypoint_automation.pathing.smooth_reference import (
    build_smooth_reference_path,
    carrot_arc_length,
    carrot_due,
    point_at_arc_length,
    project_progress,
)
from cine_config.constants import WaypointParams

SPACING_M = 0.05
MISSION = [(0.0, 0.0, 1.0), (2.0, 0.5, 1.2), (3.0, 2.5, 1.5), (1.5, 4.0, 1.3), (0.0, 3.0, 1.0)]
# Out along y = 0 and back along y = 0.2: the two legs are closer than the drone's lookahead.
HAIRPIN = [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.1, 0.1, 1.0), (1.0, 0.2, 1.0), (0.0, 0.2, 1.0)]
ARC_RADIUS_M = 1.5
DOCUMENTED_CHORD_ERROR_M = 0.055


def _distance_to_polyline(point, polyline):
    best = math.inf

    for start, end in zip(polyline[:-1], polyline[1:]):
        direction = end - start
        length_squared = float(direction @ direction)
        along = 0.0

        if length_squared > 0.0:
            along = float((point - start) @ direction) / length_squared

        closest = start + min(1.0, max(0.0, along)) * direction
        best = min(best, float(numpy.linalg.norm(point - closest)))

    return best


def _sharpest_turn_degrees(points):
    steps = numpy.diff(points, axis=0)
    unit_steps = steps / numpy.linalg.norm(steps, axis=1, keepdims=True)
    cosines = numpy.clip(numpy.sum(unit_steps[:-1] * unit_steps[1:], axis=1), -1.0, 1.0)

    return float(numpy.degrees(numpy.arccos(cosines)).max())


def _segments_cross(first_start, first_end, second_start, second_end):
    def side(origin, towards, point):
        return (towards[0] - origin[0]) * (point[1] - origin[1]) - (towards[1] - origin[1]) * (
            point[0] - origin[0]
        )

    return (
        side(first_start, first_end, second_start) * side(first_start, first_end, second_end) < 0
        and side(second_start, second_end, first_start) * side(second_start, second_end, first_end)
        < 0
    )


def _self_crossings(points):
    flat = points[:, :2]

    return sum(
        _segments_cross(flat[first], flat[first + 1], flat[second], flat[second + 1])
        for first in range(len(flat) - 1)
        for second in range(first + 2, len(flat) - 1)
    )


def _arc_waypoints(radius_m, count, sweep_rad):
    return [
        (radius_m * math.cos(angle), radius_m * math.sin(angle), 1.5)
        for angle in numpy.linspace(0.0, sweep_rad, count)
    ]


def _chord_error_m(path, start_arc_length_m, end_arc_length_m):
    start = numpy.asarray(point_at_arc_length(path, start_arc_length_m))
    end = numpy.asarray(point_at_arc_length(path, end_arc_length_m))
    inside = (path.arc_lengths_m >= start_arc_length_m) & (path.arc_lengths_m <= end_arc_length_m)

    return max(
        _distance_to_polyline(point, numpy.array([start, end])) for point in path.points[inside]
    )


def _distance_to_path(path, position):
    return _distance_to_polyline(numpy.asarray(position), path.points)


def test_spline_passes_through_every_waypoint():
    path = build_smooth_reference_path(MISSION, SPACING_M)

    assert [tuple(path.points[index]) for index in path.waypoint_point_indices] == pytest.approx(
        MISSION,
    )


def test_each_waypoint_arc_length_locates_that_waypoint_on_the_path():
    path = build_smooth_reference_path(MISSION, SPACING_M)

    assert [
        point_at_arc_length(path, arc_length) for arc_length in path.waypoint_arc_lengths_m
    ] == pytest.approx(MISSION)


def test_hairpin_spline_has_no_cusp():
    path = build_smooth_reference_path(HAIRPIN, SPACING_M / 5.0)

    assert _sharpest_turn_degrees(path.points) < 30.0


def test_hairpin_spline_never_crosses_itself():
    path = build_smooth_reference_path(HAIRPIN, SPACING_M / 5.0)

    assert _self_crossings(path.points) == 0


def test_resampled_points_are_spaced_about_the_requested_step():
    path = build_smooth_reference_path(MISSION, SPACING_M)

    steps = numpy.linalg.norm(numpy.diff(path.points, axis=0), axis=1)
    assert steps.min() > 0.8 * SPACING_M
    assert steps.max() < 1.2 * SPACING_M


def test_repeated_waypoint_is_skipped_and_keeps_the_arc_length_of_the_first():
    path = build_smooth_reference_path([(0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (2.0, 0.0, 1.0)])

    assert path.waypoint_arc_lengths_m == pytest.approx((0.0, 0.0, 2.0))


def test_two_waypoint_mission_is_a_straight_resampled_path():
    path = build_smooth_reference_path([(0.0, 0.0, 1.0), (2.0, 0.0, 1.0)], SPACING_M)

    assert path.length_m == pytest.approx(2.0)
    assert numpy.abs(path.points[:, 1]).max() == pytest.approx(0.0)
    assert len(path.points) == 41


def test_progress_follows_the_drone_forward_along_the_path():
    path = build_smooth_reference_path([(0.0, 0.0, 1.0), (4.0, 0.0, 1.0)], SPACING_M)

    assert project_progress(path, (1.2, 0.1, 1.0), 1.0, 0.6) == pytest.approx(1.2)


def test_progress_never_moves_back_when_the_drone_drifts_back():
    path = build_smooth_reference_path([(0.0, 0.0, 1.0), (4.0, 0.0, 1.0)], SPACING_M)

    assert project_progress(path, (0.5, 0.0, 1.0), 1.0, 0.6) == pytest.approx(1.0)


def test_progress_never_jumps_ahead_past_its_search_window():
    path = build_smooth_reference_path([(0.0, 0.0, 1.0), (4.0, 0.0, 1.0)], SPACING_M)

    assert project_progress(path, (3.0, 0.0, 1.0), 1.0, 0.6) == pytest.approx(1.6)


def test_progress_stays_at_the_end_once_the_search_starts_there():
    path = build_smooth_reference_path([(0.0, 0.0, 1.0), (4.0, 0.0, 1.0)], SPACING_M)

    assert project_progress(path, (4.0, 0.0, 1.0), 4.0, 0.6) == pytest.approx(4.0)


def test_progress_never_jumps_across_a_hairpin_to_the_return_leg():
    path = build_smooth_reference_path(HAIRPIN, SPACING_M)
    # Nearer the return leg (y = 0.2) than the outbound leg the drone is flying.
    drone = (0.5, 0.13, 1.0)

    assert project_progress(path, drone, 0.45, 0.6) == pytest.approx(0.5, abs=0.06)


def test_carrot_sits_a_lookahead_ahead_of_the_drone():
    assert carrot_arc_length(10.0, 2.0, 0.8, 5.0) == pytest.approx(2.8)


def test_carrot_stops_at_the_path_end():
    assert carrot_arc_length(10.0, 9.5, 0.8, 10.0) == pytest.approx(10.0)


def test_carrot_never_runs_more_than_a_lookahead_past_the_next_unreached_waypoint():
    assert carrot_arc_length(10.0, 4.0, 0.8, 3.5) == pytest.approx(4.3)


def test_first_carrot_is_always_published():
    assert carrot_due(0.8, None, 0.0, 0.3, 0.45)


def test_carrot_is_not_republished_before_it_advances_a_step():
    assert not carrot_due(1.09, 0.8, 0.29, 0.3, 0.45)


def test_carrot_is_republished_once_it_advances_a_step():
    assert carrot_due(1.1, 0.8, 0.3, 0.3, 0.45)


def test_short_carrot_move_is_published_when_the_drone_nears_the_published_goal():
    # A carrot held back by a waypoint creeps forward; the planner must not idle on the old one.
    assert carrot_due(0.9, 0.8, 0.4, 0.3, 0.45)


def test_carrot_that_has_not_moved_is_not_republished_even_near_the_drone():
    assert not carrot_due(0.8, 0.8, 0.7, 0.3, 0.45)


def test_carrot_lookahead_cuts_a_one_and_a_half_metre_arc_by_at_most_the_documented_bound():
    path = build_smooth_reference_path(_arc_waypoints(ARC_RADIUS_M, 12, math.pi / 2.0), SPACING_M)
    lookahead_m = float(WaypointParams.CARROT_LOOKAHEAD_M)

    assert _chord_error_m(path, 0.5, 0.5 + lookahead_m) <= DOCUMENTED_CHORD_ERROR_M


def test_documented_chord_bound_is_the_configured_one():
    assert float(WaypointParams.CARROT_MAX_CHORD_ERROR_M) == DOCUMENTED_CHORD_ERROR_M


def test_points_between_samples_lie_on_the_path():
    path = build_smooth_reference_path(MISSION, SPACING_M)

    assert _distance_to_path(path, point_at_arc_length(path, 1.234)) < 1e-9
