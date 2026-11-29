"""The ROS-free pieces that feed the room-shaped arc solver inside the waypoint generator.

They parse ego-planner's occupancy cloud, turn the flight bounds into obstacle walls, keep
the camera views that mark space as seen, and decide which part of a flown arc a re-plan
may no longer change (the committed horizon).
"""

import dataclasses
import math
from types import SimpleNamespace

import numpy
import pytest
from cine_agent.waypoint_automation.pathing.arc_profile_solver import (
    ArcProfileSettings,
    solve_arc_profile,
)
from cine_agent.waypoint_automation.pathing.clearance_field import ClearanceField
from cine_agent.waypoint_automation.pathing.room_arc_planning import (
    OccupancyMemory,
    PlannedArc,
    RoomArcRosSettings,
    ViewHistory,
    arcs_differ,
    build_planning_field,
    committed_index,
    exit_at_elevation,
    flight_box_wall_points,
    path_is_clear,
    point_cloud_xyz,
    speed_cap_rows,
    splice_arc,
    thin_to_goal_spacing,
    truncate_arc,
)
from cine_config.constants import CinematicConstraints

FLOAT32 = 7
SUBJECT = (0.0, 0.0, 1.0)
SETTINGS = ArcProfileSettings.from_constants()
ROS_SETTINGS = RoomArcRosSettings.from_constants()
STRAIGHT_ARC = PlannedArc(
    points=((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0), (3.0, 0.0, 1.0), (4.0, 0.0, 1.0)),
    speed_caps_mps=(0.5, 0.5, 0.5, 0.5, 0.5),
    profile=None,
)


def _cloud_message(rows, point_step=16):
    padded_record = numpy.dtype(
        {
            'names': ['x', 'y', 'z'],
            'formats': ['<f4'] * 3,
            'offsets': [0, 4, 8],
            'itemsize': point_step,
        },
    )
    packed = numpy.zeros(len(rows), dtype=padded_record)

    for axis_name, column in zip('xyz', numpy.asarray(rows, dtype=float).reshape(-1, 3).T):
        packed[axis_name] = column

    return SimpleNamespace(
        fields=[
            SimpleNamespace(name=name, offset=offset, datatype=FLOAT32, count=1)
            for name, offset in (('x', 0), ('y', 4), ('z', 8))
        ],
        point_step=point_step,
        width=len(rows),
        height=1,
        is_bigendian=False,
        data=packed.tobytes(),
    )


def _solved_arc(entry, exit_anchor, settings=SETTINGS):
    field = build_planning_field(numpy.empty((0, 3)), SUBJECT, settings, 0.0, [], ROS_SETTINGS)
    profile = solve_arc_profile(field, SUBJECT, entry, exit_anchor, settings)

    return PlannedArc(
        points=tuple(tuple(float(value) for value in point) for point in profile.points),
        speed_caps_mps=tuple(float(cap) for cap in profile.speed_caps_mps),
        profile=profile,
    )


def test_cloud_parser_reads_each_point_at_its_field_offsets():
    message = _cloud_message([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])

    assert point_cloud_xyz(message).tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


def test_cloud_parser_drops_points_with_non_finite_coordinates():
    message = _cloud_message([(1.0, 2.0, 3.0), (float('nan'), 5.0, 6.0)])

    assert point_cloud_xyz(message).tolist() == [[1.0, 2.0, 3.0]]


def test_empty_cloud_parses_to_no_points():
    assert point_cloud_xyz(_cloud_message([])).shape == (0, 3)


def test_flight_box_walls_let_a_point_on_the_face_keep_the_obstacle_floor():
    walls = flight_box_wall_points((-1.0, -1.0, 0.0), (1.0, 1.0, 3.0), SUBJECT, 0.5, 3.4)
    field = ClearanceField(walls, SUBJECT, 0.0, subject_margin_m=0.0)

    assert field.distance_to_obstacle((1.0, 0.0, 1.0)) >= 0.5 - 1e-9


def test_flight_box_walls_block_a_point_just_outside_a_face():
    walls = flight_box_wall_points((-1.0, -1.0, 0.0), (1.0, 1.0, 3.0), SUBJECT, 0.5, 3.4)
    field = ClearanceField(walls, SUBJECT, 0.0, subject_margin_m=0.0)

    assert field.distance_to_obstacle((1.05, 0.0, 1.0)) < 0.5


def test_flight_box_without_a_ceiling_leaves_the_space_above_open():
    walls = flight_box_wall_points((-3.0, -3.0, 0.0), (3.0, 3.0, math.inf), SUBJECT, 0.5, 3.4)
    field = ClearanceField(walls, SUBJECT, 0.0, subject_margin_m=0.0)

    assert field.distance_to_obstacle((0.0, 0.0, 4.3)) > 0.5


def test_view_history_skips_poses_closer_than_the_spacing():
    history = ViewHistory(spacing_m=0.5)
    history.record((0.0, 0.0, 1.0), 0.0)
    history.record((0.3, 0.0, 1.0), 0.0)
    history.record((0.6, 0.0, 1.0), 0.0)

    views = history.views_near(SUBJECT, reach_m=10.0, max_views=10)

    assert [view.position for view in views] == [(0.6, 0.0, 1.0), (0.0, 0.0, 1.0)]


def test_view_history_returns_only_the_most_recent_views_within_reach():
    history = ViewHistory(spacing_m=0.5)

    for x_position in (-9.0, 1.0, 2.0, 3.0):
        history.record((x_position, 0.0, 1.0), 0.0)

    views = history.views_near(SUBJECT, reach_m=5.0, max_views=2)

    assert [view.position[0] for view in views] == [3.0, 2.0]


def test_view_faces_the_drone_heading_and_stays_level():
    history = ViewHistory(spacing_m=0.5)
    history.record((0.0, 0.0, 1.0), math.pi / 2.0)

    (view,) = history.views_near(SUBJECT, reach_m=5.0, max_views=1)

    assert view.forward == pytest.approx((0.0, 1.0, 0.0))


def test_planning_field_drops_the_subjects_own_inflated_voxels():
    inflated_subject_surface = [
        (0.7 * math.cos(angle), 0.7 * math.sin(angle), 0.5)
        for angle in numpy.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    ]

    field = build_planning_field(
        inflated_subject_surface,
        SUBJECT,
        SETTINGS,
        0.25,
        [],
        ROS_SETTINGS,
    )

    assert field.distance_to_obstacle((1.5, 0.0, 1.0)) == math.inf


def test_planning_field_marks_space_in_front_of_a_recorded_view_seen():
    history = ViewHistory(spacing_m=0.5)
    history.record((-3.0, 0.0, 1.0), 0.0)
    views = history.views_near(SUBJECT, reach_m=10.0, max_views=1)

    field = build_planning_field(numpy.empty((0, 3)), SUBJECT, SETTINGS, 0.25, views, ROS_SETTINGS)

    assert field.is_seen([(-1.5, 0.0, 1.0), (-1.5, 0.0, 6.0)]).tolist() == [True, False]


def test_drone_on_the_arc_commits_the_next_point_even_past_the_horizon():
    commit = committed_index(
        STRAIGHT_ARC,
        (0.5, 0.0, 1.0),
        horizon_s=0.1,
        on_arc=True,
        approach_speed_mps=0.5,
    )

    assert commit == 1


def test_drone_on_the_arc_commits_every_point_reached_within_the_horizon():
    commit = committed_index(
        STRAIGHT_ARC,
        (0.5, 0.0, 1.0),
        horizon_s=3.0,
        on_arc=True,
        approach_speed_mps=0.5,
    )

    assert commit == 2


def test_drone_far_before_the_arc_commits_nothing():
    commit = committed_index(
        STRAIGHT_ARC,
        (-5.0, 0.0, 1.0),
        horizon_s=3.0,
        on_arc=False,
        approach_speed_mps=0.5,
    )

    assert commit is None


def test_drone_near_the_arc_entry_commits_from_the_entry_point():
    commit = committed_index(
        STRAIGHT_ARC,
        (-0.5, 0.0, 1.0),
        horizon_s=3.0,
        on_arc=False,
        approach_speed_mps=0.5,
    )

    assert commit == 1


def test_lead_time_before_the_arc_counts_at_the_approach_speed_not_the_filming_cap():
    commit = committed_index(
        STRAIGHT_ARC,
        (-2.0, 0.0, 1.0),
        horizon_s=3.0,
        on_arc=False,
        approach_speed_mps=2.0,
    )

    assert commit == 1


def test_approach_speed_is_the_cruise_speed_ego_planner_is_launched_with():
    assert ROS_SETTINGS.approach_speed_mps == CinematicConstraints().DEFAULT_MAX_VELOCITY_MPS


def test_path_whose_segment_passes_inside_the_obstacle_floor_is_not_clear():
    field = ClearanceField([(0.0, 0.3, 1.0)], (10.0, 10.0, 1.0), subject_radius_m=0.2)

    assert not path_is_clear(field, [(-1.0, 0.0, 1.0), (1.0, 0.0, 1.0)], 0.5, 0.05)


def test_path_keeping_the_obstacle_floor_along_its_segments_is_clear():
    field = ClearanceField([(0.0, 0.6, 1.0)], (10.0, 10.0, 1.0), subject_radius_m=0.2)

    assert path_is_clear(field, [(-1.0, 0.0, 1.0), (1.0, 0.0, 1.0)], 0.5, 0.05)


def test_splice_keeps_the_committed_points_and_continues_with_the_new_tail():
    flown = _solved_arc((-2.0, 0.0, 1.0), (0.0, 2.0, 1.0))
    tail = _solved_arc(flown.points[1], (0.0, 2.0, 1.0)).profile

    spliced = splice_arc(flown, 1, tail, SUBJECT, SETTINGS.angle_step_rad, minimum_spacing_m=0.0)

    assert spliced.points[:2] == flown.points[:2]
    assert spliced.points[2:] == tuple(
        tuple(float(value) for value in point) for point in tail.points[1:]
    )


def test_splice_thins_a_dense_tail_to_the_goal_spacing():
    flown = _solved_arc((-2.0, 0.0, 1.0), (0.0, 2.0, 1.0))
    dense_settings = dataclasses.replace(SETTINGS, waypoint_spacing_m=0.1)
    tail = _solved_arc(flown.points[1], (0.0, 2.0, 1.0), dense_settings).profile

    spliced = splice_arc(flown, 1, tail, SUBJECT, SETTINGS.angle_step_rad, minimum_spacing_m=0.5)

    assert len(spliced.points) < 2 + len(tail.points) - 1


def test_splice_is_refused_when_the_new_tail_starts_away_from_the_commit_point():
    flown = _solved_arc((-2.0, 0.0, 1.0), (0.0, 2.0, 1.0))
    elsewhere = _solved_arc((2.0, 0.0, 1.0), (0.0, -2.0, 1.0)).profile

    spliced = splice_arc(
        flown,
        1,
        elsewhere,
        SUBJECT,
        SETTINGS.angle_step_rad,
        minimum_spacing_m=0.5,
    )

    assert spliced is None


def test_truncated_arc_ends_at_the_last_committed_point():
    truncated = truncate_arc(STRAIGHT_ARC, 2)

    assert truncated.points == STRAIGHT_ARC.points[:3]
    assert truncated.speed_caps_mps == STRAIGHT_ARC.speed_caps_mps[:3]


def test_arc_cannot_be_truncated_to_a_single_point():
    assert truncate_arc(STRAIGHT_ARC, 0) is None


def test_arcs_with_one_point_moved_past_the_tolerance_differ():
    moved = STRAIGHT_ARC.points[:4] + ((4.0, 0.2, 1.0),)

    assert arcs_differ(STRAIGHT_ARC.points, moved, tolerance_m=0.05)


def test_arcs_with_points_moved_within_the_tolerance_do_not_differ():
    moved = STRAIGHT_ARC.points[:4] + ((4.0, 0.01, 1.0),)

    assert not arcs_differ(STRAIGHT_ARC.points, moved, tolerance_m=0.05)


def test_exit_anchor_is_lifted_to_the_reference_points_elevation_angle():
    exit_anchor = exit_at_elevation((0.0, 4.0, 1.0), SUBJECT, (2.0, 0.0, 3.0))

    assert exit_anchor == pytest.approx((0.0, 4.0, 5.0))


def test_speed_cap_rows_hold_each_point_followed_by_its_cap():
    arc = PlannedArc(
        points=((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
        speed_caps_mps=(0.3, 0.4),
        profile=None,
    )

    assert speed_cap_rows(arc) == pytest.approx([1.0, 2.0, 3.0, 0.3, 4.0, 5.0, 6.0, 0.4])


def test_occupancy_memory_keeps_voxels_from_clouds_covering_other_places():
    memory = OccupancyMemory()
    memory.update(numpy.array([(0.05, 0.05, 1.05)]))
    memory.update(numpy.array([(3.05, 0.05, 1.05)]))

    assert sorted(memory.points().tolist()) == [[0.05, 0.05, 1.05], [3.05, 0.05, 1.05]]


def test_occupancy_memory_forgets_a_voxel_the_newer_cloud_covers_and_leaves_out():
    memory = OccupancyMemory()
    memory.update(numpy.array([(1.05, 0.05, 1.05)]))
    memory.update(numpy.array([(0.05, 0.05, 1.05), (2.05, 0.05, 1.05)]))

    assert sorted(memory.points().tolist()) == [[0.05, 0.05, 1.05], [2.05, 0.05, 1.05]]


def test_occupancy_memory_ignores_an_empty_cloud():
    memory = OccupancyMemory()
    memory.update(numpy.array([(1.05, 0.05, 1.05)]))
    memory.update(numpy.empty((0, 3)))

    assert memory.points().tolist() == [[1.05, 0.05, 1.05]]


def _points_along_x(last_x_m, step_m=0.25):
    x_positions = numpy.arange(0.0, last_x_m + 1e-9, step_m)

    return [(float(x_position), 0.0, 1.0) for x_position in x_positions]


def test_dense_arc_points_are_thinned_to_the_goal_spacing():
    points = _points_along_x(3.0)

    thinned_points, _ = thin_to_goal_spacing(points, [0.5] * len(points), 1.0)

    assert [point[0] for point in thinned_points] == [0.0, 1.0, 2.0, 3.0]


def test_thinned_point_keeps_the_lowest_cap_of_the_dropped_points_beside_it():
    points = _points_along_x(3.0)
    caps = [0.5] * 5 + [0.1] + [0.5] * 7

    _, thinned_caps = thin_to_goal_spacing(points, caps, 1.0)

    assert thinned_caps == (0.5, 0.1, 0.1, 0.5)


def test_point_closer_than_half_the_goal_spacing_to_the_last_is_dropped():
    points = _points_along_x(2.25)

    thinned_points, _ = thin_to_goal_spacing(points, [0.5] * len(points), 1.0)

    assert [point[0] for point in thinned_points] == [0.0, 1.0, 2.25]
