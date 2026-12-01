import math

import numpy as np
import pytest
from cine_agent.setpoint_adjustment.clearance_guard import (
    VOXEL_HALF_DIAGONAL_FACTOR,
    CandidateSpline,
    OccupancyIndex,
    certified_clearance,
    choose_spline,
    start_position,
)

VOXEL_SIZE_M = 0.1
VOXEL_HALF_DIAGONAL_M = VOXEL_HALF_DIAGONAL_FACTOR * VOXEL_SIZE_M
REQUIRED_CLEARANCE_M = 0.35
FINE_SAMPLE_STEP_M = 0.02

# Six control points, degree 3, uniform knots 1 s apart: the curve runs from x = 1 to x = 4.
LINE_KNOTS = np.arange(10, dtype=float) - 3.0
STRAIGHT_LINE = np.array([[x, 0.0, 1.0] for x in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)])
LINE_SHIFTED_ONE_METRE = np.array([[x, 1.0, 1.0] for x in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)])
LINE_SHIFTED_TWO_METRES = np.array([[x, 2.0, 1.0] for x in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)])
HOLD_POSITION = np.array([0.0, -3.0, 1.0])


def _occupancy(*voxel_centres):
    return OccupancyIndex(np.array(voxel_centres, dtype=float), VOXEL_SIZE_M)


def _candidate(control_points):
    return CandidateSpline(control_points=control_points, knots=LINE_KNOTS, degree=3)


def _choose(adjusted, planner, occupancy):
    return choose_spline(
        adjusted=_candidate(adjusted),
        planner=_candidate(planner),
        hold_position=HOLD_POSITION,
        occupancy=occupancy,
        required_clearance_m=REQUIRED_CLEARANCE_M,
        shrink_fractions=(0.5,),
        sample_step_m=FINE_SAMPLE_STEP_M,
    )


def test_a_spline_far_from_every_voxel_is_certified_near_its_true_clearance():
    occupancy = _occupancy([2.5, 3.0, 1.0])

    clearance = certified_clearance(_candidate(STRAIGHT_LINE), occupancy, FINE_SAMPLE_STEP_M)

    assert 3.0 - VOXEL_HALF_DIAGONAL_M - FINE_SAMPLE_STEP_M <= clearance <= 3.0


def test_a_spline_through_a_voxel_has_negative_clearance():
    occupancy = _occupancy([2.5, 0.0, 1.0])

    clearance = certified_clearance(_candidate(STRAIGHT_LINE), occupancy, FINE_SAMPLE_STEP_M)

    assert clearance < 0.0


def test_an_obstacle_between_coarse_samples_is_never_reported_clearer_than_it_is():
    # The voxel's near face is 0.25 m from the line, halfway between samples 1 m apart.
    occupancy = _occupancy([1.5, 0.3, 1.0])

    clearance = certified_clearance(_candidate(STRAIGHT_LINE), occupancy, sample_step_m=1.0)

    assert clearance <= 0.25


def test_a_drone_just_outside_the_limit_may_fly_straight_away_from_the_obstacle():
    # The curve starts at x = 1 heading +x at 1 m/s; the voxel sits behind it, 1 mm past the limit.
    start_clearance_m = REQUIRED_CLEARANCE_M + 0.001
    occupancy = _occupancy([1.0 - start_clearance_m - VOXEL_HALF_DIAGONAL_M, 0.0, 1.0])

    clearance = certified_clearance(_candidate(STRAIGHT_LINE), occupancy, sample_step_m=0.5)

    assert clearance >= REQUIRED_CLEARANCE_M


def test_an_empty_map_certifies_unlimited_clearance():
    occupancy = OccupancyIndex(np.empty((0, 3)), VOXEL_SIZE_M)

    clearance = certified_clearance(_candidate(STRAIGHT_LINE), occupancy, FINE_SAMPLE_STEP_M)

    assert clearance == math.inf


def test_the_adjusted_spline_flies_when_it_is_clear():
    verdict = _choose(LINE_SHIFTED_ONE_METRE, STRAIGHT_LINE, _occupancy([2.5, 4.0, 1.0]))

    assert verdict.label == 'adjusted'
    assert verdict.spline.control_points == pytest.approx(LINE_SHIFTED_ONE_METRE)


def test_a_colliding_adjustment_is_shrunk_towards_the_planner_spline():
    verdict = _choose(LINE_SHIFTED_TWO_METRES, STRAIGHT_LINE, _occupancy([2.5, 2.0, 1.0]))

    assert verdict.label == 'shrunk_0.5'
    assert verdict.spline.control_points == pytest.approx(LINE_SHIFTED_ONE_METRE)


def test_the_planner_spline_flies_when_every_adjustment_collides():
    verdict = _choose(
        LINE_SHIFTED_TWO_METRES,
        STRAIGHT_LINE,
        _occupancy([2.5, 2.0, 1.0], [2.5, 1.0, 1.0]),
    )

    assert verdict.label == 'planner'
    assert verdict.spline.control_points == pytest.approx(STRAIGHT_LINE)


def test_the_drone_holds_when_no_spline_is_clear():
    verdict = _choose(
        LINE_SHIFTED_TWO_METRES,
        STRAIGHT_LINE,
        _occupancy([2.5, 2.0, 1.0], [2.5, 1.0, 1.0], [2.5, 0.0, 1.0]),
    )

    assert verdict.label == 'hold'
    assert verdict.spline.control_points == pytest.approx(np.tile(HOLD_POSITION, (6, 1)))


def test_the_drone_holds_when_there_is_no_map_to_check_against():
    verdict = _choose(LINE_SHIFTED_ONE_METRE, STRAIGHT_LINE, occupancy=None)

    assert verdict.label == 'hold_no_map'
    assert verdict.spline.control_points == pytest.approx(np.tile(HOLD_POSITION, (6, 1)))


def test_the_start_position_is_where_the_curve_begins():
    position = start_position(_candidate(STRAIGHT_LINE))

    assert position == pytest.approx([1.0, 0.0, 1.0])
