"""A goal sent to the planner keeps the clearance guard's distance from mapped obstacles.

A goal inside that distance makes every spline ending there fail the guard, so the drone
holds in place for as long as the goal is resent.
"""

import math

import numpy as np
from cine_agent.setpoint_adjustment.clearance_guard import OccupancyIndex
from cine_agent.waypoint_automation.pathing.goal_obstacle_clearance import (
    goal_clear_of_obstacles,
)

VOXEL_SIZE_M = 0.1
REQUIRED_CLEARANCE_M = 0.77
SEARCH_RADIUS_M = 1.0
SEARCH_STEP_M = 0.05


def _occupancy(*voxel_centres):
    return OccupancyIndex(np.array(voxel_centres, dtype=float), VOXEL_SIZE_M)


def _anywhere(_point):
    return True


def _clear_goal(goal, occupancy, allowed=_anywhere):
    return goal_clear_of_obstacles(
        goal,
        occupancy.clearance_at,
        REQUIRED_CLEARANCE_M,
        allowed,
        SEARCH_RADIUS_M,
        SEARCH_STEP_M,
    )


def _clearance(point, occupancy):
    return float(occupancy.clearance_at(np.array(point))[0])


def test_a_goal_already_clear_of_obstacles_is_sent_as_it_is():
    occupancy = _occupancy([3.0, 0.0, 1.0])

    assert _clear_goal((0.0, 0.0, 1.0), occupancy) == (0.0, 0.0, 1.0)


def test_a_goal_inside_the_margin_moves_out_to_the_required_clearance():
    occupancy = _occupancy([0.4, 0.0, 1.0])

    goal = _clear_goal((0.0, 0.0, 1.0), occupancy)

    assert _clearance(goal, occupancy) >= REQUIRED_CLEARANCE_M


def test_a_goal_inside_the_margin_moves_no_further_than_one_search_step_past_the_margin():
    occupancy = _occupancy([0.4, 0.0, 1.0])
    shortfall_m = REQUIRED_CLEARANCE_M - _clearance((0.0, 0.0, 1.0), occupancy)

    goal = _clear_goal((0.0, 0.0, 1.0), occupancy)

    assert math.dist(goal, (0.0, 0.0, 1.0)) <= shortfall_m + SEARCH_STEP_M + 1e-9


def test_a_moved_goal_never_lands_where_it_is_not_allowed():
    # The clearest way out is straight up, above the allowed height.
    occupancy = _occupancy([0.0, 0.0, 0.6])

    goal = _clear_goal((0.0, 0.0, 1.0), occupancy, allowed=lambda point: point[2] <= 1.0)

    assert goal[2] <= 1.0


def test_a_goal_with_no_clear_point_within_the_search_radius_gets_none():
    # Voxels every 0.3 m, out to 1.8 m, except right at the goal: no point within 1 m clears.
    spacing = np.arange(-1.8, 1.81, 0.3)
    grid = np.stack(np.meshgrid(spacing, spacing, spacing), axis=-1).reshape(-1, 3)
    clutter = grid[np.linalg.norm(grid, axis=1) > 0.2] + [0.0, 0.0, 1.0]
    occupancy = _occupancy(*clutter)

    assert _clear_goal((0.0, 0.0, 1.0), occupancy) is None
