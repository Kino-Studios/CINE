"""Moves a planner goal out of the clearance guard's margin, where every spline fails the guard."""

import math

import numpy as np

_GOLDEN_ANGLE_RAD = math.pi * (3.0 - math.sqrt(5.0))
SEARCH_DIRECTION_COUNT = 96


def _evenly_spread_directions(count):
    heights = 1.0 - 2.0 * (np.arange(count) + 0.5) / count
    ring_radii = np.sqrt(1.0 - heights * heights)
    angles = _GOLDEN_ANGLE_RAD * np.arange(count)

    return np.column_stack([ring_radii * np.cos(angles), ring_radii * np.sin(angles), heights])


SEARCH_DIRECTIONS = _evenly_spread_directions(SEARCH_DIRECTION_COUNT)


def goal_clear_of_obstacles(
    goal,
    clearance_at,
    required_clearance_m,
    allowed,
    search_radius_m,
    search_step_m,
):
    """`goal` itself when it clears obstacles by `required_clearance_m`, else the clearest
    allowed point on the smallest sphere around it, stepped by `search_step_m`, that does.

    `clearance_at` maps an (n, 3) array to clearances; `allowed` says whether a point may
    be sent. None when no such point lies within `search_radius_m`.
    """

    goal = tuple(float(coordinate) for coordinate in goal)
    if float(clearance_at(np.array([goal]))[0]) >= required_clearance_m:
        return goal

    step_count = max(1, math.ceil(search_radius_m / search_step_m - 1e-9))
    for step in range(1, step_count + 1):
        radius_m = min(step * search_step_m, search_radius_m)
        candidates = np.asarray(goal) + radius_m * SEARCH_DIRECTIONS
        clearances = np.asarray(clearance_at(candidates), dtype=float)
        order = np.argsort(-clearances)
        for index in order:
            if clearances[index] < required_clearance_m:
                break

            candidate = tuple(float(coordinate) for coordinate in candidates[index])
            if allowed(candidate):
                return candidate

    return None
