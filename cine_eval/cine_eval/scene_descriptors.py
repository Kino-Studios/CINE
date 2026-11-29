"""How hard a Gazebo room is: obstacles by the route, tightest gap, blocked view of the subject."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from cine_eval.scene import Box, Cylinder, distance_to_obstacle, load_scene

SAMPLE_SPACING_M = 0.05
NEAR_PATH_RADIUS_M = 1.0


def _resample(path_points: np.ndarray, spacing_m: float = SAMPLE_SPACING_M) -> np.ndarray:
    path_points = np.asarray(path_points, dtype=float)
    segments = [path_points[:1]]

    for start, end in zip(path_points[:-1], path_points[1:]):
        steps = max(1, math.ceil(np.linalg.norm(end - start) / spacing_m))
        fractions = np.arange(1, steps + 1) / steps
        segments.append(start + fractions[:, None] * (end - start))

    return np.vstack(segments)


def _surface_distances(path_points: np.ndarray, obstacles: list[Box | Cylinder]) -> np.ndarray:
    """One row per obstacle, one column per resampled path point."""

    samples = _resample(path_points)

    return np.stack([distance_to_obstacle(samples, obstacle) for obstacle in obstacles])


def obstacles_near_path(
    path_points: np.ndarray,
    obstacles: list[Box | Cylinder],
    radius_m: float = NEAR_PATH_RADIUS_M,
) -> list[str]:
    if not obstacles:
        return []

    nearest = _surface_distances(path_points, obstacles).min(axis=1)

    return sorted(
        obstacle.name for obstacle, distance in zip(obstacles, nearest) if distance <= radius_m
    )


def narrowest_gap_m(path_points: np.ndarray, obstacles: list[Box | Cylinder]) -> float:
    if not obstacles:
        return math.inf

    return float(_surface_distances(path_points, obstacles).min())


def occluded_fraction(
    viewpoints: np.ndarray,
    target: np.ndarray,
    obstacles: list[Box | Cylinder],
    ignore: set[str],
) -> float:
    blockers = [obstacle for obstacle in obstacles if obstacle.name not in ignore]
    viewpoints = np.asarray(viewpoints, dtype=float)
    if len(viewpoints) == 0 or not blockers:
        return 0.0

    blocked = 0

    for viewpoint in viewpoints:
        length = float(np.linalg.norm(target - viewpoint))
        # The last sample stops short of the target so a subject touching a wall is not
        # counted as hidden by that wall.
        offsets = np.arange(0.0, max(length - SAMPLE_SPACING_M, 0.0) + 1e-9, SAMPLE_SPACING_M)
        direction = (target - viewpoint) / length if length > 0 else np.zeros(3)
        samples = viewpoint + offsets[:, None] * direction
        if any((distance_to_obstacle(samples, obstacle) <= 0).any() for obstacle in blockers):
            blocked += 1

    return blocked / len(viewpoints)


def describe(
    world_path: Path,
    route_points: np.ndarray,
    arc_points: np.ndarray,
    subject_name: str,
) -> dict:
    if len(route_points) == 0:
        raise ValueError('route has no points')

    obstacles = load_scene(world_path)
    subject = next((obstacle for obstacle in obstacles if obstacle.name == subject_name), None)
    if subject is None:
        raise ValueError(f'no obstacle named {subject_name!r} in {world_path}')

    return {
        'obstacles_near_route': obstacles_near_path(route_points, obstacles),
        'narrowest_gap_m': narrowest_gap_m(route_points, obstacles),
        'occluded_arc_fraction': occluded_fraction(
            arc_points,
            subject.centre,
            obstacles,
            {subject_name},
        ),
        'subject_range_m': float(np.linalg.norm(subject.centre - np.asarray(route_points)[0])),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world', type=Path, required=True)
    parser.add_argument('--route', type=Path, required=True, help='*_waypoints.yaml file')
    parser.add_argument('--arc', type=Path, required=True, help='JSON list of [x, y, z]')
    parser.add_argument('--subject', default='proxy_subject')
    parser.add_argument('--json', action='store_true', help='print one JSON object')
    arguments = parser.parse_args(argv)

    route_points = np.array(yaml.safe_load(arguments.route.read_text()) or [], dtype=float)
    arc_points = np.array(json.loads(arguments.arc.read_text()), dtype=float)

    try:
        descriptors = describe(arguments.world, route_points, arc_points, arguments.subject)
    except ValueError as exception:
        print(f'scene_descriptors: {exception}', file=sys.stderr)

        return 2

    if arguments.json:
        print(json.dumps(descriptors))
    else:
        for key, value in descriptors.items():
            print(f'{key}: {value}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
