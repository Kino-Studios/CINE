import numbers

import yaml

MAX_WAYPOINTS = 5
PRESET_WAYPOINT_FLIGHT_TYPE = '2'


def load_mission_waypoints(
    path: str,
    max_waypoints: int | None = MAX_WAYPOINTS,
) -> list[tuple[float, float, float]]:
    with open(path, encoding='utf-8') as waypoints_file:
        loaded = yaml.safe_load(waypoints_file)

    if loaded is None:
        raise ValueError(f'waypoints file {path} is empty')

    if not isinstance(loaded, list):
        raise ValueError(f'waypoints file {path} must be a list of [x, y, z] points')

    _check_waypoint_count(len(loaded), max_waypoints)

    return [_to_point(point, index) for index, point in enumerate(loaded)]


def planner_waypoint_args(
    waypoints: list[tuple[float, float, float]],
    flight_type: str,
) -> dict[str, str]:
    """Launch arguments for ego-planner's preset points, which it reads only for flight type 2."""

    if flight_type == PRESET_WAYPOINT_FLIGHT_TYPE:
        _check_waypoint_count(len(waypoints), MAX_WAYPOINTS)

    forwarded = waypoints[:MAX_WAYPOINTS]
    waypoint_args = {'flight_type': flight_type, 'point_num': str(len(forwarded))}

    for i, (x, y, z) in enumerate(forwarded):
        waypoint_args[f'point{i}_x'] = str(x)
        waypoint_args[f'point{i}_y'] = str(y)
        waypoint_args[f'point{i}_z'] = str(z)

    return waypoint_args


def _check_waypoint_count(count: int, max_waypoints: int | None) -> None:
    if max_waypoints is not None and count > max_waypoints:
        raise ValueError(f'at most {max_waypoints} waypoints are supported, got {count}')


def _to_point(point, index: int) -> tuple[float, float, float]:
    is_triple = isinstance(point, list) and len(point) == 3
    is_numeric = is_triple and all(
        isinstance(value, numbers.Real) and not isinstance(value, bool) for value in point
    )
    if not is_numeric:
        raise ValueError(f'waypoint {index} must be 3 numbers [x, y, z], got {point!r}')

    return (float(point[0]), float(point[1]), float(point[2]))
