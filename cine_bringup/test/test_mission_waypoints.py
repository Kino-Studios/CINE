import pytest
from cine_bringup.mission_waypoints import load_mission_waypoints, planner_waypoint_args


def write_waypoints(tmp_path, text):
    path = tmp_path / 'waypoints.yaml'
    path.write_text(text)

    return str(path)


def test_three_point_file_returns_three_tuples(tmp_path):
    path = write_waypoints(tmp_path, '- [0, 0, 1]\n- [1.5, -2, 1]\n- [3, 4.25, 2]\n')

    assert load_mission_waypoints(path) == [(0.0, 0.0, 1.0), (1.5, -2.0, 1.0), (3.0, 4.25, 2.0)]


def test_five_point_file_is_accepted(tmp_path):
    path = write_waypoints(tmp_path, '[[0, 0, 1], [1, 0, 1], [2, 0, 1], [3, 0, 1], [4, 0, 1]]')

    assert len(load_mission_waypoints(path)) == 5


def test_six_point_file_raises_naming_the_limit(tmp_path):
    path = write_waypoints(
        tmp_path,
        '[[0, 0, 1], [1, 0, 1], [2, 0, 1], [3, 0, 1], [4, 0, 1], [5, 0, 1]]',
    )

    with pytest.raises(ValueError, match='at most 5 waypoints'):
        load_mission_waypoints(path)


def test_point_with_two_numbers_raises(tmp_path):
    path = write_waypoints(tmp_path, '- [0, 0, 1]\n- [1, 2]\n')

    with pytest.raises(ValueError, match='3 numbers'):
        load_mission_waypoints(path)


def test_empty_file_raises(tmp_path):
    path = write_waypoints(tmp_path, '')

    with pytest.raises(ValueError, match='empty'):
        load_mission_waypoints(path)


def test_top_level_mapping_raises(tmp_path):
    path = write_waypoints(tmp_path, 'points: [[0, 0, 1]]\n')

    with pytest.raises(ValueError, match='list'):
        load_mission_waypoints(path)


def test_non_numeric_coordinate_raises(tmp_path):
    path = write_waypoints(tmp_path, '- [0, high, 1]\n')

    with pytest.raises(ValueError, match='3 numbers'):
        load_mission_waypoints(path)


SEVEN_POINTS = [(float(x), 0.0, 1.0) for x in range(7)]


def test_seven_point_file_loads_without_a_limit(tmp_path):
    path = write_waypoints(tmp_path, str([[x, 0, 1] for x in range(7)]))

    assert len(load_mission_waypoints(path, max_waypoints=None)) == 7


def test_seven_point_file_still_raises_with_the_default_limit(tmp_path):
    path = write_waypoints(tmp_path, str([[x, 0, 1] for x in range(7)]))

    with pytest.raises(ValueError, match='at most 5 waypoints are supported, got 7'):
        load_mission_waypoints(path)


def test_generated_route_flight_forwards_only_the_first_five_points():
    args = planner_waypoint_args(SEVEN_POINTS, '1')

    assert args['point_num'] == '5'
    assert args['flight_type'] == '1'
    assert args['point4_x'] == '4.0'
    assert 'point5_x' not in args


def test_preset_waypoint_flight_rejects_more_than_five_points():
    with pytest.raises(ValueError, match='at most 5 waypoints are supported, got 7'):
        planner_waypoint_args(SEVEN_POINTS, '2')


def test_preset_waypoint_flight_forwards_five_points_unchanged():
    args = planner_waypoint_args(SEVEN_POINTS[:5], '2')

    assert args['point_num'] == '5'
