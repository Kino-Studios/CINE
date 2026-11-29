import json
import math

import numpy as np
import pytest
from cine_eval.scene import Box
from cine_eval.scene_descriptors import (
    describe,
    main,
    narrowest_gap_m,
    obstacles_near_path,
    occluded_fraction,
)

WORLD_WITH_SUBJECT = """<sdf version="1.9"><world name="w">
<model name="subject"><static>true</static><pose>3 4 0.5 0 0 0</pose>
<link name="l"><collision name="c"><geometry><box><size>1 1 1</size></box></geometry>
</collision></link></model></world></sdf>"""


def test_obstacle_beside_the_path_within_one_metre_is_counted():
    crate = Box('crate', np.array([1.0, 0.8, 0.5]), np.array([0.4, 0.4, 1.0]), 0.0)
    path = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0]])

    assert obstacles_near_path(path, [crate]) == ['crate']


def test_rotated_box_is_measured_with_its_yaw():
    slab = Box('slab', np.array([1.0, 1.0, 0.5]), np.array([2.0, 0.2, 1.0]), math.pi / 2)
    path = np.array([[0.0, 0.0, 0.5], [2.0, 0.0, 0.5]])

    assert narrowest_gap_m(path, [slab]) == pytest.approx(0.0, abs=0.06)


def test_route_far_from_everything_reports_no_obstacles_and_finite_gap():
    crate = Box('crate', np.array([5.0, 5.0, 0.5]), np.array([0.4, 0.4, 1.0]), 0.0)
    path = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])

    assert obstacles_near_path(path, [crate]) == []
    assert math.isfinite(narrowest_gap_m(path, [crate]))


def test_wall_between_half_the_viewpoints_and_target_blocks_half():
    wall = Box('wall', np.array([0.0, 1.0, 1.0]), np.array([4.0, 0.1, 2.0]), 0.0)
    views = np.array([[1.0, 2.0, 1.0], [-1.0, 2.0, 1.0], [1.0, -2.0, 1.0], [-1.0, -2.0, 1.0]])

    assert occluded_fraction(views, np.array([0.0, 0.0, 1.0]), [wall], ignore=set()) == 0.5


def test_viewpoint_inside_an_obstacle_counts_as_blocked():
    crate = Box('crate', np.array([0.0, 2.0, 1.0]), np.array([1.0, 1.0, 2.0]), 0.0)
    views = np.array([[0.0, 2.0, 1.0]])

    assert occluded_fraction(views, np.array([0.0, 0.0, 1.0]), [crate], set()) == 1.0


def test_subject_proxy_does_not_occlude_itself():
    subject = Box('proxy_subject', np.array([0.0, 0.0, 0.4]), np.array([1.8, 0.9, 0.8]), 0.0)
    views = np.array([[3.0, 0.0, 1.2]])

    assert occluded_fraction(views, np.array([0.0, 0.0, 0.4]), [subject], {'proxy_subject'}) == 0.0


def test_no_obstacles_gives_infinite_gap():
    assert narrowest_gap_m(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]), []) == math.inf


def test_describe_measures_subject_range_in_three_dimensions(tmp_path):
    world = tmp_path / 'w.sdf'
    world.write_text(WORLD_WITH_SUBJECT)
    route = np.array([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]])
    arc = np.array([[3.0, 0.0, 0.5]])

    result = describe(world, route, arc, 'subject')

    assert result['subject_range_m'] == pytest.approx(5.0)
    assert result['occluded_arc_fraction'] == 0.0


def test_describe_names_the_missing_subject(tmp_path):
    world = tmp_path / 'w.sdf'
    world.write_text(WORLD_WITH_SUBJECT)
    points = np.array([[0.0, 0.0, 0.5]])

    with pytest.raises(ValueError, match='ghost'):
        describe(world, points, points, 'ghost')


def _box_model(name, pose, size):
    return (
        f'<model name="{name}"><static>true</static><pose>{pose} 0 0 0</pose>'
        f'<link name="link"><collision name="collision"><geometry><box><size>{size}</size>'
        '</box></geometry></collision></link></model>'
    )


def _write_inputs(tmp_path, with_subject):
    models = _box_model('crate', '0 1 0.5', '0.4 0.4 1')

    if with_subject:
        models += _box_model('proxy_subject', '3 4 0.5', '1 1 1')

    world = tmp_path / 'w.sdf'
    world.write_text(f'<sdf version="1.9"><world name="w">{models}</world></sdf>')
    route = tmp_path / 'route.yaml'
    route.write_text('# route\n- [0.0, 0.0, 0.5]\n- [1.0, 0.0, 0.5]\n')
    arc = tmp_path / 'arc.json'
    arc.write_text('[[3.0, 0.0, 0.5]]')

    return ['--world', str(world), '--route', str(route), '--arc', str(arc), '--json']


def test_cli_prints_the_four_descriptors_for_the_default_proxy_subject(tmp_path, capsys):
    assert main(_write_inputs(tmp_path, with_subject=True)) == 0

    printed = json.loads(capsys.readouterr().out)

    assert sorted(printed) == [
        'narrowest_gap_m',
        'obstacles_near_route',
        'occluded_arc_fraction',
        'subject_range_m',
    ]
    assert printed['subject_range_m'] == pytest.approx(5.0)


def test_cli_reports_a_missing_proxy_subject_on_one_stderr_line(tmp_path, capsys):
    assert main(_write_inputs(tmp_path, with_subject=False)) == 2

    captured = capsys.readouterr()

    assert captured.out == ''
    assert captured.err.count('\n') == 1
    assert 'proxy_subject' in captured.err


def test_describe_rejects_an_empty_route_with_value_error(tmp_path):
    world = tmp_path / 'w.sdf'
    world.write_text(WORLD_WITH_SUBJECT)

    with pytest.raises(ValueError, match='route'):
        describe(world, np.zeros((0, 3)), np.zeros((0, 3)), 'subject')
