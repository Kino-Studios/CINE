"""The subject's true pose: the centre of its scorer box or bounding box, read from the world."""

import math
from pathlib import Path

import pytest
from cine_gazebo.fixed_subject import subject_pose
from cine_gazebo.fuel_models import CHAIR_URI, FUEL_MODELS
from cine_gazebo.model_rendering import WindProfile, render_world

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CALM = WindProfile(
    linear_velocity=(0.0, 0.0, 0.0),
    horizontal_magnitude_stddev=0.0,
    horizontal_direction_stddev=0.0,
    vertical_stddev=0.0,
)
# WoodenChair's mesh bounds in its own frame: x -0.221..0.181, y -0.182..0.182, z 0..0.791;
# its seat faces +x, so the box centre sits 0.02 m behind the model origin.


def _world_with_subject(pose_text, uri=CHAIR_URI, name='subject'):
    return f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="test_room">
    <include>
      <uri>{uri}</uri>
      <name>{name}</name>
      <static>true</static>
      {pose_text}
    </include>
  </world>
</sdf>"""


def test_the_chair_bounds_match_its_measured_mesh():
    bounds = FUEL_MODELS[CHAIR_URI]

    assert (bounds.minimum, bounds.maximum) == (
        pytest.approx((-0.221, -0.182, 0.0)),
        pytest.approx((0.181, 0.182, 0.791)),
    )


def test_an_unrotated_chair_puts_its_centre_at_the_pose_plus_the_model_offset():
    pose = subject_pose(_world_with_subject('<pose>1 2 0 0 0 0</pose>'))

    assert pose.position == pytest.approx((1.0 - 0.02, 2.0, 0.3955))


def test_a_chair_turned_to_face_south_moves_its_centre_north():
    pose = subject_pose(_world_with_subject('<pose degrees="true">0 3 0 0 0 -90</pose>'))

    assert pose.position == pytest.approx((0.0, 3.02, 0.3955))


def test_the_orientation_is_the_yaw_of_the_include():
    pose = subject_pose(_world_with_subject('<pose>0 0 0 0 0 1.5707963</pose>'))

    assert pose.orientation_xyzw == pytest.approx(
        (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)),
    )


def test_the_pose_frame_is_the_world_name_gazebo_reports_poses_in():
    assert subject_pose(_world_with_subject('<pose>0 0 0 0 0 0</pose>')).world_name == 'test_room'


def test_a_world_without_a_subject_is_refused():
    with pytest.raises(ValueError, match="no <include> named 'subject'"):
        subject_pose(_world_with_subject('<pose>0 0 0 0 0 0</pose>', name='armchair'))


def test_a_subject_with_unmeasured_bounds_is_refused():
    with pytest.raises(ValueError, match='no measured bounds'):
        subject_pose(
            _world_with_subject(
                '<pose>0 0 0 0 0 0</pose>',
                uri='https://fuel.gazebosim.org/1.0/OpenRobotics/models/Chair/3',
            ),
        )


def test_a_tipped_subject_is_refused():
    with pytest.raises(ValueError, match='roll and pitch'):
        subject_pose(_world_with_subject('<pose>0 0 0 0.3 0 0</pose>'))


def _world_with_scored_subject(uri, include_pose_text, box_pose_text):
    return f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="test_room">
    <include>
      <uri>{uri}</uri>
      <name>subject</name>
      <static>true</static>
      {include_pose_text}
    </include>
    <model name="proxy_subject">
      <static>true</static>
      {box_pose_text}
      <link name="link">
        <collision name="collision"><geometry><box><size>1 1 1</size></box></geometry></collision>
      </link>
    </model>
  </world>
</sdf>"""


def test_a_subject_with_a_scorer_box_publishes_the_centre_of_that_box():
    world = _world_with_scored_subject(
        'model://sofa_03',
        '<pose degrees="true">7.5 1.5 0 0 0 -90</pose>',
        '<pose>7.501 1.5 0.56 0 0 -1.5708</pose>',
    )

    assert subject_pose(world).position == pytest.approx((7.501, 1.5, 0.56))


def test_a_subject_with_a_scorer_box_keeps_the_yaw_of_its_include():
    world = _world_with_scored_subject(
        'model://sofa_03',
        '<pose degrees="true">7.5 1.5 0 0 0 -90</pose>',
        '<pose>7.501 1.5 0.56 0 0 0</pose>',
    )

    assert subject_pose(world).orientation_xyzw == pytest.approx(
        (0.0, 0.0, -math.sin(math.pi / 4), math.cos(math.pi / 4)),
    )


def test_the_living_room_publishes_the_centre_of_the_lounge_chair_box():
    template = PACKAGE_ROOT / 'worlds' / 'living_room.sdf.template'

    pose = subject_pose(render_world(template.read_text(), CALM))

    assert (pose.world_name, pose.position) == (
        'living_room',
        pytest.approx((-2.173, 2.812, 0.585)),
    )


@pytest.mark.parametrize(
    'world',
    ['cine_field', 'open_field', 'cine_field_obstacles'],
)
def test_the_outdoor_worlds_film_the_same_chair_ten_metres_north(world):
    template = PACKAGE_ROOT / 'worlds' / f'{world}.sdf.template'

    pose = subject_pose(render_world(template.read_text(), CALM))

    assert pose.position == pytest.approx((0.0, 10.02, 0.3955))
