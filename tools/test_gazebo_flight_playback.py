import math
import xml.etree.ElementTree as ElementTree

import gazebo_flight_playback as playback
import numpy as np
import pytest
from cine_gazebo.scenario_catalog import RoomBounds

LEVEL = (0.0, 0.0, 0.0, 1.0)
FACING_NORTH = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))

ROOM_WORLD = """<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="room">
    <physics name="1ms" type="ignore"><max_step_size>0.001</max_step_size></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"></plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"></plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"></plugin>
    {{wind}}
    <include><uri>model://sofa_03</uri><name>subject</name></include>
    <include><uri>model://cine_iris</uri><name>cine_iris</name></include>
  </world>
</sdf>
"""

IRIS_MODEL = """<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="iris_with_standoffs">
    <link name="base_link">
      <collision name="base_collision">
        <geometry><box><size>1 1 1</size></box></geometry>
      </collision>
      <visual name="base_main_viz"><geometry><box><size>1 1 1</size></box></geometry></visual>
      <sensor name="imu_sensor" type="imu"/>
    </link>
    <link name="rotor_0">
      <pose>0.13 -0.22 0.023 0 0 0</pose>
      <visual name="visual">
        <pose>0 0 0.01 0 0 0</pose>
        <geometry><box><size>0.1 0.1 0.01</size></box></geometry>
      </visual>
    </link>
    <joint name="rotor_0_joint" type="revolute">
      <parent>base_link</parent>
      <child>rotor_0</child>
    </joint>
  </model>
</sdf>
"""


def _flight(times, positions, orientations):
    return playback.Flight(
        time=np.array(times, dtype=float),
        position=np.array(positions, dtype=float),
        orientation=np.array(orientations, dtype=float),
    )


def _camera_forward_axis(orientation):
    x, y, z, w = orientation

    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def test_frames_cover_the_flight_at_the_requested_rate():
    flight = _flight([10.0, 12.0], [[0, 0, 0], [1, 0, 0]], [LEVEL, LEVEL])

    assert playback.frame_times(flight, 25).tolist() == pytest.approx(
        [10.0 + index / 25 for index in range(51)],
    )


def test_a_frame_between_two_samples_takes_the_interpolated_position():
    flight = _flight([0.0, 1.0], [[0, 0, 1], [2, 4, 1]], [LEVEL, LEVEL])

    (pose,) = playback.sample_flight(flight, np.array([0.25]))

    assert pose.position == pytest.approx((0.5, 1.0, 1.0))


def test_a_frame_halfway_through_a_turn_faces_halfway():
    flight = _flight([0.0, 1.0], [[0, 0, 1], [0, 0, 1]], [LEVEL, FACING_NORTH])

    (pose,) = playback.sample_flight(flight, np.array([0.5]))

    assert playback.yaw_of(pose.orientation) == pytest.approx(math.pi / 4)


def test_frames_past_the_last_sample_hold_the_last_pose():
    flight = _flight([0.0, 1.0], [[0, 0, 1], [3, 0, 1]], [LEVEL, LEVEL])

    (pose,) = playback.sample_flight(flight, np.array([5.0]))

    assert pose.position == pytest.approx((3.0, 0.0, 1.0))


def test_a_look_at_camera_points_its_forward_axis_at_the_target():
    pose = playback.look_at(np.array([0.0, 0.0, 3.0]), np.array([4.0, 3.0, 0.0]))

    forward = _camera_forward_axis(pose.orientation)

    assert forward == pytest.approx(np.array([4.0, 3.0, -3.0]) / math.sqrt(34.0))


def test_the_chase_camera_trails_behind_the_drone_heading():
    drone = [playback.Pose((5.0, 5.0, 1.5), FACING_NORTH)] * 3

    chase = playback.chase_track(drone, fps=25, room=None, back_m=2.0, up_m=1.0)

    assert chase[-1].position == pytest.approx((5.0, 3.0, 2.5))


def test_the_chase_camera_stays_inside_the_room_when_the_drone_backs_onto_a_wall():
    room = RoomBounds(minimum=(0.0, 0.0, 0.0), maximum=(10.0, 10.0, 3.0))
    drone = [playback.Pose((5.0, 0.5, 1.5), FACING_NORTH)] * 3

    chase = playback.chase_track(drone, fps=25, room=room, wall_margin_m=0.3)

    assert chase[-1].position[1] == pytest.approx(0.3)


def test_the_overview_camera_sits_inside_the_room_and_looks_at_the_flight():
    room = RoomBounds(minimum=(0.0, 0.0, 0.0), maximum=(20.0, 10.0, 4.0))
    drone = [
        playback.Pose((4.0, 4.0, 1.5), LEVEL),
        playback.Pose((8.0, 6.0, 1.5), LEVEL),
    ]

    overview = playback.overview_pose(drone, room)

    eye = np.array(overview.position)
    to_centre = np.array([6.0, 5.0, 1.5]) - eye
    assert np.all(eye >= 0.4) and np.all(eye <= np.array([19.6, 9.6, 3.6]))
    assert _camera_forward_axis(overview.orientation) == pytest.approx(
        to_centre / np.linalg.norm(to_centre),
    )


def test_composing_a_child_pose_applies_the_parent_rotation():
    parent = np.array([1.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2])
    child = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    composed = playback.compose_pose(parent, child)

    assert composed == pytest.approx([1.0, 1.0, 0.0, 0.0, 0.0, math.pi / 2])


def test_the_playback_drone_keeps_every_visual_at_its_place_on_the_frame():
    model = ElementTree.fromstring(
        playback.playback_drone_model_xml(IRIS_MODEL, '<sensor name="onboard"/>'),
    )

    visual_poses = {
        visual.get('name'): [float(value) for value in visual.findtext('pose').split()]
        for visual in model.iter('visual')
    }

    assert visual_poses['rotor_0_visual'] == pytest.approx([0.13, -0.22, 0.033, 0, 0, 0])
    assert set(visual_poses) == {'base_link_base_main_viz', 'rotor_0_visual'}


def test_the_playback_drone_has_no_collisions_joints_or_flight_sensors():
    model = ElementTree.fromstring(
        playback.playback_drone_model_xml(IRIS_MODEL, '<sensor name="onboard"/>'),
    )

    assert model.find('.//collision') is None
    assert model.find('.//joint') is None
    assert [sensor.get('name') for sensor in model.iter('sensor')] == ['onboard']


def test_the_playback_world_drops_the_autopilot_drone_and_its_systems():
    world = ElementTree.fromstring(playback.playback_world_sdf(ROOM_WORLD, [], fps=25)).find(
        'world',
    )

    assert [plugin.get('name') for plugin in world.findall('plugin')] == [
        'gz::sim::systems::Physics',
        'gz::sim::systems::UserCommands',
    ]
    assert [include.findtext('name') for include in world.findall('include')] == ['subject']


def test_the_playback_world_has_no_gravity_and_steps_one_frame_at_a_time():
    world = ElementTree.fromstring(playback.playback_world_sdf(ROOM_WORLD, [], fps=25)).find(
        'world',
    )

    assert world.findtext('gravity') == '0 0 0'
    assert float(world.find('physics').findtext('max_step_size')) == pytest.approx(0.04)


def test_every_film_camera_in_the_world_carries_a_video_recorder():
    camera_model = playback.camera_model_xml(
        playback.CHASE_CAMERA,
        playback.Pose((0.0, 0.0, 2.0), LEVEL),
        fps=25,
        static=False,
    )

    world = ElementTree.fromstring(playback.playback_world_sdf(ROOM_WORLD, [camera_model], fps=25))

    recorder = world.find(".//sensor[@name='chase']/plugin")
    assert recorder.get('name') == 'gz::sim::systems::CameraVideoRecorder'
    assert recorder.findtext('service') == '/playback/chase/record_video'
