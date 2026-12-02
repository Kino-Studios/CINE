"""subject_pose_publisher publishes the chair's fixed pose from the rendered world file."""

import time
from pathlib import Path

import pytest

rclpy = pytest.importorskip('rclpy')
from cine_gazebo.model_rendering import WindProfile, render_world  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CALM = WindProfile(
    linear_velocity=(0.0, 0.0, 0.0),
    horizontal_magnitude_stddev=0.0,
    horizontal_direction_stddev=0.0,
    vertical_stddev=0.0,
)


@pytest.fixture
def living_room_world_file(tmp_path):
    template = (PACKAGE_ROOT / 'worlds' / 'living_room.sdf.template').read_text()
    world_file = tmp_path / 'living_room.sdf'
    world_file.write_text(render_world(template, CALM))

    return world_file


def _first_message(world_file):
    from cine_gazebo.subject_pose_publisher import SUBJECT_POSE_TOPIC, SubjectPosePublisher

    rclpy.init(
        args=['--ros-args', '-p', f'world_file:={world_file}', '-p', 'publish_rate_hz:=20.0'],
    )

    try:
        publisher = SubjectPosePublisher()
        listener = rclpy.create_node('subject_pose_listener')
        received = []
        listener.create_subscription(PoseStamped, SUBJECT_POSE_TOPIC, received.append, 10)
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(publisher)
        executor.add_node(listener)
        deadline = time.monotonic() + 10.0
        while not received and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)

        publisher.destroy_node()
        listener.destroy_node()
    finally:
        rclpy.shutdown()

    return received[0]


def test_the_publisher_reports_the_chair_centre_in_the_world_frame(living_room_world_file):
    message = _first_message(living_room_world_file)

    assert (message.header.frame_id, message.pose.position.x, message.pose.position.y) == (
        'living_room',
        pytest.approx(-2.084),
        pytest.approx(2.750),
    )


def test_the_publisher_reports_the_chair_centre_height(living_room_world_file):
    message = _first_message(living_room_world_file)

    assert message.pose.position.z == pytest.approx(0.585)
