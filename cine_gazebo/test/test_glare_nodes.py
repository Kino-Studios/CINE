"""The glare meter and the light vector publisher, run against real rclpy."""

import time

import pytest

rclpy = pytest.importorskip('rclpy')
from geometry_msgs.msg import PoseStamped, Vector3Stamped  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from std_msgs.msg import Float32  # noqa: E402

LIGHT = (-2.95, 2.95, 1.45)


def _first_reply(node_factory, node_arguments, topic_in, message_in, topic_out, type_out):
    rclpy.init(args=['--ros-args', *node_arguments])

    try:
        node = node_factory()
        helper = rclpy.create_node('glare_test_helper')
        received = []
        helper.create_subscription(type_out, topic_out, received.append, 10)
        publisher = helper.create_publisher(type(message_in), topic_in, 10)
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(node)
        executor.add_node(helper)
        deadline = time.monotonic() + 10.0
        while not received and time.monotonic() < deadline:
            publisher.publish(message_in)
            executor.spin_once(timeout_sec=0.1)

        node.destroy_node()
        helper.destroy_node()
    finally:
        rclpy.shutdown()

    return received[0]


def test_the_glare_meter_publishes_the_saturated_share_of_each_camera_frame():
    from cine_gazebo.glare import GLARE_TOPIC
    from cine_gazebo.glare_meter import GlareMeter

    image = Image(height=2, width=2, encoding='rgb8', step=6)
    image.data = bytes([255, 255, 255] * 1 + [10, 10, 10] * 3)

    reply = _first_reply(GlareMeter, [], '/camera/image_raw', image, GLARE_TOPIC, Float32)

    assert reply.data == pytest.approx(0.25)


def test_the_light_vector_points_from_the_true_drone_position_to_the_light():
    from cine_gazebo.light_vector_publisher import LIGHT_VECTOR_TOPIC, LightVectorPublisher

    pose = PoseStamped()
    pose.header.frame_id = 'living_room'
    pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = (0.5, 1.0, 1.3)
    arguments = ['-p', f'light_position:=[{LIGHT[0]}, {LIGHT[1]}, {LIGHT[2]}]']

    reply = _first_reply(
        LightVectorPublisher,
        arguments,
        '/gazebo/drone_pose',
        pose,
        LIGHT_VECTOR_TOPIC,
        Vector3Stamped,
    )

    assert (reply.vector.x, reply.vector.y, reply.vector.z) == pytest.approx(
        (LIGHT[0] - 0.5, LIGHT[1] - 1.0, LIGHT[2] - 1.3),
    )
