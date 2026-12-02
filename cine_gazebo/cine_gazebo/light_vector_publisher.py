"""Publishes the vector from the drone to the room's backlight on /cinematography/light_vector.

The cost node's lighting term reads it. The light's world position comes from the rendered
world (cine_gazebo.scene_jitter.light_position) and the drone's from Gazebo's true pose. The
flight controller's map frame differs from the world frame only by a translation, so the
difference vector is the same in both.
"""

import rclpy
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from rclpy.node import Node

LIGHT_VECTOR_TOPIC = '/cinematography/light_vector'
DRONE_POSE_TOPIC = '/gazebo/drone_pose'


class LightVectorPublisher(Node):
    def __init__(self):
        super().__init__('light_vector_publisher')
        self._light = [
            float(value)
            for value in self.declare_parameter('light_position', [0.0, 0.0, 0.0]).value
        ]
        self._period_s = 1.0 / float(self.declare_parameter('publish_rate_hz', 30.0).value)
        self._last_stamp_s = None
        self._publisher = self.create_publisher(Vector3Stamped, LIGHT_VECTOR_TOPIC, 10)
        self.create_subscription(PoseStamped, DRONE_POSE_TOPIC, self._publish, 10)

    def _publish(self, pose: PoseStamped):
        # Gazebo publishes the true pose every physics step; the cost node ticks at 10 Hz.
        stamp_s = pose.header.stamp.sec + pose.header.stamp.nanosec * 1e-9
        if self._last_stamp_s is not None and 0.0 <= stamp_s - self._last_stamp_s < self._period_s:
            return

        self._last_stamp_s = stamp_s
        message = Vector3Stamped()
        message.header.stamp = pose.header.stamp
        message.header.frame_id = 'map'
        position = pose.pose.position
        message.vector.x = self._light[0] - position.x
        message.vector.y = self._light[1] - position.y
        message.vector.z = self._light[2] - position.z
        self._publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = LightVectorPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
