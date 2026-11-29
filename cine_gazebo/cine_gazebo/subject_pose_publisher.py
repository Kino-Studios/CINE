"""Publishes the subject's pose on /gazebo/subject_pose: the fixed pose of the world's chair.

The subject is a static model, so its pose is read once from the rendered world file
(cine_gazebo.fixed_subject) and republished on a timer for the scorer and the recording.
Nothing that steers the drone subscribes to it. Under use_sim_time the timer fires only
once /clock is running, so every message carries a sim-time stamp.
"""

from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node

from cine_gazebo.fixed_subject import subject_pose

SUBJECT_POSE_TOPIC = '/gazebo/subject_pose'


class SubjectPosePublisher(Node):
    def __init__(self):
        super().__init__('subject_pose_publisher')
        world_file = self.declare_parameter('world_file', '').value
        publish_rate_hz = self.declare_parameter('publish_rate_hz', 30.0).value
        self._pose = subject_pose(Path(world_file).read_text())
        self._publisher = self.create_publisher(PoseStamped, SUBJECT_POSE_TOPIC, 10)
        self.create_timer(1.0 / publish_rate_hz, self._publish)

    def _publish(self):
        message = PoseStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self._pose.world_name
        message.pose.position.x, message.pose.position.y, message.pose.position.z = (
            self._pose.position
        )
        orientation = message.pose.orientation
        orientation.x, orientation.y, orientation.z, orientation.w = self._pose.orientation_xyzw
        self._publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = SubjectPosePublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
