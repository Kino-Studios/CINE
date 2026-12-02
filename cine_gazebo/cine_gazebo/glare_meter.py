"""Publishes each camera frame's glare on /cine/eval/saturated_fraction for the scorer.

Runs for both methods, so cine and baseline flights are measured alike (cine_gazebo.glare).
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32

from cine_gazebo.glare import GLARE_TOPIC, saturated_fraction


class GlareMeter(Node):
    def __init__(self):
        super().__init__('glare_meter')
        image_topic = self.declare_parameter('image_topic', '/camera/image_raw').value
        self._publisher = self.create_publisher(Float32, GLARE_TOPIC, 10)
        self.create_subscription(Image, image_topic, self._measure, 10)

    def _measure(self, image: Image):
        try:
            fraction = saturated_fraction(
                bytes(image.data),
                image.width,
                image.height,
                image.step,
                image.encoding,
            )
        except ValueError as exception:
            self.get_logger().warn(str(exception), throttle_duration_sec=10.0)

            return

        self._publisher.publish(Float32(data=fraction))


def main(args=None):
    rclpy.init(args=args)
    node = GlareMeter()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
