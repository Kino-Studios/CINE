"""Latched filming-cue delivery, so a node that starts late still receives the last cue sent.
ROS silently refuses a volatile publisher to a transient-local subscriber, so both ends share it."""

from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

LATCHED_CUE_QOS = QoSProfile(
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)
