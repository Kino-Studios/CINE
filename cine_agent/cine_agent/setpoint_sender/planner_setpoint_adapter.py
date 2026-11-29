import rclpy
from cine_config.constants import CinematicConstraints, WaypointParams, config
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import Bool, Float32MultiArray

from cine_agent.setpoint_sender.filming_speed_limit import (
    FilmingSpeedLimiter,
    StampedPoint,
    SubjectEscapeLimits,
    speed_cap_at,
    subject_closing_at,
)
from cine_agent.setpoint_sender.setpoint_conversion import position_command_to_setpoint


class PlannerSetpointAdapter(Node):
    def __init__(self):
        super().__init__('planner_setpoint_adapter')
        self.declare_parameter('drone_id', 0)
        self.declare_parameter(
            'odometry_topic',
            config.get('focus', 'subject_escape', 'odometry_topic'),
        )
        drone_id = int(self.get_parameter('drone_id').value)
        odometry_topic = str(self.get_parameter('odometry_topic').value)
        constraints = CinematicConstraints()
        self._speed_limiter = FilmingSpeedLimiter(
            constraints.FOCUS_MAX_VELOCITY_MPS,
            constraints.FOCUS_MAX_ACCEL_MPS2,
            float(config.get('focus', 'subject_escape', 'escape_max_speed_mps')),
        )
        self._filming = False
        self._escape_limits = SubjectEscapeLimits(
            radius_m=float(config.get('focus', 'subject_escape', 'escape_radius_m')),
            max_estimate_age_s=float(
                config.get('focus', 'subject_escape', 'subject_estimate_max_age_s'),
            ),
            min_closing_speed_mps=float(
                config.get('focus', 'subject_escape', 'min_closing_speed_mps'),
            ),
            velocity_window_s=float(config.get('focus', 'subject_escape', 'velocity_window_s')),
            min_velocity_estimates=int(
                config.get('focus', 'subject_escape', 'min_velocity_estimates'),
            ),
        )
        self._recent_subject_estimates: list[StampedPoint] = []
        self._drone_position: tuple[float, float, float] | None = None
        self._escaping = False
        self._arc_speed_caps: list[float] | None = None

        self._publisher = self.create_publisher(
            PoseStamped,
            '/cinematography/translational_position_setpoints',
            10,
        )
        self._subscription = self.create_subscription(
            PositionCommand,
            f'drone_{drone_id}_planning/pos_cmd',
            self._on_position_command,
            10,
        )
        # Matches the generator's latched publisher, so a late start still learns the cue.
        self._framing_subscription = self.create_subscription(
            Bool,
            '/cinematography/framing_active',
            self._on_framing_active,
            QoSProfile(
                depth=1,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        # Latched like the cue: a late start still learns the flown arc's speed caps.
        self._arc_speed_caps_subscription = self.create_subscription(
            Float32MultiArray,
            WaypointParams.ROOM_ARC_SPEED_CAPS_TOPIC,
            self._on_arc_speed_caps,
            QoSProfile(
                depth=1,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )

        # Both match their publishers (cost node, odometry relay): reliable, volatile, depth 10.
        self._subject_subscription = self.create_subscription(
            PointStamped,
            '/cinematography/subject_position',
            self._on_subject_position,
            10,
        )
        self._odometry_subscription = self.create_subscription(
            Odometry,
            odometry_topic,
            self._on_odometry,
            10,
        )

    def _on_framing_active(self, message: Bool):
        self._filming = bool(message.data)

    def _on_arc_speed_caps(self, message: Float32MultiArray):
        self._arc_speed_caps = list(message.data)

    def _on_subject_position(self, message: PointStamped):
        estimate = StampedPoint(
            time_s=message.header.stamp.sec + message.header.stamp.nanosec * 1e-9,
            position=(message.point.x, message.point.y, message.point.z),
        )
        window_start_s = estimate.time_s - self._escape_limits.velocity_window_s
        self._recent_subject_estimates = [
            kept for kept in self._recent_subject_estimates if kept.time_s >= window_start_s
        ] + [estimate]

    def _on_odometry(self, message: Odometry):
        position = message.pose.pose.position
        self._drone_position = (position.x, position.y, position.z)

    def _update_escape(self, stamp_s: float) -> bool:
        escaping = self._filming and subject_closing_at(
            stamp_s,
            self._drone_position,
            self._recent_subject_estimates,
            self._escape_limits,
        )
        if escaping != self._escaping:
            if escaping:
                self.get_logger().info(
                    f'Subject within {self._escape_limits.radius_m} m and closing: '
                    'filming speed cap lifted',
                    throttle_duration_sec=1.0,
                )
            else:
                self.get_logger().info(
                    'Subject escape over: filming speed cap restored',
                    throttle_duration_sec=1.0,
                )

            self._escaping = escaping

        return escaping

    def _on_position_command(self, command: PositionCommand):
        setpoint = position_command_to_setpoint(
            command.position.x,
            command.position.y,
            command.position.z,
            command.yaw,
        )
        if setpoint is None:
            self.get_logger().warning('Dropped position command with non-finite values')

            return

        stamp_s = command.header.stamp.sec + command.header.stamp.nanosec * 1e-9
        position, _ = self._speed_limiter.limit(
            (setpoint.x, setpoint.y, setpoint.z),
            (command.velocity.x, command.velocity.y, command.velocity.z),
            stamp_s,
            self._filming,
            subject_closing=self._update_escape(stamp_s),
            speed_cap_mps=speed_cap_at(
                (setpoint.x, setpoint.y, setpoint.z),
                self._arc_speed_caps or [],
            ),
        )

        message = PoseStamped()
        message.header.stamp = command.header.stamp
        message.header.frame_id = 'map'
        message.pose.position.x = position[0]
        message.pose.position.y = position[1]
        message.pose.position.z = position[2]
        message.pose.orientation.x = setpoint.qx
        message.pose.orientation.y = setpoint.qy
        message.pose.orientation.z = setpoint.qz
        message.pose.orientation.w = setpoint.qw
        self._publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = PlannerSetpointAdapter()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
