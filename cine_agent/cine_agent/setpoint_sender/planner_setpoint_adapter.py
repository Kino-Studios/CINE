import math

import rclpy
from cine_config.constants import CameraYawParams, CinematicConstraints, WaypointParams, config
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry
from quadrotor_msgs.msg import PositionCommand
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import Bool, Float32MultiArray

from cine_agent.cue_qos import LATCHED_CUE_QOS
from cine_agent.setpoint_sender.filming_speed_limit import (
    FilmingSpeedLimiter,
    StampedPoint,
    SubjectEscapeLimits,
    approach_speed_cap,
    distance_left_to_entry_m,
    filming_cue_on,
    speed_cap_at,
    subject_closing_at,
)
from cine_agent.setpoint_sender.setpoint_conversion import position_command_to_setpoint
from cine_agent.setpoint_sender.yaw_shaping import (
    CameraYawSettings,
    YawLimits,
    YawRateLimiter,
    desired_yaw,
    held_subject_position,
    subject_weight,
)


def camera_yaw_settings() -> CameraYawSettings:
    max_accel_rad_s2 = math.radians(CameraYawParams.MAX_ACCEL_DEG_S2)

    return CameraYawSettings(
        filming_limits=YawLimits(
            math.radians(CameraYawParams.FILMING_MAX_RATE_DEG_S),
            max_accel_rad_s2,
        ),
        transit_limits=YawLimits(
            math.radians(CameraYawParams.TRANSIT_MAX_RATE_DEG_S),
            max_accel_rad_s2,
        ),
        approach_blend_start_m=float(CameraYawParams.APPROACH_BLEND_START_M),
        approach_blend_full_m=float(CameraYawParams.APPROACH_BLEND_FULL_M),
        subject_estimate_max_age_s=float(CameraYawParams.SUBJECT_ESTIMATE_MAX_AGE_S),
        face_subject_after_filming=bool(CameraYawParams.FACE_SUBJECT_AFTER_FILMING),
        max_step_s=float(CameraYawParams.MAX_STEP_S),
    )


class PlannerSetpointAdapter(Node):
    def __init__(self):
        super().__init__('planner_setpoint_adapter')
        self.declare_parameter('drone_id', 0)
        self.declare_parameter(
            'odometry_topic',
            config.get('focus', 'subject_escape', 'odometry_topic'),
        )
        # The baseline turns this off so its heading stays the planner's, as flown before.
        self.declare_parameter('cinematic_yaw', True)
        drone_id = int(self.get_parameter('drone_id').value)
        self._cinematic_yaw = bool(self.get_parameter('cinematic_yaw').value)
        self._yaw_settings = camera_yaw_settings()
        self._yaw_limiter = YawRateLimiter(self._yaw_settings.max_step_s)
        self._filmed_before = False
        odometry_topic = str(self.get_parameter('odometry_topic').value)
        constraints = CinematicConstraints()
        self._speed_limiter = FilmingSpeedLimiter(
            constraints.FOCUS_MAX_VELOCITY_MPS,
            constraints.FOCUS_MAX_ACCEL_MPS2,
            float(config.get('focus', 'subject_escape', 'escape_max_speed_mps')),
        )
        self._filming = False
        self._framing_active = False
        self._baseline_framing_active = False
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
        self._filming_entry: tuple[float, float, float] | None = None
        self._closest_to_entry_m: float | None = None
        self._last_setpoint: tuple[float, float, float] | None = None
        self._approach_filming_speed_mps = constraints.FOCUS_MAX_VELOCITY_MPS
        self._approach_braking_decel_mps2 = float(
            config.get('focus', 'filming_approach', 'braking_decel_mps2'),
        )
        self._approach_response_lag_s = float(
            config.get('focus', 'filming_approach', 'response_lag_s'),
        )
        self._approach_slow_in_m = float(
            config.get('focus', 'filming_approach', 'slow_in_distance_m'),
        )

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
        self._framing_subscription = self.create_subscription(
            Bool,
            '/cinematography/framing_active',
            self._on_framing_active,
            LATCHED_CUE_QOS,
        )
        self._baseline_framing_subscription = self.create_subscription(
            Bool,
            '/cinematography/baseline_framing_active',
            self._on_baseline_framing_active,
            LATCHED_CUE_QOS,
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

        self._filming_entry_subscription = self.create_subscription(
            PointStamped,
            config.get('focus', 'filming_approach', 'entry_topic'),
            self._on_filming_entry,
            LATCHED_CUE_QOS,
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
        self._framing_active = bool(message.data)
        self._update_filming()

    def _on_baseline_framing_active(self, message: Bool):
        self._baseline_framing_active = bool(message.data)
        self._update_filming()

    def _update_filming(self):
        was_filming = self._filming
        self._filming = filming_cue_on(self._framing_active, self._baseline_framing_active)
        self._filmed_before = self._filmed_before or self._filming

        # A finished window's entry would otherwise slow the rest of the flight.
        if was_filming and not self._filming:
            self._filming_entry = None
            self._closest_to_entry_m = None

    def _on_filming_entry(self, message: PointStamped):
        entry = (message.point.x, message.point.y, message.point.z)
        if entry != self._filming_entry:
            self._closest_to_entry_m = None

        self._filming_entry = entry

    def _approach_cap_mps(self) -> float | None:
        # The cue fires on the drone reaching the entry, and the command runs up to a metre
        # ahead of it, so the drone's own distance is the one that counts.
        position = self._drone_position or self._last_setpoint
        if self._filming or self._filming_entry is None or position is None:
            return None

        self._closest_to_entry_m = distance_left_to_entry_m(
            position,
            self._filming_entry,
            self._closest_to_entry_m,
        )

        # The drone takes about 2 s to settle onto a slower command, so the command holds the
        # filming speed over the last stretch before the entry.

        return approach_speed_cap(
            max(0.0, self._closest_to_entry_m - self._approach_slow_in_m),
            self._approach_filming_speed_mps,
            self._approach_braking_decel_mps2,
            self._approach_response_lag_s,
        )

    def _camera_yaw(self, planner_yaw: float, position, stamp_s: float) -> float:
        if not self._cinematic_yaw:
            return planner_yaw

        distance_to_entry_m = (
            None
            if self._filming or self._filming_entry is None
            else math.dist(position, self._filming_entry)
        )
        weight = subject_weight(
            self._filming,
            self._filmed_before,
            distance_to_entry_m,
            self._yaw_settings,
        )
        subject = held_subject_position(
            self._recent_subject_estimates,
            stamp_s,
            self._yaw_settings.subject_estimate_max_age_s,
        )
        limits = (
            self._yaw_settings.filming_limits
            if self._filming
            else self._yaw_settings.transit_limits
        )

        return self._yaw_limiter.limit(
            desired_yaw(planner_yaw, position, subject, weight),
            stamp_s,
            limits,
        )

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
            approach_cap_mps=self._approach_cap_mps(),
        )
        self._last_setpoint = position
        sent = position_command_to_setpoint(
            *position,
            self._camera_yaw(command.yaw, position, stamp_s),
        )

        message = PoseStamped()
        message.header.stamp = command.header.stamp
        message.header.frame_id = 'map'
        message.pose.position.x = sent.x
        message.pose.position.y = sent.y
        message.pose.position.z = sent.z
        message.pose.orientation.x = sent.qx
        message.pose.orientation.y = sent.qy
        message.pose.orientation.z = sent.qz
        message.pose.orientation.w = sent.qw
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
