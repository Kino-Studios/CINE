"""ROS 2 node that publishes cinematographic cost terms and orientation setpoints.

``CostFunctionCalculatorNode`` wraps ``CostCalculator`` as a timed ROS 2 node.
It subscribes to depth, detection, odometry, and light-vector topics; calls
``CostCalculator.calculate_cost()`` at a configurable rate; and publishes the
results as ``cine_msgs/CinematographyCosts`` on
``/cinematography/costs``.

Additional publishers
---------------------
/cinematography/focus_depth (std_msgs/Float32)
    Median depth of the subject bounding-box ROI, metres.
/cinematography/focus_center_depth (std_msgs/Float32)
    Depth at the detected subject centre pixel, metres.
/cinematography/focus_roi_depth_median (std_msgs/Float32)
    Median depth over the ROI window around the centre point, metres.
/cinematography/subject_position (geometry_msgs/PointStamped)
    Estimated world-frame position of the subject, back-projected from each new
    detection's centre pixel through the depth image and odometry nearest the
    detection's stamp, and stamped with that detection's time; at most one
    estimate per detection. frame_id matches the ``frame_id`` parameter
    (default ``"map"``).

Camera intrinsics are declared as node parameters (``camera_fx``, ``camera_fy``,
``camera_cx``, ``camera_cy``) and default to values from ``CinematographyParams``.
All depth values are in metres; angles in radians; positions in the ENU world
frame unless ``frame_id`` is overridden.
"""

import math

import rclpy
from cine_config.constants import CinematographyParams, LightAvoidanceParams
from geometry_msgs.msg import PointStamped, PolygonStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32

from cine_msgs.msg import CinematographyCosts

from .cost_calculator import CostCalculator
from .detection_pairing import DetectionPairer, PairedDetection, StampedHistory, stamp_seconds
from .subject_projection import CameraIntrinsics, camera_pixel_to_world

# The detector stamps a detection's box and centre with its camera frame's stamp.
SAME_FRAME_TOLERANCE_S = 1e-3
BOUNDING_BOX_HISTORY_LENGTH = 10


class CostFunctionCalculatorNode(Node):
    def __init__(self):
        super().__init__('cost_function_calculator')
        self.params = CinematographyParams()
        self.light_avoidance_enabled = bool(
            self.declare_parameter('light_avoidance_enabled', LightAvoidanceParams.ENABLED).value,
        )
        # CostCalculator declares these too, but skips any the node declared first.
        self.declare_parameter('camera_fx', self.params.CAMERA_FX)
        self.declare_parameter('camera_fy', self.params.CAMERA_FY)
        self.declare_parameter('camera_cx', self.params.CAMERA_CX)
        self.declare_parameter('camera_cy', self.params.CAMERA_CY)
        self.declare_parameter('camera_mount_forward_m', self.params.CAMERA_MOUNT_TRANSLATION_M[0])
        self._framing_active = False
        self.cost_calculator = CostCalculator(self)
        self.cost_calculator.update_framing_active(self._framing_active)
        self._detection_pairer = DetectionPairer()
        self._bounding_boxes = StampedHistory(max_length=BOUNDING_BOX_HISTORY_LENGTH)
        self.declare_parameter('frame_id', 'map')

        self.declare_parameter('image_width', self.params.IMAGE_WIDTH)
        self.declare_parameter('image_height', self.params.IMAGE_HEIGHT)
        self.declare_parameter('depth_topic', self.params.DEPTH_TOPIC)
        self.declare_parameter('center_topic', self.params.CENTER_TOPIC)
        self.declare_parameter('bbox_topic', self.params.BBOX_TOPIC)
        self.declare_parameter('dimensions_topic', self.params.DIMENSIONS_TOPIC)
        self.declare_parameter('odom_topic', self.params.ODOM_TOPIC)
        self.declare_parameter('light_vector_topic', self.params.LIGHT_VECTOR_TOPIC)
        self.declare_parameter('image_topic', self.params.IMAGE_TOPIC)
        self.declare_parameter('publish_topic', '/cinematography/costs')
        self.declare_parameter('publish_rate_hz', 10.0)

        depth_topic = str(self.get_parameter('depth_topic').value)
        center_topic = str(self.get_parameter('center_topic').value)
        bbox_topic = str(self.get_parameter('bbox_topic').value)
        dimensions_topic = str(self.get_parameter('dimensions_topic').value)
        odom_topic = str(self.get_parameter('odom_topic').value)
        light_vector_topic = str(self.get_parameter('light_vector_topic').value)
        publish_topic = str(self.get_parameter('publish_topic').value)
        publish_rate_hz = float(self.get_parameter('publish_rate_hz').value)

        self._depth_sub = self.create_subscription(Image, depth_topic, self._depth_cb, 10)
        self._center_sub = self.create_subscription(
            PolygonStamped,
            center_topic,
            self._center_cb,
            10,
        )
        self._bbox_sub = self.create_subscription(PolygonStamped, bbox_topic, self._bbox_cb, 10)
        self._dims_sub = self.create_subscription(
            PolygonStamped,
            dimensions_topic,
            self._dims_cb,
            10,
        )
        self._odom_sub = self.create_subscription(Odometry, odom_topic, self._odom_cb, 10)

        if self.light_avoidance_enabled:
            self._light_sub = self.create_subscription(
                Vector3Stamped,
                light_vector_topic,
                self._light_cb,
                10,
            )
            # The lighting term scales by the saturated share of the camera frame; without
            # the colour image that share is always 0.
            self._image_sub = self.create_subscription(
                Image,
                str(self.get_parameter('image_topic').value),
                self._image_cb,
                10,
            )
        else:
            self._light_sub = None
            self._image_sub = None

        self._pub = self.create_publisher(CinematographyCosts, publish_topic, 10)
        self._focus_depth_pub = self.create_publisher(Float32, '/cinematography/focus_depth', 10)
        self._focus_center_depth_pub = self.create_publisher(
            Float32,
            '/cinematography/focus_center_depth',
            10,
        )
        self._focus_roi_depth_pub = self.create_publisher(
            Float32,
            '/cinematography/focus_roi_depth_median',
            10,
        )
        self._target_world_pub = self.create_publisher(
            PointStamped,
            '/cinematography/subject_position',
            10,
        )
        self._timer = self.create_timer(1.0 / max(1.0, publish_rate_hz), self._tick)
        self._framing_sub = self.create_subscription(
            Bool,
            '/cinematography/framing_active',
            self._framing_cb,
            10,
        )

    def _depth_cb(self, msg: Image):
        try:
            from cv_bridge import CvBridge, CvBridgeError
        except ImportError:
            self.get_logger().warn('cv_bridge unavailable; skipping depth update')

            return

        try:
            bridge = getattr(self, '_bridge', None)
            if bridge is None:
                bridge = CvBridge()
                self._bridge = bridge

            depth = bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
            self.cost_calculator.update_depth_image(depth)
            self._detection_pairer.add_depth_image(stamp_seconds(msg.header.stamp), depth)
            self._publish_paired_estimate()
        except CvBridgeError as error:
            self.get_logger().warn(f'depth image conversion failed: {error}')

            return

    def _image_cb(self, msg: Image):
        try:
            from cv_bridge import CvBridge, CvBridgeError
        except ImportError:
            self.get_logger().warn('cv_bridge unavailable; skipping colour image update')

            return

        try:
            bridge = getattr(self, '_bridge', None)
            if bridge is None:
                bridge = CvBridge()
                self._bridge = bridge

            self.cost_calculator.update_bgr_image(
                bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'),
            )
        except CvBridgeError as error:
            self.get_logger().warn(f'colour image conversion failed: {error}')

    def _center_cb(self, msg: PolygonStamped):
        self.cost_calculator.update_center_point(msg)
        self._detection_pairer.add_detection(stamp_seconds(msg.header.stamp), msg)
        self._publish_paired_estimate()

    def _bbox_cb(self, msg: PolygonStamped):
        self.cost_calculator.update_bounding_box(msg)
        self._bounding_boxes.add(stamp_seconds(msg.header.stamp), msg)

    def _dims_cb(self, msg: PolygonStamped):
        self.cost_calculator.update_dimensions(msg)

    def _odom_cb(self, msg: Odometry):
        self.cost_calculator.update_odometry(msg)
        self._detection_pairer.add_odometry(stamp_seconds(msg.header.stamp), msg)
        self._publish_paired_estimate()

    def _publish_paired_estimate(self):
        # Pairing on arrival rather than on the 10 Hz tick keeps up to 0.1 s of waiting out of
        # the estimate's age. The detector sends a frame's box before its centre, so the box
        # is already here when the centre completes a pair.
        paired = self._detection_pairer.take_paired()
        if paired is not None:
            self._publish_subject_estimate(paired, str(self.get_parameter('frame_id').value))

    def _light_cb(self, msg: Vector3Stamped):
        self.cost_calculator.update_light_vector(msg)

    def _framing_cb(self, msg: Bool):
        active = bool(msg.data) if msg is not None else False
        self._framing_active = active
        self.cost_calculator.update_framing_active(active)

    def _tick(self):
        self.cost_calculator.forget_stale_subject()
        now_msg = self.get_clock().now().to_msg()
        frame_id = str(self.get_parameter('frame_id').value)

        center_depth = self.cost_calculator.center_depth
        if center_depth is not None:
            msg = Float32()
            msg.data = float(center_depth)
            self._focus_center_depth_pub.publish(msg)

        roi_depth = self.cost_calculator.get_median_depth_roi()
        if roi_depth is not None:
            msg = Float32()
            msg.data = float(roi_depth)
            self._focus_roi_depth_pub.publish(msg)

        focus_depth = roi_depth if roi_depth is not None else center_depth
        if focus_depth is not None:
            msg = Float32()
            msg.data = float(focus_depth)
            self._focus_depth_pub.publish(msg)

        if self.cost_calculator.center_point is None:
            self.cost_calculator.update_target_world(None)

        self._publish_paired_estimate()

        result = self.cost_calculator.calculate_cost()
        if result is None:
            return

        msg = CinematographyCosts()
        msg.header.stamp = now_msg
        msg.header.frame_id = frame_id
        msg.light_cost = float(result.get('lighting_cost', 0.0))
        msg.framing_cost = float(result.get('framing_cost', 0.0))
        msg.smoothness_cost = float(result.get('smoothness_cost', 0.0))
        msg.distance_cost = float(result.get('distance_cost', 0.0))
        msg.total_cost = float(result.get('total_cost', 0.0))
        msg.yaw_setpoint = float(result.get('yaw_setpoint', 0.0))
        msg.has_cinematic_yaw = bool(result.get('has_cinematic_yaw', False))
        msg.pitch_setpoint = float(result.get('pitch_setpoint', 0.0))
        msg.roll_setpoint = float(result.get('roll_setpoint', 0.0))
        msg.yaw_error = float(result.get('yaw_error', 0.0))
        msg.pitch_error = float(result.get('pitch_error', 0.0))
        msg.roll_error = float(result.get('roll_error', 0.0))
        msg.actual_yaw = float(result.get('actual_yaw', 0.0))
        msg.actual_pitch = float(result.get('actual_pitch', 0.0))
        msg.actual_roll = float(result.get('actual_roll', 0.0))
        self.get_logger().debug(
            f'Attitude yaw(set={msg.yaw_setpoint:.2f}, act={msg.actual_yaw:.2f}), '
            f'pitch(set={msg.pitch_setpoint:.2f}, act={msg.actual_pitch:.2f}), '
            f'roll(set={msg.roll_setpoint:.2f}, act={msg.actual_roll:.2f})',
        )
        self._pub.publish(msg)

    def _publish_subject_estimate(self, paired: PairedDetection, frame_id: str):
        _, bounding_box = self._bounding_boxes.settled_closest(
            paired.stamp_s,
            SAME_FRAME_TOLERANCE_S,
        )
        depth_m = self.cost_calculator.subject_depth_in(
            paired.depth_image,
            paired.detection,
            bounding_box,
        )
        target_world = self._estimate_target_world_position(
            paired.detection,
            depth_m,
            paired.odometry,
        )
        if target_world is None:
            return

        self.cost_calculator.update_target_world(target_world)
        msg = PointStamped()
        msg.header.stamp = paired.detection.header.stamp
        msg.header.frame_id = frame_id
        msg.point.x = float(target_world[0])
        msg.point.y = float(target_world[1])
        msg.point.z = float(target_world[2])
        self._target_world_pub.publish(msg)

    def _estimate_target_world_position(
        self,
        center_point: PolygonStamped,
        depth_m: float | None,
        odometry: Odometry,
    ):
        if depth_m is None or not float(depth_m) > 0.0:
            return None

        if center_point is None or len(center_point.polygon.points) == 0:
            return None

        u = float(center_point.polygon.points[0].x)
        v = float(center_point.polygon.points[0].y)

        fx = float(self.get_parameter('camera_fx').value)
        fy = float(self.get_parameter('camera_fy').value)
        cx = float(self.get_parameter('camera_cx').value)
        cy = float(self.get_parameter('camera_cy').value)

        if fx <= 0.0 or fy <= 0.0:
            return None

        drone_pos = odometry.pose.pose.position
        drone_orientation = odometry.pose.pose.orientation
        mount_translation = self.params.CAMERA_MOUNT_TRANSLATION_M
        mount_offset = (
            float(self.get_parameter('camera_mount_forward_m').value),
            float(mount_translation[1]),
            float(mount_translation[2]),
        )

        subject_position = camera_pixel_to_world(
            u,
            v,
            float(depth_m),
            CameraIntrinsics(fx, fy, cx, cy),
            (float(drone_pos.x), float(drone_pos.y), float(drone_pos.z)),
            (
                float(drone_orientation.x),
                float(drone_orientation.y),
                float(drone_orientation.z),
                float(drone_orientation.w),
            ),
            mount_offset,
        )
        # A NaN or infinite estimate would send every reader of the topic to nowhere.
        if not all(math.isfinite(coordinate) for coordinate in subject_position):
            return None

        return subject_position


def main(args=None):
    rclpy.init(args=args)
    node = CostFunctionCalculatorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
