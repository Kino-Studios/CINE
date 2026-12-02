import math

from cine_config.constants import WaypointParams
from geometry_msgs.msg import PointStamped, Vector3Stamped
from std_msgs.msg import Float32, Float32MultiArray

from ...cost_functions.subject_projection import CameraIntrinsics, camera_pixel_to_world

ARC_REBUILD_DISTANCE_M = 0.5


class SubjectEstimateJumpFilter:
    """Holds back an estimate that jumps from the accepted one until the jump persists.

    A jump is believed once `persistence_count` estimates in a row land far from the accepted
    estimate and near one another; any estimate near the accepted one starts the count again.
    """

    def __init__(self, jump_threshold_m, persistence_count):
        self.jump_threshold_m = float(jump_threshold_m)
        self.persistence_count = int(persistence_count)
        self.pending_estimate = None
        self.pending_count = 0

    def accepts(self, estimate, accepted_estimate):
        if (
            accepted_estimate is None
            or math.dist(estimate, accepted_estimate) <= self.jump_threshold_m
        ):
            self._forget_pending()

            return True

        if (
            self.pending_estimate is not None
            and math.dist(estimate, self.pending_estimate) <= self.jump_threshold_m
        ):
            self.pending_count += 1
        else:
            self.pending_count = 1

        self.pending_estimate = estimate

        if self.pending_count >= self.persistence_count:
            self._forget_pending()

            return True

        return False

    def _forget_pending(self):
        self.pending_estimate = None
        self.pending_count = 0


class DetectionMixin:
    subject_estimate_filter = None
    late_estimate_rebuild_tried = False

    def light_callback(self, msg: Vector3Stamped):
        if not self.light_avoidance_enabled:
            self.light_vector = None
            self.light_distance = None

            return

        vec = (float(msg.vector.x), float(msg.vector.y), float(msg.vector.z))
        self.light_vector = vec
        norm = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
        self.light_distance = norm if norm > 1e-6 else None

        try:
            self.cost_calculator.update_light_vector(msg)
        except AttributeError as error:
            self.get_logger().debug(f'light vector update skipped: {error}')

    def focus_depth_callback(self, msg: Float32):
        try:
            self.focus_depth_m = float(getattr(msg, 'data', None))
        except (TypeError, ValueError) as error:
            self.get_logger().warn(f'focus_depth_m nulled; bad Float32 data field: {error}')
            self.focus_depth_m = None

    def _is_published_target(self, stamp):
        last = self._last_published_target_stamp
        if last is None:
            return False

        return last.sec == stamp.sec and last.nanosec == stamp.nanosec

    def _publish_target_world(self):
        if not self.publish_subject_position:
            return

        target = self.target_world or self.last_target_world
        if target is None:
            return

        msg = PointStamped()
        stamp = self.get_clock().now().to_msg()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id
        msg.point.x = float(target[0])
        msg.point.y = float(target[1])
        msg.point.z = float(target[2])
        self.target_world_pub.publish(msg)
        self._last_published_target_stamp = stamp

    def target_world_callback(self, msg: PointStamped):
        if self._is_published_target(msg.header.stamp):
            self._last_published_target_stamp = None

            return

        try:
            p = msg.point
            estimate = (float(p.x), float(p.y), float(p.z))
        except (AttributeError, TypeError, ValueError) as error:
            self.get_logger().warn(f'target world parse failed: {error}')
            self.target_world = None
            self.last_target_world = None

            return

        if not self._subject_estimate_accepted(estimate):
            return

        self.target_world = estimate
        self.last_target_world = estimate

        if self.arc_center_world is not None and self.active_waypoints is not None:
            # Once the sequence flies an arc, re-anchoring would republish the static anchor
            # distance over the arc's, so the arc is either rebuilt whole or left as it is.
            if self._subject_left_arc_before_entry():
                self.get_logger().info(
                    f'Subject estimate moved '
                    f'{math.dist(self.target_world, self.arc_center_world):.2f} m from the arc '
                    f'centre before entry; rebuilding the arc',
                )
                self.dynamic_waypoints = None
                self.anchor_start_idx = None
                self.anchor_end_idx = None
                self._rebuild_active_with_detection()

            return

        previous_anchor_pair = (self.anchor_start_idx, self.anchor_end_idx)

        try:
            self._set_anchors(target_world=self.target_world)
        except (AttributeError, TypeError, ValueError, IndexError) as error:
            self.get_logger().warn(f'anchor update failed; nulling target world: {error}')
            self.target_world = None
            self.last_target_world = None

            return

        anchor_pair_moved = (self.anchor_start_idx, self.anchor_end_idx) != previous_anchor_pair
        if anchor_pair_moved and self._baseline_window_still_ahead():
            # The baseline's route is built once, often before the first estimate (pilot a606:
            # living-room seeds 100 and 102 never filmed), so its window follows the anchors here.
            self._update_framing_indices()

        if self._late_estimate_can_rebuild_static_route():
            # The subject wait gives up on the static route for good, so without this an
            # estimate seconds later never films (campaign e7a4-12: chair seen 2 s after).
            self.late_estimate_rebuild_tried = True
            self.get_logger().info('Subject estimate arrived after the wait; rebuilding the route')
            self.use_dynamic_waypoints = True
            self.dynamic_waypoints = None
            self._rebuild_active_with_detection()

    def _late_estimate_can_rebuild_static_route(self):
        if self.baseline_mode or self.late_estimate_rebuild_tried:
            return False

        if not getattr(self, 'subject_wait_timed_out', False):
            return False

        return self.active_waypoints is not None and not self.use_dynamic_waypoints

    def _baseline_window_still_ahead(self):
        if not self.baseline_mode or self.active_waypoints is None:
            return False

        if self.baseline_framing_active:
            return False

        return self.framing_start_idx is None or self.current_target_index < self.framing_start_idx

    def _subject_estimate_accepted(self, estimate):
        if (
            self.framing_active
            and self.arc_center_world is not None
            and math.dist(estimate, self.arc_center_world) > ARC_REBUILD_DISTANCE_M
        ):
            # The arc cannot be rebuilt mid-shot, so an estimate this far from its centre is
            # another object the detector's single box moved to (batch 316f: a side table for
            # 1.1 s), however long it persists; following it racks the lens off the subject.
            return False

        if self.subject_estimate_filter is None:
            self.subject_estimate_filter = SubjectEstimateJumpFilter(
                WaypointParams.SUBJECT_ESTIMATE_JUMP_THRESHOLD_M,
                WaypointParams.SUBJECT_ESTIMATE_JUMP_PERSISTENCE_COUNT,
            )

        accepted_estimate = self.target_world or self.last_target_world
        if self.subject_estimate_filter.accepts(estimate, accepted_estimate):
            return True

        self.get_logger().debug(
            f'Holding back a subject estimate {math.dist(estimate, accepted_estimate):.2f} m '
            f'from the accepted one ({self.subject_estimate_filter.pending_count} in a row)',
        )

        return False

    def _subject_left_arc_before_entry(self):
        if self.framing_active or self.framing_start_idx is None:
            return False

        if self.current_target_index >= self.framing_start_idx:
            return False

        return math.dist(self.target_world, self.arc_center_world) > ARC_REBUILD_DISTANCE_M

    def _parse_detection(self, msg: Float32MultiArray):
        if msg is None or msg.data is None:
            return None

        data = [float(x) for x in msg.data]
        if len(data) < 1:
            return None

        num_objects = int(round(data[0]))
        if num_objects >= 1 and len(data) >= 4:
            center_x = data[1]
            center_y = data[2]
            depth_m = data[3]
            if not (depth_m > 0.1 and math.isfinite(depth_m)):
                return None

            norm_x = None
            norm_y = None

            if len(data) >= 9:
                norm_x = data[7]
                norm_y = data[8]

            return {
                'center_x': center_x,
                'center_y': center_y,
                'depth': depth_m,
                'norm_x': norm_x,
                'norm_y': norm_y,
            }

        if len(data) >= 3:
            x_center = data[0]
            y_center = data[1]
            depth_m = data[2]
            if not (depth_m > 0.1 and math.isfinite(depth_m)):
                return None

            return {
                'center_x': x_center,
                'center_y': y_center,
                'depth': depth_m,
                'norm_x': x_center if 0.0 <= x_center <= 1.0 else None,
                'norm_y': y_center if 0.0 <= y_center <= 1.0 else None,
            }

        return None

    def _compute_object_world(self, detection):
        if detection is None:
            return None

        obj_depth = float(detection['depth'])
        norm_x = detection.get('norm_x', None)
        norm_y = detection.get('norm_y', None)
        if norm_x is not None and norm_y is not None:
            pixel_column = float(norm_x) * float(self.image_width)
            pixel_row = float(norm_y) * float(self.image_height)
        else:
            pixel_column = float(detection['center_x'])
            pixel_row = float(detection['center_y'])

        base_pos = self.current_pos if self.current_pos is not None else self.start_pos
        if base_pos is None or not (self.fx > 0 and self.fy > 0):
            return None, obj_depth

        center_world = camera_pixel_to_world(
            pixel_column,
            pixel_row,
            obj_depth,
            CameraIntrinsics(self.fx, self.fy, self.cx, self.cy),
            tuple(float(coordinate) for coordinate in base_pos),
            self.current_orientation_xyzw,
            (self.camera_mount_forward_m, 0.0, 0.0),
        )
        self.last_target_world = center_world

        return center_world, obj_depth

    def detection_callback(self, msg: Float32MultiArray):
        if self.baseline_mode:
            return

        now = self.get_clock().now()

        if self.object_detection_time is not None:
            elapsed = (now - self.object_detection_time).nanoseconds / 1e9
            if elapsed < self.DETECTION_DEBOUNCE:
                return

        parsed = self._parse_detection(msg)
        if parsed is None:
            return

        self.detected_object = parsed
        self.object_detection_time = now
        self.simulated_detection_active = False
        self.use_dynamic_waypoints = True
        self.pending_detection_merge = True
        target_world_pos, _ = self._compute_object_world(parsed)
        if target_world_pos is not None:
            self.target_world = target_world_pos
            self.last_target_world = target_world_pos

        self._publish_target_world()
        self._set_anchors(target_world=self.target_world)
        self._rebuild_active_with_detection()

    def _rebuild_active_with_detection(self):
        if self.start_pos is None or self.origin_offset is None:
            return

        use_dynamic = bool(self.use_dynamic_waypoints_on_detection)
        if use_dynamic:
            self.generate_cinematographic_waypoints()
            success = bool(self.last_cinematic_waypoints)
            self.use_dynamic_waypoints = success
            self.pending_detection_merge = not success

            if not success:
                self.get_logger().warn(
                    'Dynamic waypoints requested but unavailable; inserting anchor splicing',
                )
        else:
            self.use_dynamic_waypoints = False
            self.pending_detection_merge = True

        resume_phase = self._route_phase() if self.active_waypoints is not None else None
        self.active_waypoints = None
        self.waypoints_sent = False
        self.current_target_index = 0
        self.last_published_index = -1
        self._initialize_waypoint_sequence(resume_phase=resume_phase)
