import math

from cine_config.constants import ClearanceGuardParams, WaypointParams
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import Bool

from ..pathing.goal_obstacle_clearance import goal_clear_of_obstacles
from ..pathing.path_builder import subject_body_clearance_m
from ..pathing.room_arc_mixin import BOUNDS_TOLERANCE_M
from ..pathing.smooth_reference import (
    build_smooth_reference_path,
    carrot_arc_length,
    carrot_due,
    point_at_arc_length,
    project_progress,
)


def push_goal_out_of_subject_floor(
    goal_world,
    subject_world,
    subject_radius_m,
    subject_height_m,
    clearance_floor_m,
):
    """`goal_world` moved level and straight away from the subject until the airframe clears
    the subject's body by `clearance_floor_m`; a goal already that clear is returned as it is.
    """

    goal_world = tuple(float(coordinate) for coordinate in goal_world)
    if (
        subject_body_clearance_m(goal_world, subject_world, subject_radius_m, subject_height_m)
        >= clearance_floor_m
    ):
        return goal_world

    reach_m = float(clearance_floor_m) + float(WaypointParams.ARC_AIRFRAME_RADIUS_M)
    above_head_m = max(0.0, goal_world[2] - float(subject_height_m))
    needed_horizontal_m = float(subject_radius_m) + math.sqrt(
        max(0.0, reach_m * reach_m - above_head_m * above_head_m),
    )
    offset_x = goal_world[0] - float(subject_world[0])
    offset_y = goal_world[1] - float(subject_world[1])
    horizontal_m = math.hypot(offset_x, offset_y)
    if horizontal_m < 1e-9:
        # Straight over the estimate every bearing is equally far from the body.
        offset_x, offset_y, horizontal_m = 1.0, 0.0, 1.0

    scale = needed_horizontal_m / horizontal_m

    return (
        float(subject_world[0]) + offset_x * scale,
        float(subject_world[1]) + offset_y * scale,
        goal_world[2],
    )


class WaypointSequencerMixin:
    # ego-planner's own goal-reached radius; 0.5 m min_goal_distance_m is wider than a short arc.
    ARC_REACH_FLOOR_M = 0.3

    def check_and_send_waypoints(self):
        if self.start_pos is not None and self.waypoints_sent:
            return

        if self.start_pos is not None and self.ready_time is not None:
            elapsed = (self.get_clock().now() - self.ready_time).nanoseconds / 1e9
            if elapsed >= self.STARTUP_DELAY or self.velocity_settled:
                if self.active_waypoints is None:
                    if not self.start_triggered:
                        if not self.start_trigger_hold_logged:
                            self.start_trigger_hold_logged = True
                            self.get_logger().info(
                                f'Holding goals until the start trigger on {self.start_trigger_topic}',
                            )

                        return

                    if self._waiting_for_subject_estimate():
                        return

                    self._initialize_waypoint_sequence()

                self._step_waypoint_sequence()

    def _waiting_for_subject_estimate(self):
        if (
            self.subject_wait_timeout_s <= 0.0
            or self.baseline_mode
            or self.target_world is not None
            or self.subject_wait_timed_out
        ):
            return False

        now = self.get_clock().now()

        if self.subject_wait_started is None:
            self.subject_wait_started = now
            self.get_logger().info(
                f'Holding goals until the subject estimate arrives (up to {self.subject_wait_timeout_s:.1f} s)',
            )

            return True

        waited_s = (now - self.subject_wait_started).nanoseconds / 1e9
        if waited_s < self.subject_wait_timeout_s:
            return True

        self.subject_wait_timed_out = True
        self.get_logger().warn(
            f'No subject estimate after {self.subject_wait_timeout_s:.1f} s; flying the static route without it',
        )

        return False

    def _should_scale_static_waypoints(self):
        return (
            self.waypoint_xy_scale != 1.0
            or self.waypoint_y_extra_scale != 1.0
            or self.waypoint_z_scale != 1.0
        )

    def _scaled_static_waypoints(self):
        waypoints = list(self.static_waypoints)

        if self._should_scale_static_waypoints():
            sx = self.waypoint_xy_scale
            sy = self.waypoint_xy_scale * self.waypoint_y_extra_scale
            sz = self.waypoint_z_scale
            waypoints = [(wp[0] * sx, wp[1] * sy, wp[2] * sz) for wp in waypoints]
            self.get_logger().debug(
                f'Scaling static path (count={len(self.static_waypoints)}): xy_scale={sx:.2f} y_extra={self.waypoint_y_extra_scale:.2f} z_scale={sz:.2f}',
            )

        return waypoints

    def _initialize_waypoint_sequence(self, resume_phase=None):
        if self.baseline_mode:
            waypoints_to_send = self._scaled_static_waypoints()
        else:
            if self.use_dynamic_waypoints and self.dynamic_waypoints is None:
                if (
                    self.detected_object is not None
                    or self.target_world is not None
                    or self.last_target_world is not None
                ):
                    self.get_logger().info('Generating dynamic waypoints for active path')
                    self.generate_cinematographic_waypoints()

                if self.dynamic_waypoints is None:
                    self.get_logger().warn(
                        'Dynamic waypoints unavailable; falling back to static path',
                    )
                    self.use_dynamic_waypoints = False

                    if self.detected_object is not None or self.target_world is not None:
                        self.pending_detection_merge = True

            if self.use_dynamic_waypoints and self.dynamic_waypoints is not None:
                waypoints_to_send = self.dynamic_waypoints
            else:
                waypoints_to_send = self._scaled_static_waypoints()

            if (
                (not self.use_dynamic_waypoints)
                and self.pending_detection_merge
                and self.detected_object is not None
            ):
                waypoints_to_send = self._merge_framing_with_static(
                    waypoints_to_send,
                    self.detected_object,
                )
                self.pending_detection_merge = False
            elif self.simulate_object and (not self.use_dynamic_waypoints):
                waypoints_to_send = self._insert_simulated_object_orbit(waypoints_to_send)

        origin = self.origin_offset if self.origin_offset is not None else (0.0, 0.0, 0.0)
        flies_room_arc = (
            not self.baseline_mode
            and self.use_dynamic_waypoints
            and self.dynamic_waypoints is not None
            and getattr(self, 'room_arc', None) is not None
        )
        # The baseline flies the mission file as written; its anchors only mark the scored window.
        if not flies_room_arc and not self.baseline_mode:
            waypoints_to_send = self._remove_anchor_points_from_waypoints(
                waypoints_to_send,
                origin=origin,
            )

        dedup_min_sep = self.min_waypoint_separation_m

        if self.use_dynamic_waypoints and self.dynamic_waypoints is not None:
            blend_gap = max(0.02, float(self.bezier_blend_length_m) * 0.5)
            dedup_min_sep = min(self.min_waypoint_separation_m, blend_gap)

        waypoints_to_send = self._deduplicate_waypoints(
            waypoints_to_send,
            min_separation=dedup_min_sep,
        )

        self.active_waypoints = self._limit_consecutive_waypoint_jumps(waypoints_to_send)

        self.viz_data['static_world'] = [self._rel_to_world(wp) for wp in self.active_waypoints]

        self.current_target_index = 0
        self.last_published_index = -1
        self.last_progress_time = None
        self.last_progress_dist = None
        self.waypoints_sent = False
        self._update_framing_indices()

        if not self.baseline_mode:
            self._insert_focus_entry_waypoints()
            self._update_framing_indices()

        if resume_phase is not None and self.current_pos is not None and self.active_waypoints:
            self.current_target_index = self._resume_index_after_rebuild(resume_phase)
            self.get_logger().info(
                f'Route rebuilt mid-flight ({resume_phase}); resuming at waypoint '
                f'{self.current_target_index}/{len(self.active_waypoints) - 1}',
            )

        framing_active = self._framing_window_open()
        self._publish_framing_states(framing_active)

        if resume_phase is None and self.current_pos is not None and self.active_waypoints:
            skipped = 0
            min_start_threshold = max(
                self._current_distance_threshold(),
                float(self.min_first_waypoint_distance_m),
            )

            while self.current_target_index < len(self.active_waypoints):
                if (
                    self.framing_start_idx is not None
                    and self.current_target_index >= self.framing_start_idx
                ):
                    break

                target_world = self._rel_to_world(self.active_waypoints[self.current_target_index])
                dist = self._distance_to(target_world)
                threshold = min_start_threshold

                if self.current_target_index == 0:
                    threshold = min(threshold, max(dist * 0.9, self.PROGRESS_EPS_M))

                if dist > threshold:
                    break

                self.current_target_index += 1
                skipped += 1

            if skipped > 0:
                self.last_published_index = self.current_target_index - 1
                total_waypoints = (
                    len(self.active_waypoints) if self.active_waypoints is not None else 0
                )

                if self.framing_start_idx is not None and self.framing_end_idx is not None:
                    range_desc = f'{self.framing_start_idx}-{self.framing_end_idx}'
                else:
                    range_desc = 'unset'

                overshoot_note = ''

                if (
                    self.framing_start_idx is not None
                    and self.current_target_index > self.framing_start_idx
                ):
                    overshoot_note = ' [warn: skip may have jumped past framing start]'

                self.get_logger().warn(
                    f'Skipped {skipped} near waypoints at init; now at {self.current_target_index} '
                    f'(min_start_threshold={min_start_threshold:.2f}, framing range={range_desc}, total_waypoints={total_waypoints})'
                    f'{overshoot_note}',
                )

        self._reset_and_prefill_queue()

    def _route_phase(self):
        if self.framing_start_idx is None or self.current_target_index < self.framing_start_idx:
            return 'before_filming'

        if self.framing_end_idx is None or self.current_target_index <= self.framing_end_idx:
            return 'filming'

        return 'after_filming'

    def _resume_index_after_rebuild(self, route_phase):
        # Searching only the drone's own part of the route keeps a route that crosses itself
        # from snapping the drone back into the arc or ahead past it.
        first_index = 0
        last_index = len(self.active_waypoints) - 1

        if self.framing_start_idx is not None and self.framing_end_idx is not None:
            if route_phase == 'before_filming':
                last_index = self.framing_start_idx
            elif route_phase == 'filming':
                first_index = self.framing_start_idx
                last_index = self.framing_end_idx
            else:
                first_index = self.framing_end_idx

        if first_index >= last_index:
            return first_index

        nearest_segment = min(
            range(first_index, last_index),
            key=self._distance_to_route_segment,
        )

        return nearest_segment + 1

    def _distance_to_route_segment(self, segment_index):
        segment_start = self._rel_to_world(self.active_waypoints[segment_index])
        segment_end = self._rel_to_world(self.active_waypoints[segment_index + 1])
        direction = [end - start for start, end in zip(segment_start, segment_end)]
        length_squared = sum(component * component for component in direction)
        if length_squared < 1e-12:
            return math.dist(self.current_pos, segment_start)

        offset = [position - start for position, start in zip(self.current_pos, segment_start)]
        along = (
            sum(
                offset_component * direction_component
                for offset_component, direction_component in zip(offset, direction)
            )
            / length_squared
        )
        along = max(0.0, min(1.0, along))
        closest = [
            start + along * direction_component
            for start, direction_component in zip(segment_start, direction)
        ]

        return math.dist(self.current_pos, closest)

    def _limit_consecutive_waypoint_jumps(self, waypoints):
        if not waypoints or self.max_waypoint_jump_m <= 0:
            return waypoints

        out = [waypoints[0]]

        for wp in waypoints[1:]:
            prev = out[-1]
            dx = wp[0] - prev[0]
            dy = wp[1] - prev[1]
            dz = wp[2] - prev[2]
            dist = (dx * dx + dy * dy + dz * dz) ** 0.5
            if dist <= self.max_waypoint_jump_m:
                out.append(wp)
                continue

            steps = max(1, int(math.ceil(dist / self.max_waypoint_jump_m)))
            for s in range(1, steps + 1):
                t = s / steps
                out.append((prev[0] + t * dx, prev[1] + t * dy, prev[2] + t * dz))

        return out

    def _insert_focus_entry_waypoints(self):
        if (
            not self.active_waypoints
            or self.focus_entry_decel_waypoints <= 0
            or self.anchor_start_world is None
        ):
            return

        self._update_framing_indices()
        start_idx = self.framing_start_idx
        if start_idx is None or start_idx <= 0 or start_idx >= len(self.active_waypoints):
            return

        prev_wp = self.active_waypoints[start_idx - 1]
        entry_wp = self.active_waypoints[start_idx]
        inserts = []

        for i in range(self.focus_entry_decel_waypoints):
            t = (i + 1) / (self.focus_entry_decel_waypoints + 1)
            inserts.append(tuple(prev_wp[j] + t * (entry_wp[j] - prev_wp[j]) for j in range(3)))

        self.active_waypoints[start_idx:start_idx] = inserts
        self._update_framing_indices()

    def _deduplicate_waypoints(self, waypoints, min_separation=0.3):
        if not waypoints:
            return waypoints

        out = []
        prev = None

        for wp in waypoints:
            if prev is not None:
                dx = wp[0] - prev[0]
                dy = wp[1] - prev[1]
                dz = wp[2] - prev[2]
                if (dx * dx + dy * dy + dz * dz) ** 0.5 < min_separation:
                    continue

            out.append(wp)
            prev = wp

        return out

    def _remove_anchor_points_from_waypoints(self, waypoints, origin=None):
        if not waypoints:
            return waypoints

        anchors = []

        if self.anchor_start_world is not None:
            anchors.append(self.anchor_start_world)

        if self.anchor_end_world is not None:
            anchors.append(self.anchor_end_world)

        if not anchors:
            return waypoints

        if origin is None:
            origin = (0.0, 0.0, 0.0)

        normalized_anchors = [
            (float(a[0]) - origin[0], float(a[1]) - origin[1], float(a[2]) - origin[2])
            for a in anchors
        ]
        tolerance = max(
            0.01,
            min(
                float(self.min_waypoint_separation_m) * 0.5,
                float(self.bezier_blend_length_m) * 0.4 + 0.01,
            ),
        )

        def _is_anchor(wp):
            for anchor in normalized_anchors:
                if math.dist(wp, anchor) <= tolerance:
                    return True

            return False

        return [wp for wp in waypoints if not _is_anchor(wp)]

    def _framing_window_open(self):
        # The window runs from reaching the arc's first waypoint to reaching its last one.
        if self.framing_start_idx is None or self.framing_end_idx is None:
            return False

        target = self.current_target_index

        return self.framing_start_idx <= target - 1 and target <= self.framing_end_idx

    def _current_distance_threshold(self):
        radius = max(float(self.waypoint_radius_m), 0.001)

        if self._is_framing_idx(self.current_target_index):
            spacing = (
                float(self.arc_waypoint_spacing_m) if self.arc_waypoint_spacing_m > 0.0 else radius
            )

            if self.current_target_index in (self.framing_start_idx, self.framing_end_idx):
                # Reaching the entry cues filming, so reaching it early would start the shot off
                # the focus radius; leaving the exit early would end it a spacing short.
                return self.ARC_REACH_FLOOR_M

            spacing = min(spacing, self._spacing_from_previous_waypoint())

            return max(self.ARC_REACH_FLOOR_M, 0.9 * spacing)

        return max(radius, self.min_goal_distance_m)

    def _spacing_from_previous_waypoint(self):
        index = self.current_target_index
        if self.active_waypoints is None or index < 1 or index >= len(self.active_waypoints):
            return float('inf')

        return math.dist(self.active_waypoints[index], self.active_waypoints[index - 1])

    def _light_avoidance_weight(self) -> float:
        if (
            not self.light_avoidance_enabled
            or self.light_distance is None
            or self.light_influence_distance_m <= 0.0
        ):
            return 0.0

        weight = (
            self.light_influence_distance_m - self.light_distance
        ) / self.light_influence_distance_m
        weight = max(0.0, min(1.0, weight))

        return math.sqrt(weight)

    def _light_avoidance_yaw(self):
        if self.light_vector is None:
            return None

        dx, dy = float(self.light_vector[0]), float(self.light_vector[1])
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return None

        return math.atan2(-dy, -dx)

    def _blend_angles(self, base: float, target: float, weight: float) -> float:
        if weight <= 0.0:
            return base

        if weight >= 1.0:
            return target

        diff = ((target - base + math.pi) % (2.0 * math.pi)) - math.pi

        return base + diff * weight

    def _current_target_reached(self):
        if self.active_waypoints is None or self.current_pos is None:
            return False

        if self.current_target_index >= len(self.active_waypoints):
            return True

        target_world = self._waypoint_goal_world(self.current_target_index)

        return self._distance_to(target_world) <= self._current_distance_threshold()

    def _waypoint_goal_world(self, index):
        """Where waypoint `index` is sent and counted reached: out of the subject's floor and
        clear of mapped obstacles by the guard's margin.

        A carrot route keeps the goals it was laid through, so the drone flying its path meets
        the waypoint it is counted against; pushed again against a newer map, the two parted.
        """

        carrot_goals = getattr(self, 'carrot_waypoint_goals', None)
        if (
            carrot_goals is not None
            and self.carrot_goals_waypoints is self.active_waypoints
            and self._flies_carrot_route()
        ):
            return carrot_goals[index]

        return self._fresh_waypoint_goal_world(index)

    def _fresh_waypoint_goal_world(self, index):
        return self._goal_to_send(self._rel_to_world(self.active_waypoints[index]))

    def _goal_to_send(self, goal_world):
        return self._goal_clear_of_obstacles(self._goal_outside_subject_floor(goal_world))

    def _subject_clearance_floor_m(self):
        return float(WaypointParams.ARC_MIN_SUBJECT_CLEARANCE_M) + float(
            WaypointParams.ARC_SUBJECT_ESTIMATE_MARGIN_M,
        )

    def _goal_outside_subject_floor(self, goal_world):
        # The arc keeps this floor when it is scored, but a transit goal, or an arc built on an
        # older estimate, can still sit inside it. The baseline flies the mission file as written.
        subject_world = self.target_world or self.last_target_world
        if self.baseline_mode or subject_world is None:
            return goal_world

        return push_goal_out_of_subject_floor(
            goal_world,
            subject_world,
            *self._arc_subject_size(),
            self._subject_clearance_floor_m(),
        )

    def _fresh_goal_occupancy(self):
        """The clearance guard's occupancy map while it is fresh enough for the guard to use."""

        received_at = getattr(self, 'goal_occupancy_received_at', None)
        if received_at is None:
            return None

        age_s = (self.get_clock().now() - received_at).nanoseconds * 1e-9

        return self.goal_occupancy if age_s <= float(ClearanceGuardParams.MAP_STALE_S) else None

    def _goal_may_be_sent_to(self, point):
        if math.dist(point, self._clamp_waypoint_to_bounds(point)) > BOUNDS_TOLERANCE_M:
            return False

        subject_world = self.target_world or self.last_target_world
        if subject_world is None:
            return True

        return (
            subject_body_clearance_m(point, subject_world, *self._arc_subject_size())
            >= self._subject_clearance_floor_m()
        )

    def _goal_clear_of_obstacles(self, goal_world):
        # Every spline ending inside the guard's margin fails it, so the drone would hold there.
        # The baseline flies the mission file as written.
        occupancy = self._fresh_goal_occupancy()
        if self.baseline_mode or occupancy is None:
            return goal_world

        required_clearance_m = (
            float(ClearanceGuardParams.DRONE_RADIUS_M)
            + float(ClearanceGuardParams.CLEARANCE_MARGIN_M)
            + float(WaypointParams.GOAL_OBSTACLE_BUFFER_M)
        )
        cleared = goal_clear_of_obstacles(
            goal_world,
            occupancy.clearance_at,
            required_clearance_m,
            self._goal_may_be_sent_to,
            float(WaypointParams.GOAL_OBSTACLE_SEARCH_RADIUS_M),
            float(WaypointParams.GOAL_OBSTACLE_SEARCH_STEP_M),
        )
        if cleared is None:
            self.get_logger().warn(
                f'No goal within {float(WaypointParams.GOAL_OBSTACLE_SEARCH_RADIUS_M):.1f} m of '
                f'{tuple(round(coordinate, 2) for coordinate in goal_world)} clears obstacles by '
                f'{required_clearance_m:.2f} m; sending it unmoved',
                throttle_duration_sec=2.0,
            )

            return goal_world

        return cleared

    def _publish_framing_active(self, active):
        active = bool(active)
        if self.framing_active == active:
            return

        prev_idx = getattr(self, 'current_target_index', 0) or 0
        total_waypoints = len(self.active_waypoints) if self.active_waypoints is not None else 0

        if self.framing_start_idx is not None and self.framing_end_idx is not None:
            range_desc = f'{self.framing_start_idx}-{self.framing_end_idx}'
        else:
            range_desc = 'unset'

        if active:
            self.get_logger().info(
                f'FRAMING STARTED at waypoint {prev_idx} (range: {range_desc}, total_waypoints: {total_waypoints})',
            )
        else:
            self.get_logger().info(
                f'FRAMING ENDED at waypoint {prev_idx} (range was: {range_desc}, total_waypoints: {total_waypoints})',
            )

        msg = Bool()
        msg.data = active
        self.framing_active_pub.publish(msg)
        self.framing_active = active

    def _republish_framing_active(self):
        if self.active_waypoints is None:
            return

        msg = Bool()
        msg.data = bool(self.framing_active)
        self.framing_active_pub.publish(msg)

    def _publish_baseline_framing_active(self, active):
        active = bool(active)
        if self.baseline_framing_active == active:
            return

        self.get_logger().info(f'Baseline framing active state changed to {active}')
        msg = Bool()
        msg.data = active
        self.baseline_framing_pub.publish(msg)
        self.baseline_framing_active = active

    def _publish_filming_entry(self):
        """Where the filming window starts, so the setpoint adapter can slow the drone and turn
        the camera before the cue rather than after it. Sent again only when it moves.
        """

        if self.framing_start_idx is None:
            return

        entry = tuple(float(value) for value in self._waypoint_goal_world(self.framing_start_idx))
        if entry == self.filming_entry_sent:
            return

        message = PointStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.frame_id
        message.point.x, message.point.y, message.point.z = entry
        self.filming_entry_pub.publish(message)
        self.filming_entry_sent = entry

    def _publish_framing_states(self, framing_active):
        self._publish_filming_entry()

        if self.baseline_mode:
            self._publish_framing_active(False)
            self._publish_baseline_framing_active(framing_active)
        else:
            self._publish_framing_active(framing_active)
            self._publish_baseline_framing_active(False)

    def _add_goal_to_route_window(self, target_world, idx: int):
        goal = self._route_goal_pose(target_world, idx)
        self.route_goals_by_index[idx] = goal
        self.sent_waypoints_history.append(target_world)

        if idx == self.current_target_index:
            self.last_progress_time = self.get_clock().now()
            self.last_progress_dist = self._distance_to(target_world)
            self.stuck_attempts = 0

    def _route_goal_pose(self, target_world, idx: int):
        """The planner goal at `target_world`, facing the subject when `idx` is on the arc."""

        goal = PoseStamped()
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.header.frame_id = self.frame_id
        goal.pose.position.x = float(target_world[0])
        goal.pose.position.y = float(target_world[1])
        goal.pose.position.z = float(target_world[2])

        yaw = self.current_yaw

        if self._is_framing_idx(idx):
            look_at = self.last_target_world or self.target_world
            if look_at is not None:
                dx = float(look_at[0]) - float(target_world[0])
                dy = float(look_at[1]) - float(target_world[1])
                yaw = math.atan2(dy, dx)
        else:
            if self.light_avoidance_enabled:
                avoidance_weight = self._light_avoidance_weight()
                avoidance_yaw = self._light_avoidance_yaw()
                if avoidance_yaw is not None and avoidance_weight > 0.0:
                    blend = min(
                        1.0,
                        float(self.light_avoidance_gain) * (avoidance_weight + 0.25),
                    )
                    yaw = self._blend_angles(yaw, avoidance_yaw, blend)

        qw = math.cos(0.5 * yaw)
        qz = math.sin(0.5 * yaw)
        goal.pose.orientation.w = qw
        goal.pose.orientation.z = qz

        return goal

    def _init_carrot_route_state(self, enabled):
        self.carrot_route_enabled = bool(enabled)
        self.carrot_path = None
        self.carrot_waypoint_arc_lengths_m = ()
        self.carrot_progress_m = 0.0
        self.carrot_planner_progress_m = 0.0
        self.carrot_published_arc_length_m = None
        self.carrot_goal = None
        self.carrot_waypoint_goals = None
        self.carrot_goals_waypoints = None
        self.planner_reference_pos = None

    def _flies_carrot_route(self):
        return getattr(self, 'carrot_route_enabled', False) and not self.baseline_mode

    def _build_carrot_route(self):
        """Lays the smooth path through every waypoint and finds the drone's place on it."""

        waypoint_goals = [
            self._fresh_waypoint_goal_world(index) for index in range(len(self.active_waypoints))
        ]
        self.carrot_waypoint_goals = waypoint_goals
        self.carrot_goals_waypoints = self.active_waypoints
        # Before waypoint 0 is reached the drone flies from where it is, as the window did.
        starts_at_drone = self.current_target_index == 0
        path_points = [self.current_pos, *waypoint_goals] if starts_at_drone else waypoint_goals
        path = build_smooth_reference_path(
            path_points,
            float(WaypointParams.CARROT_PATH_SPACING_M),
        )
        waypoint_arc_lengths_m = (
            path.waypoint_arc_lengths_m[1:] if starts_at_drone else (path.waypoint_arc_lengths_m)
        )

        # Only the leg between the last reached waypoint and the next is searched, the one the
        # reach rule (or a rebuild's resume) put the drone on; a route that doubles back close
        # to itself cannot pull progress onto its other leg.
        next_index = min(self.current_target_index, len(waypoint_arc_lengths_m) - 1)
        leg_start_m = waypoint_arc_lengths_m[next_index - 1] if next_index >= 1 else 0.0
        self.carrot_path = path
        self.carrot_waypoint_arc_lengths_m = waypoint_arc_lengths_m
        self.carrot_progress_m = project_progress(
            path,
            self.current_pos,
            leg_start_m,
            waypoint_arc_lengths_m[next_index] - leg_start_m,
        )
        self.carrot_planner_progress_m = self.carrot_progress_m
        self.carrot_published_arc_length_m = None
        self.carrot_goal = None

    def _update_carrot_goal(self):
        path = self.carrot_path
        if path is None or self.current_pos is None:
            return

        self.carrot_progress_m = project_progress(
            path,
            self.current_pos,
            self.carrot_progress_m,
            float(WaypointParams.CARROT_PROGRESS_WINDOW_M),
        )
        planner_progress_m = self._planner_progress_m()
        arc_lengths_m = self.carrot_waypoint_arc_lengths_m
        next_index = min(self.current_target_index, len(arc_lengths_m) - 1)
        carrot_m = carrot_arc_length(
            path.length_m,
            planner_progress_m,
            float(WaypointParams.CARROT_LOOKAHEAD_M),
            arc_lengths_m[next_index],
        )
        published_m = self.carrot_published_arc_length_m
        # The sequence stops stepping once the last waypoint is reached, so this is the last
        # chance to send the true end; a carrot that crept short of it would stay short.
        route_finished = self.current_target_index >= len(arc_lengths_m)
        if route_finished:
            carrot_m = path.length_m

        sends_path_end = route_finished and (published_m is None or carrot_m > published_m)
        if not sends_path_end and not carrot_due(
            carrot_m,
            published_m,
            planner_progress_m,
            float(WaypointParams.CARROT_REPUBLISH_STEP_M),
            float(WaypointParams.CARROT_IDLE_GUARD_M),
        ):
            return

        # The carrot takes the heading of the waypoint it is heading for.
        heading_index = next(
            (index for index, arc_length_m in enumerate(arc_lengths_m) if arc_length_m >= carrot_m),
            len(arc_lengths_m) - 1,
        )
        carrot_world = point_at_arc_length(path, carrot_m)
        self.carrot_goal = self._route_goal_pose(carrot_world, heading_index)
        self.carrot_published_arc_length_m = carrot_m
        self.sent_waypoints_history.append(carrot_world)
        self._publish_carrot_route()

    def _passed_on_the_carrot_path(self, index, threshold_m):
        """Whether the drone, within `threshold_m` of the carrot path, is already past waypoint
        `index` along it. The carrot waits a lookahead past the next waypoint not yet reached,
        so a drone holding there on the path, past it, would otherwise wait until skipped.
        """

        if (
            not self._flies_carrot_route()
            or self.carrot_path is None
            or self.carrot_goals_waypoints is not self.active_waypoints
        ):
            return False

        progress_m = project_progress(
            self.carrot_path,
            self.current_pos,
            self.carrot_progress_m,
            float(WaypointParams.CARROT_PROGRESS_WINDOW_M),
        )
        off_path_m = math.dist(self.current_pos, point_at_arc_length(self.carrot_path, progress_m))
        # The arc's tight reach floor is about where filming starts, not about which leg the
        # drone is on; after a rebuild it flew the arc 0.69 m beside the path (office 6b34-00).
        # The progress search already stays within this window of the drone's own leg.
        off_path_tolerance_m = max(threshold_m, float(WaypointParams.CARROT_PROGRESS_WINDOW_M))

        return (
            progress_m >= self.carrot_waypoint_arc_lengths_m[index]
            and off_path_m <= off_path_tolerance_m
        )

    def _planner_progress_m(self):
        """How far along the path ego-planner's commanded position is. The drone trails that
        position, and a carrot laid ahead of the drone alone let the planner reach it, stop, and
        replan from the drone, snapping the command back.

        Never behind the drone, nor more than `CARROT_MAX_PLANNER_LEAD_M` ahead of it, so a
        clearance guard holding the drone still holds the carrot too.
        """

        if self.planner_reference_pos is None:
            return self.carrot_progress_m

        self.carrot_planner_progress_m = project_progress(
            self.carrot_path,
            self.planner_reference_pos,
            max(self.carrot_planner_progress_m, self.carrot_progress_m),
            float(WaypointParams.CARROT_PROGRESS_WINDOW_M),
        )

        lead_cap_m = self.carrot_progress_m + float(WaypointParams.CARROT_MAX_PLANNER_LEAD_M)

        return min(self.carrot_planner_progress_m, lead_cap_m)

    def _publish_carrot_route(self):
        # ego-planner keeps flying, without a replan, when a route starts at the goal it is
        # already flying to; only an idle planner plans again. So resending the same carrot
        # after a stall restarts a planner that stopped short and leaves a flying one alone.
        if self.carrot_goal is None:
            return

        route = Path()
        route.header.stamp = self.get_clock().now().to_msg()
        route.header.frame_id = self.frame_id
        position = self.carrot_goal.pose.position
        position.x, position.y, position.z = self._goal_to_send(
            (position.x, position.y, position.z),
        )
        route.poses = [self.carrot_goal]
        self.route_pub.publish(route)

    def _prefill_waypoint_queue(self):
        if self.active_waypoints is None or self.current_pos is None:
            return

        if self._flies_carrot_route():
            self._update_carrot_goal()

            return

        lookahead = self.WAYPOINT_LOOKAHEAD

        if self.use_dynamic_waypoints and self.dynamic_waypoints is not None:
            lookahead = self.dynamic_waypoint_lookahead

        lookahead = max(1, int(lookahead))
        lookahead = min(2, lookahead)
        window_grew = False

        while (
            self.last_published_index < len(self.active_waypoints) - 1
            and (self.last_published_index - self.current_target_index + 1) < lookahead
        ):
            next_idx = self.last_published_index + 1
            target_world = self._waypoint_goal_world(next_idx)
            self._add_goal_to_route_window(target_world, next_idx)
            self.last_published_index = next_idx
            window_grew = True

        if window_grew or self.route_window_start != self.current_target_index:
            self._publish_route_window()

    def _publish_route_window(self):
        # The planner replaces its queue with each route. Sending goals one at a time made it
        # append them, so the goals of every abandoned route stayed queued ahead of the new one.
        if self._flies_carrot_route():
            self._publish_carrot_route()

            return

        self.route_goals_by_index = {
            index: goal
            for index, goal in self.route_goals_by_index.items()
            if index >= self.current_target_index
        }

        self.route_window_start = self.current_target_index

        if not self.route_goals_by_index:
            return

        route = Path()
        route.header.stamp = self.get_clock().now().to_msg()
        route.header.frame_id = self.frame_id
        route.poses = [
            self.route_goals_by_index[index] for index in sorted(self.route_goals_by_index)
        ]
        # Queued goals were placed against the estimate of their time; this one may have moved.
        for goal in route.poses:
            position = goal.pose.position
            position.x, position.y, position.z = self._goal_to_send(
                (position.x, position.y, position.z),
            )

        self.route_pub.publish(route)

    def _reset_and_prefill_queue(self):
        if self.active_waypoints is None:
            return

        self.last_published_index = self.current_target_index - 1
        self.route_goals_by_index = {}

        if self._flies_carrot_route() and self.current_pos is not None and self.active_waypoints:
            self._build_carrot_route()

        self._prefill_waypoint_queue()

    def _step_waypoint_sequence(self):
        if self.active_waypoints is None or self.current_pos is None:
            self._publish_framing_states(False)

            return

        if self.current_target_index >= len(self.active_waypoints):
            self.waypoints_sent = True
            self._publish_framing_states(False)

            return

        framing_active = self._framing_window_open()
        self._publish_framing_states(framing_active)

        target_world = self._waypoint_goal_world(self.current_target_index)

        dx = self.current_pos[0] - target_world[0]
        dy = self.current_pos[1] - target_world[1]
        dz = self.current_pos[2] - target_world[2]
        dist = (dx * dx + dy * dy + dz * dz) ** 0.5
        threshold = self._current_distance_threshold()
        self.get_logger().debug(
            f'Waypoint {self.current_target_index} dist={dist:.3f} threshold={threshold:.3f}',
        )

        reached = dist <= threshold or self._passed_on_the_carrot_path(
            self.current_target_index,
            threshold,
        )
        now = self.get_clock().now()

        if self.last_progress_time is None:
            self.last_progress_time = now
            self.last_progress_dist = dist

        if dist < (self.last_progress_dist or 0.0) - self.PROGRESS_EPS_M:
            self.last_progress_time = now
            self.last_progress_dist = dist
        else:
            if self.enable_progress_skip:
                elapsed_stuck = (now - self.last_progress_time).nanoseconds / 1e9
                if elapsed_stuck >= self.PROGRESS_TIMEOUT_S and not reached:
                    # The planner idles once its own trajectory ends, even short of the goal;
                    # a fresh route makes it plan again from where the drone stopped.
                    if self.stuck_attempts < self.STALL_ROUTE_RESEND_ATTEMPTS:
                        self.stuck_attempts += 1
                        self.get_logger().warn(
                            f'No progress toward waypoint {self.current_target_index} for '
                            f'{elapsed_stuck:.1f}s at {dist:.2f} m; sending its route again',
                        )
                        self.last_progress_time = now
                        self._publish_route_window()

                        return

                    self.get_logger().warn(
                        f'No progress toward waypoint {self.current_target_index} for {elapsed_stuck:.1f}s; skipping it',
                    )
                    self.current_target_index += 1
                    self.last_progress_time = None
                    self.last_progress_dist = None
                    self.stuck_attempts = 0
                    self._prefill_waypoint_queue()

                    return

        if reached:
            total_waypoints = len(self.active_waypoints) if self.active_waypoints is not None else 0
            max_idx = max(total_waypoints - 1, 0)
            idx_label = f'{self.current_target_index}/{max_idx}'
            framing_tag = ' [FRAMING]' if framing_active else ''
            how_reached = '<=' if dist <= threshold else '>, passed on the path,'
            self.get_logger().info(
                f'Waypoint {idx_label} reached{framing_tag}: dist={dist:.3f} {how_reached} '
                f'threshold={threshold:.3f}',
            )
            self.current_target_index += 1
            self.last_progress_time = None
            self.last_progress_dist = None
            self.stuck_attempts = 0
            self._prefill_waypoint_queue()

            if self.current_target_index >= len(self.active_waypoints):
                self.waypoints_sent = True
                self._publish_framing_states(False)

            return

        self._prefill_waypoint_queue()
