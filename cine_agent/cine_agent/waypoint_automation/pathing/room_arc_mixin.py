"""The waypoint generator's side of the room-shaped filming arc.

Before the entry anchor the generator solves the arc from ego-planner's inflated occupancy
cloud (`room_arc_planning.py` explains how the cloud, flight bounds and camera views are
read). While flying it re-plans at a fixed rate, keeping the committed points. Whenever
no usable arc comes back it flies today's arc unchanged and logs the reason.
"""

import math
import time

import numpy
from cine_config.constants import WaypointParams
from std_msgs.msg import Float32MultiArray

from .arc_profile_solver import ArcProfileSettings, solve_arc_profile
from .room_arc_planning import (
    OccupancyMemory,
    RoomArcRosSettings,
    ViewHistory,
    approach_lead_time_s,
    arcs_differ,
    build_planning_field,
    committed_index,
    crop_to_region,
    exit_at_elevation,
    flight_box_wall_points,
    path_is_clear,
    planned_arc_from_profile,
    planning_region_half_m,
    point_cloud_xyz,
    speed_cap_rows,
    splice_arc,
    truncate_arc,
)

SHARED_BEARING_REASON = 'the anchors share a bearing around the subject'
BOUNDS_TOLERANCE_M = 1e-6


class RoomArcMixin:
    enable_room_arc = False
    room_arc = None
    room_arc_request = None
    occupancy_memory = None
    occupancy_received_s = None
    room_arc_settings = None
    room_arc_ros_settings = None
    camera_views = None
    arc_speed_caps_pub = None
    room_arc_logged_reason = None
    # The subject's size, set by the generator from the scenario; None keeps the configured one.
    arc_subject_radius_m = None
    arc_subject_height_m = None

    def _arc_subject_size(self):
        """(radius, height) in metres of the subject's body, a cylinder on the ground."""

        radius_m = self.arc_subject_radius_m
        if radius_m is None:
            radius_m = WaypointParams.ARC_SUBJECT_RADIUS_M

        height_m = self.arc_subject_height_m
        if height_m is None:
            height_m = WaypointParams.ARC_SUBJECT_HEIGHT_M

        return float(radius_m), float(height_m)

    def _init_room_arc_state(self, enabled):
        self.room_arc_ros_settings = RoomArcRosSettings.from_constants()
        subject_radius_m, subject_height_m = self._arc_subject_size()
        self.room_arc_settings = ArcProfileSettings.from_constants(
            subject_radius_m,
            subject_height_m,
        )
        self.camera_views = ViewHistory(self.room_arc_ros_settings.view_spacing_m)
        self.occupancy_memory = OccupancyMemory()
        self.enable_room_arc = bool(enabled)

    def _occupancy_callback(self, message):
        # ego-planner stamps this cloud with time zero, so its age is measured on arrival.
        self.occupancy_memory.update(point_cloud_xyz(message))
        self.occupancy_received_s = time.monotonic()

    def _record_camera_view(self):
        if self.camera_views is None or self.current_pos is None:
            return

        self.camera_views.record(self.current_pos, float(self.current_yaw or 0.0))

    def _fresh_occupancy_points(self):
        """(remembered points, None) while clouds arrive, or (None, why they cannot be used)."""

        if self.occupancy_received_s is None:
            return None, 'no occupancy cloud has arrived'

        age_s = time.monotonic() - self.occupancy_received_s
        if age_s > self.room_arc_ros_settings.occupancy_max_age_s:
            return None, f'the occupancy cloud is {age_s:.1f} s old'

        return self.occupancy_memory.points(), None

    def _flight_box(self):
        """Low and high corners of the space `_clamp_waypoint_to_bounds` leaves unchanged."""

        origin = self.origin_offset or (0.0, 0.0, 0.0)
        low = (
            self.world_bounds_min[0] + origin[0],
            self.world_bounds_min[1] + origin[1],
            max(self.world_bounds_min[2], self.min_altitude_m),
        )
        high_z = math.inf

        if self.enable_z_clamp:
            ceiling = (
                float(self.z_ceiling_override_m)
                if self.z_ceiling_override_m > 0.0
                else min(self.world_bounds_max[2], self.virtual_ceiling_m)
            )
            high_z = min(ceiling, self.max_altitude_m)

        high = (
            self.world_bounds_max[0] + origin[0],
            self.world_bounds_max[1] + origin[1],
            high_z,
        )

        return low, high

    def _arc_leaves_flight_bounds(self, points):
        return any(
            math.dist(point, self._clamp_waypoint_to_bounds(point)) > BOUNDS_TOLERANCE_M
            for point in points
        )

    def _planning_field(self, cloud_points, subject_center):
        """The solver's field: the cropped cloud, the flight-bound walls and recent views.

        The flight bounds are obstacle walls rather than a rejection after the solve, so the
        solver bends the arc inside them instead of losing it.
        """

        settings = self.room_arc_settings
        ros_settings = self.room_arc_ros_settings
        region_half_m = planning_region_half_m(settings)
        low, high = self._flight_box()
        walls = flight_box_wall_points(
            low,
            high,
            subject_center,
            settings.obstacle_floor_m,
            region_half_m,
        )
        cropped_cloud = crop_to_region(cloud_points, subject_center, region_half_m)
        obstacles = numpy.concatenate([cropped_cloud, walls])
        views = self.camera_views.views_near(
            subject_center,
            region_half_m + ros_settings.camera_max_range_m,
            ros_settings.max_views,
        )

        return build_planning_field(
            obstacles,
            subject_center,
            settings,
            ros_settings.occupancy_inflation_m,
            views,
            ros_settings,
        )

    def _solve_arc_between(
        self,
        entry,
        exit_anchor,
        subject_center,
        cloud_points,
        previous_profile,
    ):
        """(planned arc, None) when the solve gives a usable arc, else (None, why not)."""

        return self._solve_in_field(
            self._planning_field(cloud_points, subject_center),
            entry,
            exit_anchor,
            subject_center,
            previous_profile,
        )

    def _solve_in_field(self, field, entry, exit_anchor, subject_center, previous_profile):
        profile = solve_arc_profile(
            field,
            subject_center,
            entry,
            exit_anchor,
            self.room_arc_settings,
            previous_profile=previous_profile,
        )
        if not profile.feasible:
            return None, profile.reason

        planned = planned_arc_from_profile(
            profile,
            self.room_arc_ros_settings.minimum_goal_spacing_m,
        )
        if len(planned.points) < 2:
            return None, 'the feasible window holds a single arc point'

        if self._arc_leaves_flight_bounds(planned.points):
            return None, 'the arc leaves the flight bounds'

        return planned, None

    def _log_room_arc_fallback(self, reason, repeat=True):
        if not repeat and reason == self.room_arc_logged_reason:
            return

        self.room_arc_logged_reason = reason
        self.get_logger().warn(
            f'Room-shaped arc unavailable, flying the fixed-radius arc: {reason}',
        )

    def _solve_room_arc(self, entry, exit_anchor, subject_center):
        """The room-shaped arc between the anchors, or None to fly today's arc."""

        if not self.enable_room_arc:
            return None

        self.room_arc_request = (tuple(entry), tuple(exit_anchor), tuple(subject_center))
        cloud_points, reason = self._fresh_occupancy_points()
        planned = None

        if cloud_points is not None:
            planned, reason = self._solve_arc_between(
                entry,
                exit_anchor,
                subject_center,
                cloud_points,
                previous_profile=None,
            )

        if planned is None:
            self._log_room_arc_fallback(reason)

        return planned

    def _publish_room_arc(self, planned):
        """Record the flown room arc and publish its speed caps; empty for today's arc."""

        self.room_arc = planned

        if planned is not None:
            self.room_arc_logged_reason = None

        if self.arc_speed_caps_pub is None:
            return

        message = Float32MultiArray()
        message.data = speed_cap_rows(planned) if planned is not None else []
        self.arc_speed_caps_pub.publish(message)

    def _rebuild_route_with_room_arc(self, planned):
        self.generate_cinematographic_waypoints(planned_arc=planned)
        resume_phase = self._route_phase() if self.active_waypoints is not None else None
        self.active_waypoints = None
        self.waypoints_sent = False
        self.current_target_index = 0
        self.last_published_index = -1
        self._initialize_waypoint_sequence(resume_phase=resume_phase)

    def _replace_arc_if_changed(self, replacement):
        if replacement is None:
            return

        tolerance_m = self.room_arc_ros_settings.replan_change_tolerance_m
        if arcs_differ(replacement.points, self.room_arc.points, tolerance_m):
            self._rebuild_route_with_room_arc(replacement)

    def _room_arc_is_clear(self, cloud_points, subject_center):
        settings = self.room_arc_settings

        return path_is_clear(
            self._planning_field(cloud_points, subject_center),
            self.room_arc.points,
            settings.obstacle_floor_m,
            settings.dense_check_step_m,
        )

    def _todays_arc_within_horizon(self):
        arc = self.last_cinematic_waypoints
        if self.current_pos is None or not arc:
            return False

        ros_settings = self.room_arc_ros_settings
        lead_time_s = approach_lead_time_s(
            self.current_pos,
            arc[0],
            ros_settings.approach_speed_mps,
        )

        return lead_time_s <= ros_settings.committed_horizon_s

    def _replan_room_arc(self):
        """Re-solve the arc with the grown map, keeping the committed points.

        Before anything is committed the whole arc is re-solved; when none fits and the old
        arc is blocked now, today's arc is flown. Once the drone is close
        enough, the part after the committed points is re-solved only if the map now
        blocks it, and joined on; if it does not join, or no arc fits any more, the arc
        ends early at the last committed point. Today's arc is upgraded only before
        filming and outside the committed horizon, and nothing changes after filming.
        """

        if not self.enable_room_arc or self.room_arc_request is None:
            return

        phase = self._route_phase()
        if phase == 'after_filming':
            return

        entry, exit_anchor, subject_center = self.room_arc_request
        cloud_points, reason = self._fresh_occupancy_points()
        if cloud_points is None:
            self._log_room_arc_fallback(reason, repeat=False)

            return

        if self.room_arc is None:
            if phase == 'filming' or self._todays_arc_within_horizon():
                return

            planned, reason = self._solve_arc_between(
                entry,
                exit_anchor,
                subject_center,
                cloud_points,
                previous_profile=None,
            )
            if planned is None:
                self._log_room_arc_fallback(reason, repeat=False)

                return

            self._rebuild_route_with_room_arc(planned)

            return

        commit = None

        if self.current_pos is not None:
            commit = committed_index(
                self.room_arc,
                self.current_pos,
                self.room_arc_ros_settings.committed_horizon_s,
                on_arc=phase == 'filming',
                approach_speed_mps=self.room_arc_ros_settings.approach_speed_mps,
            )

        if commit is None:
            planned, _ = self._solve_arc_between(
                entry,
                exit_anchor,
                subject_center,
                cloud_points,
                previous_profile=self.room_arc.profile,
            )
            if planned is None and not self._room_arc_is_clear(cloud_points, subject_center):
                # Rebuilding with no arc solves again, logs why none fits and flies today's arc.
                self._rebuild_route_with_room_arc(None)

                return

            self._replace_arc_if_changed(planned)

            return

        if commit >= len(self.room_arc.points) - 1:
            return

        field = self._planning_field(cloud_points, subject_center)
        settings = self.room_arc_settings
        if path_is_clear(
            field,
            self.room_arc.points[commit:],
            settings.obstacle_floor_m,
            settings.dense_check_step_m,
        ):
            return

        commit_point = self.room_arc.points[commit]
        tail, reason = self._solve_in_field(
            field,
            commit_point,
            exit_at_elevation(exit_anchor, subject_center, commit_point),
            subject_center,
            previous_profile=self.room_arc.profile,
        )
        replacement = None

        if tail is not None:
            replacement = splice_arc(
                self.room_arc,
                commit,
                tail.profile,
                subject_center,
                self.room_arc_settings.angle_step_rad,
                self.room_arc_ros_settings.minimum_goal_spacing_m,
            )

        if replacement is None and reason != SHARED_BEARING_REASON:
            replacement = truncate_arc(self.room_arc, commit)

        self._replace_arc_if_changed(replacement)
