"""Chooses where the camera points and limits how fast the commanded heading may turn.

EGO's trajectory server faces the subject only while the filming flag is on and limits only the
yaw rate, so its heading swings onto the subject late, away from it afterwards, and in full-rate
bursts that ArduCopter's own yaw slew limit then clips.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

from cine_agent.setpoint_sender.filming_speed_limit import StampedPoint, Vector

# Below this horizontal distance the bearing to the subject is dominated by estimate noise.
_MIN_BEARING_DISTANCE_M = 0.05


class YawLimits(NamedTuple):
    max_rate_rad_s: float
    max_accel_rad_s2: float


class CameraYawSettings(NamedTuple):
    filming_limits: YawLimits
    transit_limits: YawLimits
    approach_blend_start_m: float
    approach_blend_full_m: float
    subject_estimate_max_age_s: float
    face_subject_after_filming: bool
    max_step_s: float


def wrapped(angle_rad: float) -> float:
    return math.remainder(angle_rad, math.tau)


def _braking_rate(remaining_rad: float, max_accel_rad_s2: float, step_s: float) -> float:
    """Fastest rate from which accel-limited steps of step_s still stop within remaining_rad.

    Stopping from k*a*dt covers a*dt^2*k(k+1)/2; the continuous sqrt(2*a*d) overshoots a step."""

    rate_step = max_accel_rad_s2 * step_s
    steps_to_stop = (-1.0 + math.sqrt(1.0 + 8.0 * remaining_rad / (rate_step * step_s))) / 2.0

    return min(steps_to_stop * rate_step, remaining_rad / step_s)


class YawRateLimiter:
    def __init__(self, max_step_s: float):
        self._max_step_s = max_step_s
        self.yaw_rad: float | None = None
        self.rate_rad_s = 0.0
        self._last_stamp_s: float | None = None

    def limit(self, target_yaw_rad: float, stamp_s: float, limits: YawLimits) -> float:
        if self.yaw_rad is None:
            self.yaw_rad = wrapped(target_yaw_rad)
            self._last_stamp_s = stamp_s

            return self.yaw_rad

        elapsed_s = stamp_s - self._last_stamp_s
        self._last_stamp_s = stamp_s

        if elapsed_s <= 0.0:
            return self.yaw_rad

        step_s = min(elapsed_s, self._max_step_s)
        error_rad = wrapped(target_yaw_rad - self.yaw_rad)
        desired_rate = math.copysign(
            min(
                limits.max_rate_rad_s,
                _braking_rate(abs(error_rad), limits.max_accel_rad_s2, step_s),
            ),
            error_rad,
        )
        # A lower rate limit (filming starts mid-turn) is reached at the accel limit, not in a step.
        rate_change_limit = limits.max_accel_rad_s2 * step_s
        self.rate_rad_s += max(
            -rate_change_limit,
            min(rate_change_limit, desired_rate - self.rate_rad_s),
        )
        self.yaw_rad = wrapped(self.yaw_rad + self.rate_rad_s * step_s)

        return self.yaw_rad


def bearing_to(position: Vector, subject: Vector) -> float:
    return math.atan2(subject[1] - position[1], subject[0] - position[0])


def blend_angles(from_yaw_rad: float, to_yaw_rad: float, weight: float) -> float:
    return wrapped(from_yaw_rad + weight * wrapped(to_yaw_rad - from_yaw_rad))


def approach_weight(distance_to_entry_m: float, start_m: float, full_m: float) -> float:
    if distance_to_entry_m >= start_m:
        return 0.0

    if distance_to_entry_m <= full_m:
        return 1.0

    return (start_m - distance_to_entry_m) / (start_m - full_m)


def subject_weight(
    filming: bool,
    filmed_before: bool,
    distance_to_entry_m: float | None,
    settings: CameraYawSettings,
) -> float:
    """How far the camera turns from the planner's heading towards the subject, 0 to 1."""

    if filming or (filmed_before and settings.face_subject_after_filming):
        return 1.0

    if distance_to_entry_m is None:
        return 0.0

    return approach_weight(
        distance_to_entry_m,
        settings.approach_blend_start_m,
        settings.approach_blend_full_m,
    )


def desired_yaw(
    planner_yaw_rad: float,
    position: Vector,
    subject: Vector | None,
    weight: float,
) -> float:
    if subject is None or weight <= 0.0:
        return planner_yaw_rad

    if math.hypot(subject[0] - position[0], subject[1] - position[1]) < _MIN_BEARING_DISTANCE_M:
        return planner_yaw_rad

    return blend_angles(planner_yaw_rad, bearing_to(position, subject), weight)


def held_subject_position(
    recent_estimates: Sequence[StampedPoint],
    stamp_s: float,
    max_age_s: float,
) -> Vector | None:
    """Mean of the recent estimates, or None once the newest is older than max_age_s.

    The hold is long because the subject is only detected while in view, and the camera faces
    away from it for most of the approach.
    """

    if not recent_estimates:
        return None

    newest_time_s = max(estimate.time_s for estimate in recent_estimates)
    if stamp_s - newest_time_s > max_age_s:
        return None

    return tuple(
        sum(estimate.position[axis] for estimate in recent_estimates) / len(recent_estimates)
        for axis in range(3)
    )
