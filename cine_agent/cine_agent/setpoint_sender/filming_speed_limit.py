"""Hard speed and acceleration limit on the commanded position while the filming cue is on.

The planner only treats its speed limit as a soft cost, so its commands can outrun the cap; this
filter sits at the output and moves the command no faster than the cap allows.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

Vector = tuple[float, float, float]

_ZERO: Vector = (0.0, 0.0, 0.0)


def _scaled_to_length(vector: Vector, max_length: float) -> Vector:
    length = math.hypot(*vector)
    if length <= max_length:
        return vector

    return tuple(component * max_length / length for component in vector)


def _dot(first: Vector, second: Vector) -> float:
    return sum(
        first_component * second_component
        for first_component, second_component in zip(first, second, strict=True)
    )


class StampedPoint(NamedTuple):
    time_s: float
    position: Vector


class SubjectEscapeLimits(NamedTuple):
    radius_m: float
    max_estimate_age_s: float
    min_closing_speed_mps: float
    velocity_window_s: float
    min_velocity_estimates: int


def subject_is_closing(
    drone_position: Vector,
    subject_position: Vector,
    subject_velocity: Vector,
    radius_m: float,
    min_closing_speed_mps: float,
) -> bool:
    """True when the subject is within the 3D escape radius and moving towards the drone."""

    offset_to_drone = tuple(
        drone - subject for drone, subject in zip(drone_position, subject_position)
    )
    distance_m = math.hypot(*offset_to_drone)
    if distance_m >= radius_m:
        return False

    if distance_m == 0.0:
        return True

    closing_speed_mps = (
        sum(velocity * offset for velocity, offset in zip(subject_velocity, offset_to_drone))
        / distance_m
    )

    return closing_speed_mps > min_closing_speed_mps


def subject_velocity_fit(estimates: Sequence[StampedPoint]) -> Vector | None:
    """Least-squares velocity through the estimates, or None when their stamps never differ.

    A fit rather than the last two estimates, because one bad depth reading between two
    estimates a few tenths of a second apart reads as a subject moving at metres per second.
    """

    mean_time_s = sum(estimate.time_s for estimate in estimates) / len(estimates)
    time_spread = sum((estimate.time_s - mean_time_s) ** 2 for estimate in estimates)
    if time_spread <= 0.0:
        return None

    velocity = []

    for axis in range(3):
        mean_coordinate = sum(estimate.position[axis] for estimate in estimates) / len(estimates)
        covariance = sum(
            (estimate.time_s - mean_time_s) * (estimate.position[axis] - mean_coordinate)
            for estimate in estimates
        )
        velocity.append(covariance / time_spread)

    return tuple(velocity)


def subject_closing_at(
    command_time_s: float,
    drone_position: Vector | None,
    recent_estimates: Sequence[StampedPoint],
    limits: SubjectEscapeLimits,
) -> bool:
    """Whether the subject threatens the drone; missing, stale or too few estimates do not."""

    if drone_position is None or not recent_estimates:
        return False

    latest_estimate = max(recent_estimates, key=lambda estimate: estimate.time_s)
    if command_time_s - latest_estimate.time_s > limits.max_estimate_age_s:
        return False

    window_start_s = latest_estimate.time_s - limits.velocity_window_s
    windowed = [estimate for estimate in recent_estimates if estimate.time_s >= window_start_s]
    if len(windowed) < limits.min_velocity_estimates:
        return False

    subject_velocity = subject_velocity_fit(windowed)
    if subject_velocity is None:
        return False

    return subject_is_closing(
        drone_position,
        latest_estimate.position,
        subject_velocity,
        limits.radius_m,
        limits.min_closing_speed_mps,
    )


def filming_cue_on(framing_active: bool, baseline_framing_active: bool) -> bool:
    """Baseline runs hold `framing_active` off and cue filming on their own topic instead."""

    return framing_active or baseline_framing_active


def speed_cap_at(position: Vector, cap_rows: Sequence[float]) -> float | None:
    """The cap of the `cap_rows` point (x, y, z, cap) nearest `position`, or None if empty."""

    best_cap = None
    best_distance = math.inf

    for index in range(0, len(cap_rows) - 3, 4):
        distance = math.dist(position, cap_rows[index : index + 3])
        if distance < best_distance:
            best_distance = distance
            best_cap = float(cap_rows[index + 3])

    return best_cap


def distance_left_to_entry_m(
    position: Vector,
    entry: Vector,
    closest_so_far_m: float | None,
) -> float:
    """Distance to the filming entry, never growing back: once it grows, the drone passed it."""

    distance_m = math.dist(position, entry)

    if closest_so_far_m is None:
        return distance_m

    return min(closest_so_far_m, distance_m)


def approach_speed_cap(
    distance_to_entry_m: float,
    filming_speed_mps: float,
    braking_decel_mps2: float,
    response_lag_s: float,
) -> float:
    """Fastest approach that still slows to the filming cap by the entry: the lag run
    (v - cap) * `response_lag_s` plus braking (v^2 - cap^2) / (2 * decel) fits the distance."""

    decel_lag = braking_decel_mps2 * response_lag_s
    distance_m = max(0.0, distance_to_entry_m)

    return -decel_lag + math.sqrt(
        (decel_lag + filming_speed_mps) ** 2 + 2.0 * braking_decel_mps2 * distance_m,
    )


_CAUGHT_UP_M = 1e-6


class FilmingSpeedLimiter:
    def __init__(self, max_speed_mps: float, max_accel_mps2: float, escape_max_speed_mps: float):
        self._max_speed_mps = max_speed_mps
        self._escape_max_speed_mps = escape_max_speed_mps
        self._max_accel_mps2 = max_accel_mps2
        self._last_position: Vector | None = None
        self._last_step_velocity: Vector = _ZERO
        self._last_time_s: float | None = None
        self._trailing_planner = False
        self._gap_behind_planner: Vector | None = None
        self._last_planner_position: Vector | None = None
        self._closing_speed_mps = 0.0

    def limit(
        self,
        target_position: Vector,
        target_velocity: Vector,
        time_s: float,
        filming: bool,
        subject_closing: bool = False,
        speed_cap_mps: float | None = None,
        approach_cap_mps: float | None = None,
    ) -> tuple[Vector, Vector]:
        """The command moved no faster than the filming cap, or `approach_cap_mps` before the
        cue; `speed_cap_mps` only lowers either."""

        target_position = tuple(target_position)
        filming_speed_mps = self._max_speed_mps

        if speed_cap_mps is not None:
            filming_speed_mps = min(filming_speed_mps, speed_cap_mps)

        target_velocity = tuple(target_velocity)
        step_s = None if self._last_time_s is None else time_s - self._last_time_s

        approaching = not filming and approach_cap_mps is not None
        if approaching:
            filming_speed_mps = approach_cap_mps

        if not (filming or approaching) and self._trailing_planner:
            if step_s is None or step_s <= 0.0:
                return self._last_position, target_velocity

            position = self._closing_on_planner(target_position, step_s)
            self._last_position = position
            self._last_time_s = time_s

            return position, target_velocity

        if not (filming or approaching) or self._last_position is None:
            if step_s is not None and step_s > 0.0 and self._last_position is not None:
                self._last_step_velocity = tuple(
                    (target - last) / step_s
                    for target, last in zip(target_position, self._last_position)
                )

            self._last_position = target_position
            self._last_time_s = time_s

            if not (filming or approaching):
                return target_position, target_velocity

            return target_position, _scaled_to_length(target_velocity, filming_speed_mps)

        # While the subject closes in, the planner's speed limit is the way out. The capped
        # command trails the planner's by then, so it is chased at that speed, not jumped to.
        speed_limit_mps = self._escape_max_speed_mps if subject_closing else filming_speed_mps
        feed_forward = _scaled_to_length(target_velocity, speed_limit_mps)

        if step_s is None or step_s <= 0.0:
            # A repeated or out-of-order stamp gives no time to move in, so the command holds.
            return self._last_position, feed_forward

        step_velocity = self._step_velocity_towards(
            target_position,
            target_velocity,
            step_s,
            speed_limit_mps,
        )
        position = tuple(
            last + velocity * step_s for last, velocity in zip(self._last_position, step_velocity)
        )
        self._last_position = position
        self._last_step_velocity = step_velocity
        self._last_time_s = time_s
        self._trailing_planner = position != target_position
        self._gap_behind_planner = None
        self._last_planner_position = None

        return position, feed_forward

    def _closing_on_planner(self, target_position: Vector, step_s: float) -> Vector:
        # The cap left the command behind the planner: it closes the gap at most at the cap, braking
        # onto it, and a replan's jump (EGO restarts from odometry) re-measures the gap.
        planner_jumped = (
            self._last_planner_position is not None
            and math.dist(target_position, self._last_planner_position)
            > self._escape_max_speed_mps * step_s
        )
        self._last_planner_position = target_position

        if self._gap_behind_planner is None or planner_jumped:
            if self._gap_behind_planner is None:
                self._closing_speed_mps = 0.0

            self._gap_behind_planner = tuple(
                target - last
                for target, last in zip(target_position, self._last_position, strict=True)
            )

        gap_m = math.hypot(*self._gap_behind_planner)
        self._closing_speed_mps = min(
            self._max_speed_mps,
            math.sqrt(2.0 * self._max_accel_mps2 * gap_m),
            self._closing_speed_mps + self._max_accel_mps2 * step_s,
        )
        remaining_gap_m = gap_m - self._closing_speed_mps * step_s
        if remaining_gap_m <= _CAUGHT_UP_M:
            self._trailing_planner = False
            self._gap_behind_planner = None
            self._last_planner_position = None

            return target_position

        self._gap_behind_planner = _scaled_to_length(self._gap_behind_planner, remaining_gap_m)

        return tuple(
            target - gap
            for target, gap in zip(target_position, self._gap_behind_planner, strict=True)
        )

    def _step_velocity_towards(
        self,
        target_position: Vector,
        target_velocity: Vector,
        step_s: float,
        speed_limit_mps: float,
    ) -> Vector:
        offset = tuple(target - last for target, last in zip(target_position, self._last_position))
        distance = math.hypot(*offset)
        travel = self._last_step_velocity
        # Behind is judged by this command's own travel, not the planner's velocity: following a
        # planner that drifts back towards a stopped command walked the command away from it.
        planner_behind = _dot(offset, travel) < 0.0 and _dot(target_velocity, travel) > 0.0
        if planner_behind:
            # A replan from odometry can put the planner behind on the same heading; steering back
            # would reverse the drone, so the command runs on at its velocity until passed.
            desired_velocity = _scaled_to_length(target_velocity, speed_limit_mps)
        elif distance > 0.0:
            # Capping at the speed that can still stop at the target, and at the speed that
            # lands on it this step, keeps the command from overshooting a target it reaches.
            desired_speed = min(
                speed_limit_mps,
                math.sqrt(2.0 * self._max_accel_mps2 * distance),
                distance / step_s,
            )
            desired_velocity = tuple(component * desired_speed / distance for component in offset)
        else:
            desired_velocity = _ZERO

        velocity_change = _scaled_to_length(
            tuple(
                desired - last for desired, last in zip(desired_velocity, self._last_step_velocity)
            ),
            self._max_accel_mps2 * step_s,
        )
        changed_velocity = tuple(
            last + change for last, change in zip(self._last_step_velocity, velocity_change)
        )

        # The speed cap is the hard limit; when the drone enters filming faster than the cap,
        # it wins over the acceleration limit for that one step.

        return _scaled_to_length(changed_velocity, speed_limit_mps)
