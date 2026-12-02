import math

import pytest
from cine_agent.setpoint_sender.filming_speed_limit import StampedPoint
from cine_agent.setpoint_sender.yaw_shaping import (
    CameraYawSettings,
    YawLimits,
    YawRateLimiter,
    bearing_to,
    desired_yaw,
    held_subject_position,
    subject_weight,
)

STEP_S = 0.01
LIMITS = YawLimits(max_rate_rad_s=math.radians(40.0), max_accel_rad_s2=math.radians(75.0))
TRANSIT_LIMITS = YawLimits(max_rate_rad_s=math.radians(50.0), max_accel_rad_s2=math.radians(75.0))
SETTINGS = CameraYawSettings(
    filming_limits=LIMITS,
    transit_limits=TRANSIT_LIMITS,
    approach_blend_start_m=3.0,
    approach_blend_full_m=1.0,
    subject_estimate_max_age_s=20.0,
    face_subject_after_filming=True,
    max_step_s=0.1,
)


def _limited_track(start_yaw, target_yaw, duration_s, limits=LIMITS):
    limiter = YawRateLimiter(max_step_s=0.1)
    steps = round(duration_s / STEP_S)

    return [limiter.limit(start_yaw, 0.0, limits)] + [
        limiter.limit(target_yaw, step * STEP_S, limits) for step in range(1, steps + 1)
    ]


def _rates(track):
    return [
        math.remainder(after - before, math.tau) / STEP_S for before, after in zip(track, track[1:])
    ]


def test_turn_never_exceeds_rate_limit_or_acceleration_limit():
    track = _limited_track(0.0, math.radians(170.0), duration_s=10.0)
    rates_from_rest = [0.0] + _rates(track)
    accelerations = [
        (after - before) / STEP_S for before, after in zip(rates_from_rest, rates_from_rest[1:])
    ]

    assert max(abs(rate) for rate in rates_from_rest) <= LIMITS.max_rate_rad_s + 1e-9
    assert (
        max(abs(acceleration) for acceleration in accelerations) <= LIMITS.max_accel_rad_s2 + 1e-6
    )
    assert math.degrees(track[-1]) == pytest.approx(170.0, abs=0.5)


def test_turn_takes_the_short_way_across_plus_minus_180():
    track = _limited_track(math.radians(170.0), math.radians(-170.0), duration_s=5.0)
    rates = _rates(track)

    assert min(abs(math.degrees(yaw)) for yaw in track) >= 170.0 - 0.01
    assert all(-math.radians(0.1) <= rate <= LIMITS.max_rate_rad_s + 1e-9 for rate in rates)
    assert math.degrees(
        math.remainder(track[-1] - math.radians(-170.0), math.tau),
    ) == pytest.approx(0.0, abs=0.5)


def test_straight_approach_points_the_camera_at_the_subject_before_filming_starts():
    subject = (0.0, 3.0, 1.0)
    entry = (0.0, 0.0, 1.0)
    travel_heading = 0.0
    speed_mps = 0.5
    limiter = YawRateLimiter(max_step_s=0.1)
    position = (-6.0, 0.0, 1.0)
    time_s = 0.0
    yaw = None

    while position[0] < entry[0]:
        weight = subject_weight(False, False, math.dist(position, entry), SETTINGS)
        target = desired_yaw(travel_heading, position, subject, weight)
        yaw = limiter.limit(target, time_s, SETTINGS.transit_limits)
        time_s += STEP_S
        position = (position[0] + speed_mps * STEP_S, position[1], position[2])

    error_deg = math.degrees(math.remainder(yaw - bearing_to(position, subject), math.tau))
    assert abs(error_deg) <= 3.0, error_deg


def test_camera_holds_the_subject_bearing_after_filming_ends():
    subject = (-2.17, 2.81, 0.585)
    exit_heading = math.radians(351.0)
    limiter = YawRateLimiter(max_step_s=0.1)
    position = (-0.04, 3.62, 1.2)
    limiter.limit(bearing_to(position, subject), 0.0, LIMITS)
    errors_deg = []

    for step in range(1, 501):
        position = (position[0] + 0.4 * STEP_S * math.cos(exit_heading), position[1], position[2])
        weight = subject_weight(False, True, None, SETTINGS)
        yaw = limiter.limit(
            desired_yaw(exit_heading, position, subject, weight),
            step * STEP_S,
            LIMITS,
        )
        errors_deg.append(
            math.degrees(math.remainder(yaw - bearing_to(position, subject), math.tau)),
        )

    assert max(abs(error) for error in errors_deg) <= 3.0


def test_planner_yaw_is_kept_when_no_subject_estimate_is_held():
    assert desired_yaw(0.7, (0.0, 0.0, 1.0), None, 1.0) == 0.7


def test_subject_estimate_older_than_the_hold_age_is_not_used():
    estimates = [StampedPoint(time_s=1.0, position=(2.0, 0.0, 1.0))]

    assert (
        held_subject_position(estimates, 1.0 + SETTINGS.subject_estimate_max_age_s + 0.1, 20.0)
        is None
    )
    assert held_subject_position(estimates, 5.0, 20.0) == (2.0, 0.0, 1.0)
