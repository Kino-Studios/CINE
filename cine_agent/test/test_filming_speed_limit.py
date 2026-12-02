import math

import pytest
from cine_agent.setpoint_sender.filming_speed_limit import (
    FilmingSpeedLimiter,
    StampedPoint,
    SubjectEscapeLimits,
    approach_speed_cap,
    distance_left_to_entry_m,
    filming_cue_on,
    speed_cap_at,
    subject_closing_at,
    subject_is_closing,
)

MAX_SPEED_MPS = 0.45
MAX_ACCEL_MPS2 = 3.7
STEP_S = 0.05
ESCAPE_MAX_SPEED_MPS = 1.55
ESCAPE_RADIUS_M = 1.5
MIN_CLOSING_SPEED_MPS = 0.45
ESCAPE_LIMITS = SubjectEscapeLimits(
    radius_m=ESCAPE_RADIUS_M,
    max_estimate_age_s=0.5,
    min_closing_speed_mps=MIN_CLOSING_SPEED_MPS,
    velocity_window_s=1.0,
    min_velocity_estimates=3,
)
DRONE_POSITION = (0.0, 0.0, 1.5)


def _filming_step_speeds(limiter, targets, start_time_s):
    """Feeds one target per STEP_S while filming and returns each commanded step's speed."""

    previous_position, _ = limiter.limit((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), start_time_s, False)
    speeds = []

    for step_index, target in enumerate(targets, start=1):
        position, _ = limiter.limit(
            target,
            (0.0, 0.0, 0.0),
            start_time_s + step_index * STEP_S,
            True,
        )
        speeds.append(math.dist(position, previous_position) / STEP_S)
        previous_position = position

    return speeds


def test_commands_pass_through_untouched_when_not_filming():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    limiter.limit((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 10.0, False)

    position, velocity = limiter.limit((5.0, -3.0, 2.0), (2.0, 1.0, 0.5), 10.05, False)

    assert position == (5.0, -3.0, 2.0)
    assert velocity == (2.0, 1.0, 0.5)


def _trail_the_planner_while_filming(limiter):
    """Films for 1 s while the planner runs ahead at 1 m/s, leaving the command 0.55 m behind."""

    limiter.limit((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, True)

    for step in range(1, 21):
        position, _ = limiter.limit(
            (step * STEP_S, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            10.0 + step * STEP_S,
            True,
        )

    return position


# Batch db38: the baseline's command trailed the planner by 1.24 m when the filming window
# closed, and the release jumped it there in one step.
def test_command_trailing_the_planner_when_filming_ends_chases_it_instead_of_jumping():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    trailing_position = _trail_the_planner_while_filming(limiter)

    released_position, _ = limiter.limit((1.05, 0.0, 0.0), (1.0, 0.0, 0.0), 11.05, False)

    assert math.dist(released_position, trailing_position) <= ESCAPE_MAX_SPEED_MPS * STEP_S + 1e-9


# Run 07dd-02 (office): the planner reached its goal while filming, replanned from odometry and
# put its command 0.5-0.8 m behind the capped one; steering back to it walked the command
# backwards, braking the drone from 0.44 to 0.12 m/s and doubling filming jerk.
def test_planner_replanning_behind_the_command_while_filming_never_walks_it_backwards():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    _trail_the_planner_while_filming(limiter)
    previous_position, _ = limiter.limit((1.05, 0.0, 0.0), (1.0, 0.0, 0.0), 11.05, True)
    forward_steps_m = []

    for step in range(1, 21):
        position, _ = limiter.limit(
            (0.2 + 0.8 * step * STEP_S, 0.0, 0.0),
            (0.8, 0.0, 0.0),
            11.05 + step * STEP_S,
            True,
        )
        forward_steps_m.append(position[0] - previous_position[0])
        previous_position = position

    assert min(forward_steps_m) >= 0.0


# Batch day6 runs 6ec7-02 and 6ec7-04: after filming, the planner idled at its goal 1 m ahead
# of the trailing command and replanned from odometry; the chase kept its gap to the planner,
# so the command jumped 1.4 m with it, to a point 1 m behind the drone.
def test_planner_replanning_back_to_the_drone_during_the_chase_never_jumps_the_command():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    _trail_the_planner_while_filming(limiter)
    chasing_position, _ = limiter.limit((1.05, 0.0, 0.0), (1.0, 0.0, 0.0), 11.05, False)

    replanned_position, _ = limiter.limit((0.4, 0.0, 0.0), (0.0, 0.0, 0.0), 11.10, False)

    assert math.dist(replanned_position, chasing_position) <= ESCAPE_MAX_SPEED_MPS * STEP_S + 1e-9


# Batch 3252 (living room): a clearance-guard hold stopped the command while the planner ran on,
# so its command restarted 1.8 m ahead, crawling back towards the stopped one at 0.03 m/s. The
# command took that for a planner behind it and followed the crawl away for 9 s.
def test_command_stopped_by_a_hold_closes_on_a_planner_ahead_that_crawls_back():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    limiter.limit((0.0, 0.0, 1.4), (0.0, 0.0, 0.0), 10.0, True)

    for step in range(1, 81):
        position, _ = limiter.limit(
            (0.0, 1.8 - 0.03 * step * STEP_S, 1.4),
            (0.0, -0.03, 0.0),
            10.0 + step * STEP_S,
            True,
        )

    assert math.dist(position, (0.0, 1.8 - 0.03 * 80 * STEP_S, 1.4)) < 0.1


# Batch 3252: the planner idled 1-1.5 m ahead while filming, flipping its velocity sign every
# 0.3 s; the command switched between closing on it and following it back, a 3 Hz stop-go that
# tripled filming jerk.
def test_planner_ahead_flipping_its_velocity_never_walks_the_command_backwards():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    previous_position, _ = limiter.limit((0.0, 0.0, 1.4), (0.0, 0.0, 0.0), 10.0, True)
    forward_steps_m = []

    for step, planner_speed_mps in enumerate(([0.3] * 6 + [-0.3] * 6) * 3, start=1):
        position, _ = limiter.limit(
            (0.0, 1.5, 1.4),
            (0.0, planner_speed_mps, 0.0),
            10.0 + step * STEP_S,
            True,
        )
        forward_steps_m.append(position[1] - previous_position[1])
        previous_position = position

    assert min(forward_steps_m) >= 0.0


def test_released_command_follows_the_planner_exactly_once_it_catches_up():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    _trail_the_planner_while_filming(limiter)

    for step in range(1, 41):
        limiter.limit((1.0 + step * STEP_S, 0.0, 0.0), (1.0, 0.0, 0.0), 11.0 + step * STEP_S, False)

    position, _ = limiter.limit((8.0, 0.0, 0.0), (1.0, 0.0, 0.0), 13.05, False)

    assert position == (8.0, 0.0, 0.0)


def test_filming_step_never_exceeds_speed_cap_after_a_large_planner_jump():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)

    speeds = _filming_step_speeds(limiter, [(5.0, 0.0, 0.0)] * 20, start_time_s=10.0)

    assert max(speeds) * STEP_S <= MAX_SPEED_MPS * STEP_S + 1e-9


def test_filming_speed_change_never_exceeds_accel_cap():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    targets = [(5.0, 0.0, 0.0)] * 10 + [(-5.0, 0.0, 0.0)] * 10

    speeds = _filming_step_speeds(limiter, targets, start_time_s=10.0)
    speed_changes = [abs(later - earlier) for earlier, later in zip([0.0] + speeds, speeds)]

    assert max(speed_changes) <= MAX_ACCEL_MPS2 * STEP_S + 1e-9


def test_velocity_feed_forward_is_scaled_to_the_cap_by_vector_length():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    limiter.limit((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, False)

    _, velocity = limiter.limit((0.01, 0.01, 0.0), (0.4, 0.4, 0.0), 10.05, True)

    assert math.hypot(*velocity) == pytest.approx(MAX_SPEED_MPS)
    assert velocity[0] == pytest.approx(velocity[1])
    assert velocity[2] == 0.0


def test_subject_walking_at_drone_within_escape_radius_is_closing():
    assert subject_is_closing(
        DRONE_POSITION,
        (1.0, 0.0, 1.5),
        (-1.4, 0.0, 0.0),
        ESCAPE_RADIUS_M,
        MIN_CLOSING_SPEED_MPS,
    )


def test_subject_near_but_walking_away_is_not_closing():
    assert not subject_is_closing(
        DRONE_POSITION,
        (1.0, 0.0, 1.5),
        (1.4, 0.0, 0.0),
        ESCAPE_RADIUS_M,
        MIN_CLOSING_SPEED_MPS,
    )


def test_subject_walking_at_drone_outside_escape_radius_is_not_closing():
    assert not subject_is_closing(
        DRONE_POSITION,
        (2.0, 0.0, 1.5),
        (-1.4, 0.0, 0.0),
        ESCAPE_RADIUS_M,
        MIN_CLOSING_SPEED_MPS,
    )


def test_subject_drifting_slower_than_the_closing_threshold_is_not_closing():
    assert not subject_is_closing(
        DRONE_POSITION,
        (1.0, 0.0, 1.5),
        (-0.05, 0.0, 0.0),
        ESCAPE_RADIUS_M,
        MIN_CLOSING_SPEED_MPS,
    )


def test_fresh_estimates_of_subject_walking_at_drone_are_a_threat():
    recent_estimates = [
        StampedPoint(time_s=9.4, position=(1.40, 0.0, 1.5)),
        StampedPoint(time_s=9.7, position=(1.00, 0.0, 1.5)),
        StampedPoint(time_s=10.0, position=(0.58, 0.0, 1.5)),
    ]

    assert subject_closing_at(10.05, DRONE_POSITION, recent_estimates, ESCAPE_LIMITS)


def test_one_wild_estimate_of_a_standing_subject_is_no_threat():
    recent_estimates = [
        StampedPoint(time_s=9.1, position=(1.1, 0.0, 1.5)),
        StampedPoint(time_s=9.4, position=(1.1, 0.0, 1.5)),
        StampedPoint(time_s=9.7, position=(1.1, 0.0, 1.5)),
        StampedPoint(time_s=10.0, position=(0.8, 0.0, 1.5)),
    ]

    assert not subject_closing_at(10.05, DRONE_POSITION, recent_estimates, ESCAPE_LIMITS)


def test_stale_subject_estimate_is_no_threat():
    recent_estimates = [
        StampedPoint(time_s=9.4, position=(1.40, 0.0, 1.5)),
        StampedPoint(time_s=9.7, position=(1.00, 0.0, 1.5)),
        StampedPoint(time_s=10.0, position=(0.58, 0.0, 1.5)),
    ]

    assert not subject_closing_at(10.6, DRONE_POSITION, recent_estimates, ESCAPE_LIMITS)


def test_two_estimates_are_too_few_to_be_a_threat():
    recent_estimates = [
        StampedPoint(time_s=9.7, position=(1.00, 0.0, 1.5)),
        StampedPoint(time_s=10.0, position=(0.58, 0.0, 1.5)),
    ]

    assert not subject_closing_at(10.05, DRONE_POSITION, recent_estimates, ESCAPE_LIMITS)


def test_estimates_older_than_the_velocity_window_are_ignored():
    recent_estimates = [
        StampedPoint(time_s=8.0, position=(3.40, 0.0, 1.5)),
        StampedPoint(time_s=9.7, position=(1.00, 0.0, 1.5)),
        StampedPoint(time_s=10.0, position=(0.58, 0.0, 1.5)),
    ]

    assert not subject_closing_at(10.05, DRONE_POSITION, recent_estimates, ESCAPE_LIMITS)


def test_estimates_sharing_one_stamp_are_no_threat():
    recent_estimates = [
        StampedPoint(time_s=10.0, position=(1.40, 0.0, 1.5)),
        StampedPoint(time_s=10.0, position=(1.00, 0.0, 1.5)),
        StampedPoint(time_s=10.0, position=(0.58, 0.0, 1.5)),
    ]

    assert not subject_closing_at(10.05, DRONE_POSITION, recent_estimates, ESCAPE_LIMITS)


def test_unknown_drone_position_is_no_threat():
    recent_estimates = [
        StampedPoint(time_s=9.4, position=(1.40, 0.0, 1.5)),
        StampedPoint(time_s=9.7, position=(1.00, 0.0, 1.5)),
        StampedPoint(time_s=10.0, position=(0.58, 0.0, 1.5)),
    ]

    assert not subject_closing_at(10.05, None, recent_estimates, ESCAPE_LIMITS)


def _escape_step_lengths(limiter, target, step_count):
    """Seeds the limiter at the origin while filming, then escapes towards one distant target."""

    previous_position, _ = limiter.limit((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, True)
    lengths = []

    for step in range(1, step_count + 1):
        position, _ = limiter.limit(
            target,
            (4.0, 0.0, 0.0),
            10.0 + step * STEP_S,
            True,
            subject_closing=True,
        )
        lengths.append(math.dist(position, previous_position))
        previous_position = position

    return lengths, previous_position


def test_escape_moves_faster_than_the_filming_cap():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)

    lengths, _ = _escape_step_lengths(limiter, (5.0, 0.0, 0.0), 20)

    assert max(lengths) > 2.0 * MAX_SPEED_MPS * STEP_S


def test_escape_never_outruns_the_planner_speed_limit():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)

    lengths, _ = _escape_step_lengths(limiter, (5.0, 0.0, 0.0), 20)

    assert max(lengths) <= ESCAPE_MAX_SPEED_MPS * STEP_S + 1e-9


def test_escape_never_jumps_to_a_distant_planner_command():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)

    lengths, _ = _escape_step_lengths(limiter, (3.0, 0.0, 0.0), 1)

    assert lengths[0] <= ESCAPE_MAX_SPEED_MPS * STEP_S + 1e-9


def test_cap_holds_when_subject_is_not_closing():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    limiter.limit((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, True)

    position, _ = limiter.limit(
        (0.2, 0.0, 0.0),
        (4.0, 0.0, 0.0),
        10.05,
        True,
        subject_closing=False,
    )

    assert math.hypot(*position) <= MAX_SPEED_MPS * STEP_S + 1e-9


def test_cap_resumes_without_jump_after_escape_ends():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    lengths, escaped_position = _escape_step_lengths(limiter, (5.0, 0.0, 0.0), 10)

    resumed_position, _ = limiter.limit(
        (5.0, 0.0, 0.0),
        (4.0, 0.0, 0.0),
        10.0 + 11 * STEP_S,
        True,
        subject_closing=False,
    )

    assert math.dist(resumed_position, escaped_position) <= lengths[-1] + 1e-9
    assert resumed_position[0] > escaped_position[0]


def _capped_filming_step_lengths(limiter, speed_cap_mps, subject_closing=False):
    """Seeds the limiter at the origin while filming, then chases a distant target."""

    previous_position, _ = limiter.limit((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, True)
    lengths = []

    for step in range(1, 21):
        position, _ = limiter.limit(
            (5.0, 0.0, 0.0),
            (4.0, 0.0, 0.0),
            10.0 + step * STEP_S,
            True,
            subject_closing=subject_closing,
            speed_cap_mps=speed_cap_mps,
        )
        lengths.append(math.dist(position, previous_position))
        previous_position = position

    return lengths


def test_filming_step_never_exceeds_the_arc_points_speed_cap():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)

    lengths = _capped_filming_step_lengths(limiter, speed_cap_mps=0.2)

    assert max(lengths) <= 0.2 * STEP_S + 1e-9


def test_arc_speed_cap_above_the_filming_cap_keeps_the_filming_cap():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)

    lengths = _capped_filming_step_lengths(limiter, speed_cap_mps=1.0)

    assert max(lengths) <= MAX_SPEED_MPS * STEP_S + 1e-9


def test_escape_from_a_closing_subject_outruns_the_arc_speed_cap():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)

    lengths = _capped_filming_step_lengths(limiter, speed_cap_mps=0.2, subject_closing=True)

    assert max(lengths) > 0.2 * STEP_S + 1e-9


def test_speed_cap_comes_from_the_nearest_arc_point():
    rows = [0.0, 0.0, 1.0, 0.3, 2.0, 0.0, 1.0, 0.4]

    assert speed_cap_at((1.8, 0.1, 1.0), rows) == pytest.approx(0.4)


def test_no_arc_speed_caps_give_no_cap():
    assert speed_cap_at((1.8, 0.1, 1.0), []) is None


def test_baseline_framing_cue_alone_turns_filming_on():
    assert filming_cue_on(framing_active=False, baseline_framing_active=True)


def test_cinematic_framing_cue_alone_turns_filming_on():
    assert filming_cue_on(framing_active=True, baseline_framing_active=False)


def test_filming_is_off_when_neither_framing_cue_is_on():
    assert not filming_cue_on(framing_active=False, baseline_framing_active=False)


BRAKING_DECEL_MPS2 = 1.0
RESPONSE_LAG_S = 0.5


def test_approach_cap_at_the_filming_entry_is_the_filming_cap():
    assert approach_speed_cap(0.0, MAX_SPEED_MPS, BRAKING_DECEL_MPS2, RESPONSE_LAG_S) == (
        pytest.approx(MAX_SPEED_MPS)
    )


def test_approach_cap_lets_the_drone_brake_to_the_filming_cap_by_the_entry():
    distance_m = 1.2

    speed = approach_speed_cap(distance_m, MAX_SPEED_MPS, BRAKING_DECEL_MPS2, RESPONSE_LAG_S)

    # Distance lost to lag is the excess over the cap the drone carries before braking.
    lag_distance_m = (speed - MAX_SPEED_MPS) * RESPONSE_LAG_S
    braking_distance_m = (speed**2 - MAX_SPEED_MPS**2) / (2.0 * BRAKING_DECEL_MPS2)
    assert lag_distance_m + braking_distance_m == pytest.approx(distance_m)


def test_distance_left_to_the_entry_does_not_grow_back_once_the_drone_has_passed_it():
    # Living-room run fc29-00 passed the entry 0.27 m before the cue; the growing distance
    # loosened the approach cap and the drone started filming at 0.73 m/s.
    entry = (1.0, 0.0, 1.0)

    assert distance_left_to_entry_m((1.8, 0.0, 1.0), entry, closest_so_far_m=0.1) == (
        pytest.approx(0.1)
    )


def test_distance_left_to_the_entry_shrinks_as_the_drone_closes_in():
    entry = (1.0, 0.0, 1.0)

    assert distance_left_to_entry_m((0.4, 0.0, 1.0), entry, closest_so_far_m=0.9) == (
        pytest.approx(0.6)
    )


def test_distance_left_to_a_new_entry_is_the_straight_line_distance():
    assert distance_left_to_entry_m((0.0, 0.0, 1.0), (3.0, 4.0, 1.0), None) == pytest.approx(5.0)


def test_approach_cap_far_from_the_entry_is_above_cruise_speed():
    assert approach_speed_cap(10.0, MAX_SPEED_MPS, BRAKING_DECEL_MPS2, RESPONSE_LAG_S) > 2.0


def test_approach_cap_slows_commands_before_the_filming_cue():
    limiter = FilmingSpeedLimiter(MAX_SPEED_MPS, MAX_ACCEL_MPS2, ESCAPE_MAX_SPEED_MPS)
    previous_position, _ = limiter.limit((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 10.0, False)
    lengths = []

    for step in range(1, 21):
        position, _ = limiter.limit(
            (5.0, 0.0, 0.0),
            (4.0, 0.0, 0.0),
            10.0 + step * STEP_S,
            False,
            approach_cap_mps=0.6,
        )
        lengths.append(math.dist(position, previous_position))
        previous_position = position

    assert max(lengths) <= 0.6 * STEP_S + 1e-9
