import dataclasses

import numpy as np
import pytest
from cine_eval.channels.focus import score_focus
from cine_eval.channels.result import OK, ChannelResult, unchecked
from cine_eval.gate import judge
from cine_eval.record import DRONE_TRUE, FRAMING_ACTIVE, SUBJECT_TRUE, FlightRecord, Stream
from cine_eval.score import RunScore
from cine_eval.settings import load_gate_thresholds, load_scoring_settings

THRESHOLDS = load_gate_thresholds()

HEALTHY_CLEARANCE = {
    'collision_free': 1.0,
    'min_static_clearance_m': 2.0,
    'min_subject_clearance_m': 3.0,
    'min_ground_clearance_m': 1.0,
    'min_clearance_m': 1.0,
}


def _ok(name, summary):
    return ChannelResult(name=name, status=OK, reason='', summary=summary)


def _score(
    clearance=None,
    mission=None,
    motion=None,
    focus=None,
    following=None,
    freshness=None,
):
    return RunScore(
        run_name='run',
        channels={
            'clearance': clearance or _ok('clearance', HEALTHY_CLEARANCE),
            'mission': mission or _ok('mission', {'completed': 1.0, 'aborted': 0.0}),
            'motion': motion or _ok('motion', {'peak_speed_mps': 0.3}),
            'focus': focus or _ok('focus', {'held_share': 0.9}),
            'following': following or _ok('following', {'max_setpoint_jump_m': 0.1}),
            'freshness': freshness or _ok('freshness', {'max_age_s': 0.05}),
        },
        settings=load_scoring_settings().as_dict(),
        provenance={},
    )


def _clearance(**changes):
    return _ok('clearance', {**HEALTHY_CLEARANCE, **changes})


def _clearance_without(*keys):
    return _ok(
        'clearance',
        {key: value for key, value in HEALTHY_CLEARANCE.items() if key not in keys},
    )


def _pose_stream(name, time, position):
    return Stream(
        name=name,
        frame_id='map',
        time=time,
        receive_time=time.copy(),
        fields={'position': np.tile(position, (len(time), 1))},
    )


def _judge(score, run_metadata=None):
    metadata = {'real_time_factor': 1.0} if run_metadata is None else run_metadata

    return judge(score, metadata, THRESHOLDS)


def test_healthy_run_is_pass():
    assert _judge(_score()).label == 'PASS'


def test_any_failure_makes_the_label_review():
    verdict = _judge(_score(mission=_ok('mission', {'completed': 0.0})))

    assert verdict.label == 'REVIEW'


def test_unchecked_channel_puts_its_rules_in_unchecked_not_failures():
    verdict = _judge(_score(freshness=unchecked('freshness', 'no stream')))

    assert 'data_age' in verdict.unchecked
    assert verdict.failures == ()


def test_unchecked_clearance_labels_run_review_not_pass():
    verdict = _judge(_score(clearance=unchecked('clearance', 'no drone_true')))

    assert verdict.failures == ()
    assert 'no_contact' in verdict.unchecked
    assert verdict.label == 'REVIEW'


def test_missing_subject_class_puts_subject_contact_check_in_unchecked():
    verdict = _judge(_score(clearance=_clearance_without('min_subject_clearance_m')))

    assert 'no_contact:subject' in verdict.unchecked
    assert 'min_clearance:subject' in verdict.unchecked
    assert verdict.label == 'REVIEW'


def test_missing_static_class_puts_static_contact_check_in_unchecked():
    verdict = _judge(_score(clearance=_clearance_without('min_static_clearance_m')))

    assert 'no_contact:static' in verdict.unchecked
    assert 'min_clearance:static' in verdict.unchecked
    assert verdict.label == 'REVIEW'


def test_contact_in_a_present_class_still_fails_when_another_class_is_missing():
    verdict = _judge(
        _score(
            clearance=_ok(
                'clearance',
                {'collision_free': 0.0, 'min_ground_clearance_m': -0.05, 'first_contact_s': 2.0},
            ),
        ),
    )

    assert verdict.failures[0] == (
        'no_contact: contact with ground (min -0.05 m < 0 m); first contact at 2.0 s'
    )


def test_contact_fails_the_gate():
    verdict = _judge(_score(clearance=_clearance(collision_free=0.0)))

    assert verdict.failures == ('no_contact: contact reported',)


def test_contact_failure_names_the_subject_class():
    verdict = _judge(
        _score(
            clearance=_clearance(
                collision_free=0.0,
                min_subject_clearance_m=-0.12,
                first_contact_s=12.3,
            ),
        ),
    )

    assert verdict.failures[0] == (
        'no_contact: contact with subject (min -0.12 m < 0 m); first contact at 12.3 s'
    )


def test_contact_failure_names_the_ground_class():
    verdict = _judge(_score(clearance=_clearance(collision_free=0.0, min_ground_clearance_m=-0.05)))

    assert verdict.failures[0] == 'no_contact: contact with ground (min -0.05 m < 0 m)'


def test_contact_failure_names_every_contacting_class():
    verdict = _judge(
        _score(
            clearance=_clearance(
                collision_free=0.0,
                min_static_clearance_m=-0.01,
                min_subject_clearance_m=-0.4,
                first_contact_s=5.0,
            ),
        ),
    )

    assert verdict.failures[0] == (
        'no_contact: contact with static (min -0.01 m < 0 m), subject (min -0.40 m < 0 m); '
        'first contact at 5.0 s'
    )


def test_slow_real_time_factor_is_review_when_the_check_is_on():
    thresholds = dataclasses.replace(THRESHOLDS, min_real_time_factor=0.9)

    verdict = judge(_score(), {'real_time_factor': 0.8}, thresholds)

    assert verdict.failures == ('real_time_factor: 0.80, below 0.90',)


def test_missing_real_time_factor_is_unchecked_when_the_check_is_on():
    thresholds = dataclasses.replace(THRESHOLDS, min_real_time_factor=0.9)

    verdict = judge(_score(), {}, thresholds)

    assert 'real_time_factor' in verdict.unchecked
    assert verdict.failures == ()


# The simulator's speed only shortens compute delay in simulated time, so it is reported as a
# limitation in the paper rather than judged.
def test_committed_gate_never_judges_the_real_time_factor():
    verdict = _judge(_score(), {'real_time_factor': 0.2})

    assert (verdict.label, 'real_time_factor' in verdict.unchecked) == ('PASS', False)


def test_too_close_to_the_subject_fails_min_subject_clearance():
    verdict = _judge(_score(clearance=_clearance(min_subject_clearance_m=0.2)))

    assert verdict.failures == ('min_subject_clearance: subject clearance 0.20 m, below 0.50 m',)


def test_speed_above_the_filming_cap_fails():
    verdict = _judge(_score(motion=_ok('motion', {'peak_speed_mps': 50.0})))

    assert verdict.failures[0].startswith('speed_cap_while_filming: peak speed 50.00 m/s')


def test_focus_whose_filming_never_started_fails_focus_held():
    focus = _ok(
        'focus',
        {
            'held_share': 0.0,
            'worst_deviation_m': None,
            'filming_s': 0.0,
            'target_m': None,
            'filming_started': False,
        },
    )

    verdict = _judge(_score(focus=focus))

    assert verdict.failures == ('focus_held: filming never started (start waypoint not reached)',)
    assert verdict.label == 'REVIEW'


def test_motion_whose_filming_never_started_leaves_the_speed_cap_unchecked():
    motion = _ok(
        'motion',
        {'peak_speed_mps': None, 'filming_s': 0.0, 'filming_started': False},
    )

    verdict = _judge(_score(motion=motion))

    assert 'speed_cap_while_filming' in verdict.unchecked
    assert verdict.failures == ()


def test_filmed_focus_and_motion_are_judged_on_their_values():
    focus = _ok('focus', {'held_share': 0.9, 'filming_started': True})
    motion = _ok('motion', {'peak_speed_mps': 0.3, 'filming_started': True})

    verdict = _judge(_score(focus=focus, motion=motion))

    assert verdict.label == 'PASS'
    assert verdict.unchecked == ()


def test_baseline_run_without_focus_target_is_not_failed_on_focus_held():
    time = np.arange(0.0, 10.0 + 1e-9, 0.02)
    streams = {
        DRONE_TRUE: _pose_stream(DRONE_TRUE, time, [3.0, 0.0, 1.0]),
        SUBJECT_TRUE: _pose_stream(SUBJECT_TRUE, time, [0.0, 0.0, 1.0]),
        FRAMING_ACTIVE: Stream(
            name=FRAMING_ACTIVE,
            frame_id='map',
            time=time,
            receive_time=time.copy(),
            fields={'active': np.ones(len(time), dtype=bool)},
        ),
    }
    baseline_run = {'focus_target_m': 1.0, 'launch_arguments': {'method': 'baseline'}}
    record = FlightRecord(streams=streams, metadata={'run': baseline_run})
    focus = score_focus(record, load_scoring_settings())

    verdict = _judge(_score(focus=focus), {'real_time_factor': 1.0, **baseline_run})

    assert verdict.failures == ()
    assert verdict.label == 'PASS'
    assert any(rule.startswith('focus_held: not applicable') for rule in verdict.unchecked)


def test_focus_and_motion_without_a_cue_stream_are_unchecked():
    focus = unchecked('focus', 'missing streams: framing_active')
    motion = unchecked('motion', 'missing streams: framing_active')

    verdict = _judge(_score(focus=focus, motion=motion))

    assert verdict.unchecked == ('speed_cap_while_filming', 'focus_held')
    assert verdict.failures == ()


def test_rule_with_absent_summary_key_is_unchecked_not_failed():
    verdict = _judge(_score(mission=_ok('mission', {'duration_s': 30.0})))

    assert 'mission_completed' in verdict.unchecked
    assert verdict.failures == ()


def test_partial_mission_completion_fails_and_names_value_and_threshold():
    verdict = _judge(_score(mission=_ok('mission', {'completed': 0.5})))

    assert verdict.failures == ('mission_completed: completed 0.50, below 1.00',)


def test_unknown_channel_status_is_rejected():
    score = _score(freshness=ChannelResult(name='freshness', status='OK', reason='', summary={}))

    with pytest.raises(ValueError, match="unknown status 'OK'"):
        _judge(score)


def test_provisional_flag_is_copied_from_the_thresholds():
    assert _judge(_score()).provisional == THRESHOLDS.provisional
