import numpy as np
import pytest
from cine_eval.channels.freshness import score_freshness
from cine_eval.record import FlightRecord, Stream
from cine_eval.settings import load_scoring_settings

TIME = np.arange(0.0, 5.0, 0.1)
SETTINGS = load_scoring_settings()


def _stream(name, delay_s, stamp_source='header'):
    return Stream(
        name=name,
        frame_id='map',
        time=TIME,
        receive_time=TIME + delay_s,
        fields={},
        stamp_source=stamp_source,
    )


def _record(*streams):
    return FlightRecord(streams={stream.name: stream for stream in streams})


def test_freshness_reports_age_between_stamp_and_receipt():
    result = score_freshness(_record(_stream('subject_estimate', 0.08)), SETTINGS)

    assert result.summary['subject_estimate.median_age_s'] == pytest.approx(0.08)
    assert result.summary['subject_estimate.max_age_s'] == pytest.approx(0.08)
    assert result.summary['max_age_s'] == pytest.approx(0.08)


def test_overall_max_age_is_the_worst_stream():
    record = _record(_stream('drone_true', 0.02), _stream('subject_estimate', 0.3))

    result = score_freshness(record, SETTINGS)

    assert result.summary['max_age_s'] == pytest.approx(0.3)


def test_freshness_skips_streams_stamped_on_receipt():
    record = _record(_stream('drone_true', 0.05), _stream('detections', 0.0, 'receive'))

    result = score_freshness(record, SETTINGS)

    assert 'detections.median_age_s' not in result.summary
    assert 'detections' in result.reason


def test_freshness_with_only_receipt_stamped_streams_is_unchecked():
    result = score_freshness(_record(_stream('detections', 0.0, 'receive')), SETTINGS)

    assert result.status == 'unchecked'
    assert 'detections' in result.reason


def _drone_true_taking_off_at(takeoff_s):
    height_m = np.where(TIME >= takeoff_s, 1.2, 0.0)

    return Stream(
        name='drone_true',
        frame_id='map',
        time=TIME,
        receive_time=TIME + 0.01,
        fields={'position': np.column_stack([np.zeros_like(TIME), np.zeros_like(TIME), height_m])},
    )


def _detections_with_delays(delay_s):
    return Stream(
        name='detections',
        frame_id='camera',
        time=TIME,
        receive_time=TIME + delay_s,
        fields={},
    )


def test_detections_delayed_before_takeoff_do_not_count_toward_data_age():
    delay_s = np.where(TIME < 1.0, 1.5, 0.05)
    record = _record(_drone_true_taking_off_at(3.0), _detections_with_delays(delay_s))

    result = score_freshness(record, SETTINGS)

    assert result.summary['max_age_s'] == pytest.approx(0.05)


def test_a_stale_detection_after_takeoff_still_counts_toward_data_age():
    delay_s = np.where(np.isclose(TIME, 4.0), 0.9, 0.05)
    record = _record(_drone_true_taking_off_at(3.0), _detections_with_delays(delay_s))

    result = score_freshness(record, SETTINGS)

    assert result.summary['max_age_s'] == pytest.approx(0.9)
