"""Which topic the extractor reads as the filming window, by the method run.json names."""

import pytest

pytest.importorskip('rosbag2_py', reason='extraction runs inside cine-gazebo-sim:dev')

from cine_eval.extract import (  # noqa: E402
    BASELINE_FRAMING_TOPIC,
    TOPIC_STREAMS,
    topic_streams_for,
)
from cine_eval.record import FRAMING_ACTIVE  # noqa: E402


def test_a_cine_run_reads_the_filming_window_from_framing_active():
    streams = topic_streams_for({'launch_arguments': {'method': 'cine'}})

    assert streams['/cinematography/framing_active'] == FRAMING_ACTIVE


def test_a_run_without_a_method_reads_the_streams_it_always_read():
    assert topic_streams_for({}) == TOPIC_STREAMS


def test_a_baseline_run_reads_the_filming_window_from_the_baseline_topic():
    streams = topic_streams_for({'launch_arguments': {'method': 'baseline'}})

    assert (streams.get(BASELINE_FRAMING_TOPIC), '/cinematography/framing_active' in streams) == (
        FRAMING_ACTIVE,
        False,
    )


def test_a_baseline_run_keeps_every_other_stream():
    streams = topic_streams_for({'launch_arguments': {'method': 'baseline'}})

    assert {topic: name for topic, name in streams.items() if name != FRAMING_ACTIVE} == {
        topic: name for topic, name in TOPIC_STREAMS.items() if name != FRAMING_ACTIVE
    }
