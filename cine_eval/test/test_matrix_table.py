"""The scenario-by-method results table built from many scored Modal runs."""

import csv
import io
import json

import pytest
from cine_eval.matrix_table import (
    PRE_CATALOG_SCENARIO,
    collect_runs,
    format_csv,
    format_markdown,
    summarise,
)


def _run(root, name, scenario=None, method=None, channels=None, scored=True):
    run_directory = root / name
    (run_directory / 'eval').mkdir(parents=True)
    plan = {'run_id': name}

    if scenario is not None:
        plan['scenario'] = scenario

    if method is not None:
        plan['method'] = method

    (run_directory / 'plan.json').write_text(json.dumps(plan))

    if scored:
        score = {
            'channels': {
                channel: {'status': 'ok', 'summary': summary}
                for channel, summary in (channels or {}).items()
            },
        }
        (run_directory / 'eval' / 'score.json').write_text(json.dumps(score))

    return run_directory


def _clearance(metres):
    return {'clearance': {'min_subject_clearance_m': metres, 'collision_free': 1.0}}


def test_repeats_of_one_scenario_and_method_share_a_row(tmp_path):
    _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.0))
    _run(tmp_path, 'b', 'windy', 'cine', _clearance(2.0))

    rows = summarise(collect_runs(tmp_path).runs)

    assert [(row.scenario, row.method, row.run_count) for row in rows] == [('windy', 'cine', 2)]


def test_a_metric_is_the_mean_and_sample_deviation_over_repeats(tmp_path):
    _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.0))
    _run(tmp_path, 'b', 'windy', 'cine', _clearance(2.0))
    _run(tmp_path, 'c', 'windy', 'cine', _clearance(6.0))

    statistic = summarise(collect_runs(tmp_path).runs)[0].metrics['min_subject_clearance_m']

    assert (statistic.mean, statistic.std, statistic.count) == pytest.approx((3.0, 2.6457513, 3))


def test_a_single_run_has_no_deviation(tmp_path):
    _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.5))

    statistic = summarise(collect_runs(tmp_path).runs)[0].metrics['min_subject_clearance_m']

    assert (statistic.mean, statistic.std, statistic.count) == (1.5, None, 1)


def test_scenarios_and_methods_get_separate_rows_in_sorted_order(tmp_path):
    _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.0))
    _run(tmp_path, 'b', 'open_field', 'cine', _clearance(1.0))
    _run(tmp_path, 'c', 'open_field', 'baseline', _clearance(1.0))

    rows = summarise(collect_runs(tmp_path).runs)

    assert [(row.scenario, row.method) for row in rows] == [
        ('open_field', 'baseline'),
        ('open_field', 'cine'),
        ('windy', 'cine'),
    ]


def test_a_run_missing_a_metric_is_left_out_of_that_metric_only(tmp_path):
    _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.0))
    _run(tmp_path, 'b', 'windy', 'cine', {'clearance': {'collision_free': 0.0}})

    row = summarise(collect_runs(tmp_path).runs)[0]

    assert (
        row.metrics['min_subject_clearance_m'].count,
        row.metrics['collision_free'].count,
        row.metrics['collision_free'].mean,
    ) == (1, 2, 0.5)


def test_a_channel_that_did_not_score_contributes_nothing(tmp_path):
    run_directory = _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.0))
    score_path = run_directory / 'eval' / 'score.json'
    score = json.loads(score_path.read_text())
    score['channels']['clearance']['status'] = 'insufficient_data'
    score_path.write_text(json.dumps(score))

    row = summarise(collect_runs(tmp_path).runs)[0]

    assert row.metrics['min_subject_clearance_m'].count == 0


def test_an_unscored_run_is_listed_as_skipped(tmp_path):
    _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.0))
    _run(tmp_path, 'b', 'windy', 'cine', scored=False)

    collected = collect_runs(tmp_path)

    assert ([run.name for run in collected.runs], collected.unscored) == (['a'], ['b'])


def test_a_run_from_before_the_scenario_catalog_is_kept_apart(tmp_path):
    _run(tmp_path, 'a', channels=_clearance(1.0))

    row = summarise(collect_runs(tmp_path).runs)[0]

    assert (row.scenario, row.method) == (PRE_CATALOG_SCENARIO, 'cine')


def test_the_markdown_row_shows_mean_plus_or_minus_deviation(tmp_path):
    _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.0))
    _run(tmp_path, 'b', 'windy', 'cine', _clearance(2.0))

    table = format_markdown(summarise(collect_runs(tmp_path).runs))

    assert '| windy | cine | 2 | n/a | 1.00 ± 0.00 | 1.50 ± 0.71 |' in table


def test_the_markdown_marks_a_metric_no_run_produced(tmp_path):
    _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.0))

    table = format_markdown(summarise(collect_runs(tmp_path).runs))

    assert table.splitlines()[-1].endswith('| 1.00 | n/a | n/a | n/a | n/a | n/a |')


def test_the_csv_carries_mean_deviation_and_count_per_metric(tmp_path):
    _run(tmp_path, 'a', 'windy', 'cine', _clearance(1.0))
    _run(tmp_path, 'b', 'windy', 'cine', _clearance(2.0))

    rows = list(csv.DictReader(io.StringIO(format_csv(summarise(collect_runs(tmp_path).runs)))))

    assert (
        rows[0]['scenario'],
        rows[0]['runs'],
        rows[0]['min_subject_clearance_m_mean'],
        rows[0]['min_subject_clearance_m_std'],
        rows[0]['min_subject_clearance_m_n'],
    ) == ('windy', '2', '1.5', '0.7071067811865476', '2')
