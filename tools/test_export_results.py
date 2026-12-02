import csv
import io
import json

import export_results
import numpy as np
import pytest

RUNS_CSV = """run,batch,scenario,cruise_speed_mps,method,seed,failed,depth_rmse_m,sparc
office_cine_ab12-00,ab12,office,1.5,cine,3,0,0.10,-1.5
office_base_ab12-01,ab12,office,1.5,baseline,3,0,0.40,-2.0
office_cine_ab12-02,ab12,office,1.5,cine,4,0,0.20,
office_base_ab12-03,ab12,office,1.5,baseline,4,1,,-2.5
hall_cine_ab12-04,ab12,hall,1.5,cine,9,0,0.30,-1.0
"""

CLAIMS_REPORT = {
    'runs': 4,
    'pairs': 2,
    'comparisons': {
        'office @ 1.5 m/s': {
            'depth_rmse_m': {
                'claim': 'depth stabilisation',
                'lower_is_better': True,
                'pairs': 2,
                'cine_mean': 0.15,
                'cine_sd': 0.07,
                'baseline_mean': 0.40,
                'baseline_sd': None,
                'difference_hodges_lehmann': -0.25,
                'difference_ci95': [-0.3, -0.2],
                'wilcoxon_p': 0.01,
                'holm_p': 0.02,
                'rank_biserial': -1.0,
            },
            'sparc': {
                'claim': 'smoothness',
                'lower_is_better': False,
                'pairs': 2,
                'cine_mean': -1.5,
                'cine_sd': 0.1,
                'baseline_mean': -2.0,
                'baseline_sd': 0.2,
                'difference_hodges_lehmann': 0.5,
                'difference_ci95': [0.4, 0.6],
                'wilcoxon_p': 0.04,
                'holm_p': 0.08,
                'rank_biserial': 1.0,
            },
            'glare_saturated_share': {
                'claim': 'descriptive',
                'lower_is_better': None,
                'pairs': 0,
                'cine_mean': None,
                'cine_sd': None,
                'baseline_mean': None,
                'baseline_sd': None,
                'difference_hodges_lehmann': None,
                'difference_ci95': None,
                'wilcoxon_p': None,
                'holm_p': None,
                'rank_biserial': None,
            },
        },
    },
    'success': {
        'office @ 1.5 m/s': {
            'cine': {'successes': 2, 'runs': 2},
            'baseline': {'successes': 1, 'runs': 2},
        },
    },
}


def _runs_rows():
    return list(csv.DictReader(io.StringIO(RUNS_CSV)))


def _pairs_by_seed():
    return {row['seed']: row for row in export_results.build_pair_rows(_runs_rows())}


def test_pairs_keep_only_keys_flown_by_both_methods():
    assert sorted(_pairs_by_seed()) == ['3', '4']


def test_pair_row_carries_both_arms_and_cine_minus_baseline():
    row = _pairs_by_seed()['3']

    assert row['scenario'] == 'office'
    assert row['batch'] == 'ab12'
    assert row['cine_run'] == 'office_cine_ab12-00'
    assert row['baseline_run'] == 'office_base_ab12-01'
    assert row['cine_depth_rmse_m'] == '0.10'
    assert row['baseline_depth_rmse_m'] == '0.40'
    assert float(row['difference_depth_rmse_m']) == pytest.approx(-0.30)


def test_pair_difference_is_blank_when_either_arm_lacks_the_value():
    row = _pairs_by_seed()['4']

    assert row['baseline_failed'] == '1'
    assert row['difference_depth_rmse_m'] == ''
    assert row['difference_sparc'] == ''


def _stats_by_metric():
    return {row['metric']: row for row in export_results.build_stats_rows(CLAIMS_REPORT)}


def test_stats_row_copies_claims_values_and_splits_the_interval():
    row = _stats_by_metric()['depth_rmse_m']

    assert row['table'] == 'office @ 1.5 m/s'
    assert row['claim'] == 'depth stabilisation'
    assert row['pairs'] == 2
    assert row['baseline_sd'] == ''
    assert row['difference_hodges_lehmann'] == -0.25
    assert row['ci95_low'] == -0.3
    assert row['ci95_high'] == -0.2
    assert row['holm_p'] == 0.02
    assert row['direction'] == 'lower_is_better'


def test_stats_marks_significance_from_holm_p_only():
    rows = _stats_by_metric()

    assert rows['depth_rmse_m']['significant_holm_0.05'] == 'yes'
    assert rows['sparc']['significant_holm_0.05'] == 'no'
    assert rows['sparc']['direction'] == 'higher_is_better'


def test_stats_leaves_descriptive_rows_outside_holm():
    row = _stats_by_metric()['glare_saturated_share']

    assert row['direction'] == 'descriptive'
    assert row['in_holm_family'] == 'no'
    assert row['significant_holm_0.05'] == ''
    assert row['ci95_low'] == ''


def test_success_rows_give_rate_and_wilson_interval():
    rows = {row['method']: row for row in export_results.build_success_rows(CLAIMS_REPORT)}

    assert rows['baseline']['successes'] == 1
    assert rows['baseline']['rate'] == 0.5
    assert rows['baseline']['wilson_low'] == pytest.approx(0.0945, abs=1e-4)
    assert rows['baseline']['wilson_high'] == pytest.approx(0.9055, abs=1e-4)


def test_equivalence_holds_only_when_whole_interval_sits_inside_margin():
    stats_rows = [
        {
            'table': 'hall',
            'metric': 'rms_jerk_mps3',
            'pairs': 10,
            'ci95_low': -0.04,
            'ci95_high': 0.03,
            'difference_hodges_lehmann': -0.01,
        },
        {
            'table': 'office',
            'metric': 'rms_jerk_mps3',
            'pairs': 10,
            'ci95_low': -0.02,
            'ci95_high': 0.08,
            'difference_hodges_lehmann': 0.03,
        },
        {
            'table': 'hall',
            'metric': 'sparc',
            'pairs': 10,
            'ci95_low': -0.01,
            'ci95_high': 0.01,
            'difference_hodges_lehmann': 0.0,
        },
    ]

    rows = {row['table']: row for row in export_results.build_equivalence_rows(stats_rows)}

    assert set(rows) == {'hall', 'office'}
    assert rows['hall']['margin'] == 0.05
    assert rows['hall']['equivalent'] == 'yes'
    assert rows['office']['equivalent'] == 'no'


def test_equivalence_is_blank_when_the_interval_is_missing():
    stats_rows = [
        {
            'table': 'hall',
            'metric': 'rms_jerk_mps3',
            'pairs': 1,
            'ci95_low': '',
            'ci95_high': '',
            'difference_hodges_lehmann': '',
        },
    ]

    rows = export_results.build_equivalence_rows(stats_rows)

    assert rows[0]['equivalent'] == ''


def test_channel_tables_put_time_first_and_split_vector_series(tmp_path):
    metrics_path = tmp_path / 'metrics.npz'
    np.savez(
        metrics_path,
        **{
            'motion/time': np.array([0.0, 0.1]),
            'motion/speed_mps': np.array([1.0, 2.0]),
            'motion/filming': np.array([False, True]),
            'focus/time': np.array([0.0]),
            'focus/pixel': np.array([[10.0, 20.0]]),
        },
    )

    tables = export_results.channel_tables(metrics_path)

    assert tables['motion'][0] == ['time', 'speed_mps', 'filming']
    assert tables['motion'][2] == [0.1, 2.0, 1]
    assert isinstance(tables['motion'][2][2], int)
    assert tables['focus'][0] == ['time', 'pixel_0', 'pixel_1']


def test_spec_file_supplies_globs_and_superseded_globs(tmp_path):
    spec_path = tmp_path / 'spec.json'
    spec_path.write_text(
        json.dumps({'name': 'demo', 'runs': ['a*'], 'superseded': ['b*'], 'note': 'why'}),
    )

    spec = export_results.resolve_spec(['--spec', str(spec_path)])

    assert spec.name == 'demo'
    assert spec.runs == ['a*']
    assert spec.superseded == ['b*']
    assert spec.note == 'why'


def test_recorded_tables_add_yaw_in_degrees_from_the_xyzw_orientation(tmp_path):
    record_path = tmp_path / 'record.npz'
    half_turn_about_z = np.sin(np.pi / 4)
    np.savez(
        record_path,
        **{
            'drone_true/time': np.array([0.0]),
            'drone_true/position': np.array([[1.0, 2.0, 3.0]]),
            'drone_true/orientation': np.array([[0.0, 0.0, half_turn_about_z, half_turn_about_z]]),
            'detections/time': np.array([0.5]),
            'detections/center_pixel': np.array([[320.0, 240.0]]),
        },
    )

    tables = export_results.recorded_tables(record_path)

    assert tables['drone_true'][0][-1] == 'yaw_deg'
    assert tables['drone_true'][1][-1] == pytest.approx(90.0)
    assert tables['detections'][0] == ['time', 'center_pixel_0', 'center_pixel_1']


def test_raw_export_keeps_every_file_of_the_run_including_the_bag(tmp_path):
    run_directory = tmp_path / 'source' / 'office_cine_ab12-00'
    (run_directory / 'bag').mkdir(parents=True)
    (run_directory / 'bag' / 'flight_0.mcap').write_bytes(b'bag bytes')
    (run_directory / 'launch.log').write_text('log')

    export_results.export_raw_runs([run_directory], tmp_path / 'raw')

    original = tmp_path / 'raw' / 'office_cine_ab12-00' / 'original'
    assert (original / 'bag' / 'flight_0.mcap').read_bytes() == b'bag bytes'
    assert (original / 'launch.log').read_text() == 'log'
