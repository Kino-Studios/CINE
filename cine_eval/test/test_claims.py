import csv
import json

import numpy as np
import pytest

from cine_eval import claims

CLOCK_HZ = 50.0
FLIGHT_S = 20.0
FILMING_START_S = 5.0
FILMING_END_S = 15.0


def _write_run(
    root,
    run_id,
    *,
    method,
    scenario='office',
    seed=0,
    subject_distance_m=1.5,
    focus_target_m=1.5,
    detection_pixel=(384.0, 216.0),
    completed=1.0,
    collision_free=1.0,
):
    """A scored run whose drone flies along +y at 0.4 m/s, a fixed distance east of the subject."""

    run_directory = root / run_id
    (run_directory / 'eval').mkdir(parents=True)
    (run_directory / 'plan.json').write_text(
        json.dumps({'run_id': run_id, 'scenario': scenario, 'method': method, 'seed': seed}),
    )
    focus = (
        {'status': 'ok', 'summary': {'target_m': focus_target_m, 'filming_s': 10.0}}
        if method == 'cine'
        else {'status': 'unchecked', 'summary': {}}
    )
    channels = {
        'mission': {'status': 'ok', 'summary': {'completed': completed, 'duration_s': FLIGHT_S}},
        'clearance': {
            'status': 'ok',
            'summary': {
                'collision_free': collision_free,
                'min_static_clearance_m': 0.6,
                'min_subject_clearance_m': subject_distance_m,
            },
        },
        'motion': {
            'status': 'ok',
            'summary': {
                'filming_s': 10.0,
                'rms_jerk_mps3': 0.3,
                'sparc': -2.0,
                'log_dimensionless_jerk': -3.0,
            },
        },
        'focus': focus,
    }
    (run_directory / 'eval' / 'score.json').write_text(json.dumps({'channels': channels}))

    time = np.arange(0.0, FLIGHT_S, 1.0 / CLOCK_HZ)
    drone_position = np.stack(
        [np.full_like(time, subject_distance_m), 0.4 * time, np.full_like(time, 1.2)],
        axis=1,
    )
    subject_time = np.arange(0.0, FLIGHT_S, 0.1)
    subject_position = np.tile([0.0, 0.0, 1.2], (subject_time.size, 1))
    # The subject keeps level with the drone in y, so the 3D distance stays subject_distance_m.
    subject_position[:, 1] = 0.4 * subject_time
    detection_time = np.arange(0.0, FLIGHT_S, 0.2)
    np.savez(
        run_directory / 'eval' / 'record.npz',
        **{
            'drone_true/time': time,
            'drone_true/position': drone_position,
            'subject_true/time': subject_time,
            'subject_true/position': subject_position,
            'detections/time': detection_time,
            'detections/center_pixel': np.tile(detection_pixel, (detection_time.size, 1)),
        },
    )
    filming = (time >= FILMING_START_S) & (time < FILMING_END_S)
    np.savez(
        run_directory / 'eval' / 'metrics.npz',
        **{'motion/time': time, 'motion/filming': filming},
    )

    return run_directory


def _options():
    return claims.ClaimOptions(
        filming_speed_limit_mps=0.45,
        speed_limit_margin_mps=0.05,
        image_width_px=1152,
        image_height_px=648,
    )


def test_baseline_depth_is_scored_against_the_paired_cine_target(tmp_path):
    _write_run(tmp_path, 'run_ab12-00', method='cine', focus_target_m=1.5)
    _write_run(tmp_path, 'run_ab12-01', method='baseline', subject_distance_m=2.0)

    runs = claims.collect_runs(sorted(tmp_path.iterdir()), _options())
    baseline = next(run for run in runs if run.method == 'baseline')

    assert baseline.values['depth_max_deviation_m'] == pytest.approx(0.5, abs=1e-6)
    assert baseline.values['depth_within_0.25m_share'] == 0.0


def test_a_hold_inside_a_tenth_of_a_metre_counts_wholly_within_tolerance(tmp_path):
    _write_run(tmp_path, 'run_ab12-00', method='cine', subject_distance_m=1.55, focus_target_m=1.5)

    (run,) = claims.collect_runs(sorted(tmp_path.iterdir()), _options())

    assert run.values['depth_within_0.10m_share'] == 1.0
    assert run.values['depth_max_deviation_m'] == pytest.approx(0.05, abs=1e-6)


def test_filming_speed_is_measured_from_true_positions_inside_the_window(tmp_path):
    _write_run(tmp_path, 'run_ab12-00', method='cine')

    (run,) = claims.collect_runs(sorted(tmp_path.iterdir()), _options())

    assert run.values['filming_mean_speed_mps'] == pytest.approx(0.4, abs=0.01)
    assert run.values['filming_speed_limit_share'] == 1.0
    assert run.values['filming_peak_vertical_speed_mps'] == pytest.approx(0.0, abs=0.01)


def test_thirds_error_is_zero_on_an_intersection_and_measured_to_the_nearest_one():
    pixels = np.array([[384.0, 216.0], [768.0, 432.0], [576.0, 216.0]])

    errors = claims.thirds_error_px(pixels, 1152, 648)

    np.testing.assert_allclose(errors, [0.0, 0.0, 192.0])


def test_runs_pair_within_one_batch_scenario_and_seed_only(tmp_path):
    for batch in ('ab12', 'cd34'):
        _write_run(tmp_path, f'run_{batch}-00', method='cine')
        _write_run(tmp_path, f'run_{batch}-01', method='baseline')

    _write_run(tmp_path, 'run_ef56-00', method='cine')

    runs = claims.collect_runs(sorted(tmp_path.iterdir()), _options())
    pairs = claims.pair_runs(runs)

    assert sorted(pairs) == [('ab12', 'office', 0, None), ('cd34', 'office', 0, None)]


def test_a_failed_run_is_left_out_of_the_metrics_and_counted_against_success(tmp_path):
    _write_run(tmp_path, 'run_ab12-00', method='cine', collision_free=0.0)
    _write_run(tmp_path, 'run_ab12-01', method='baseline')

    runs = claims.collect_runs(sorted(tmp_path.iterdir()), _options())
    report = claims.build_report(runs)

    assert report['comparisons']['office']['depth_max_deviation_m']['pairs'] == 0
    assert report['success']['office']['cine'] == {'successes': 0, 'runs': 1}


def test_rank_biserial_is_minus_one_when_cine_is_lower_in_every_pair():
    comparison = claims.paired_comparison(
        np.array([0.1, 0.2, 0.3, 0.2, 0.1, 0.25]),
        np.array([0.5, 0.6, 0.4, 0.7, 0.5, 0.45]),
    )

    assert comparison['rank_biserial'] == -1.0
    assert comparison['wilcoxon_p'] == pytest.approx(2 / 2**6)
    assert comparison['pairs'] == 6


def test_main_writes_the_per_run_data_and_the_claim_tables(tmp_path):
    runs_root = tmp_path / 'runs'
    _write_run(runs_root, 'run_ab12-00', method='cine')
    _write_run(runs_root, 'run_ab12-01', method='baseline', subject_distance_m=2.0)
    out_directory = tmp_path / 'out'

    exit_code = claims.main(
        [
            str(runs_root / 'run_*'),
            '--out-dir',
            str(out_directory),
            '--filming-speed-limit',
            '0.45',
        ],
    )

    assert exit_code == 0

    with (out_directory / 'runs.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))

    assert [row['method'] for row in rows] == ['cine', 'baseline']
    assert 'depth_max_deviation_m' in (out_directory / 'claims.md').read_text()
    assert json.loads((out_directory / 'claims.json').read_text())['runs'] == 2


def test_image_speed_is_how_fast_the_subject_crosses_the_frame_while_filming(tmp_path):
    run_directory = _write_run(tmp_path, 'run_ab12-00', method='cine')
    record_path = run_directory / 'eval' / 'record.npz'
    with np.load(record_path) as record_file:
        record = {key: record_file[key] for key in record_file.files}

    detection_time = record['detections/time']
    record['detections/center_pixel'] = np.stack(
        [384.0 + 20.0 * detection_time, np.full_like(detection_time, 216.0)],
        axis=1,
    )
    np.savez(record_path, **record)

    (run,) = claims.collect_runs([run_directory], _options())

    assert run.values['framing_image_speed_px_s'] == pytest.approx(20.0, abs=1e-6)


def test_centre_error_is_measured_from_the_middle_of_the_frame(tmp_path):
    _write_run(tmp_path, 'run_ab12-00', method='cine', detection_pixel=(576.0, 324.0))

    (run,) = claims.collect_runs(sorted(tmp_path.iterdir()), _options())

    assert run.values['framing_center_error_px'] == pytest.approx(0.0, abs=1e-9)


def test_glare_reports_saturation_and_the_angle_to_the_light_while_filming(tmp_path):
    run_directory = _write_run(tmp_path, 'run_ab12-00', method='cine')
    plan_path = run_directory / 'plan.json'
    plan = json.loads(plan_path.read_text())
    # The drone faces +x with identity orientation; the light sits straight above it.
    plan['light_position_m'] = [1.5, 0.0, 100.0]
    plan_path.write_text(json.dumps(plan))
    record_path = run_directory / 'eval' / 'record.npz'
    with np.load(record_path) as record_file:
        record = {key: record_file[key] for key in record_file.files}

    drone_time = record['drone_true/time']
    record['drone_true/orientation'] = np.tile([0.0, 0.0, 0.0, 1.0], (drone_time.size, 1))
    record['glare/time'] = drone_time
    record['glare/saturated_fraction'] = np.where(drone_time < 10.0, 0.2, 0.0)
    np.savez(record_path, **record)

    (run,) = claims.collect_runs([run_directory], _options())

    assert run.values['glare_saturated_share'] == pytest.approx(0.1, abs=0.01)
    assert run.values['glare_light_angle_deg'] == pytest.approx(90.0, abs=1.0)
    assert run.values['glare_light_in_view_share'] == 0.0


def test_light_position_is_read_from_the_run_metadata_the_sim_writes_into_the_bag(tmp_path):
    run_directory = _write_run(tmp_path, 'run_ab12-00', method='cine')
    (run_directory / 'bag').mkdir()
    # The light sits straight ahead of the drone, which faces +x with identity orientation.
    (run_directory / 'bag' / 'run.json').write_text(
        json.dumps({'light_position_m': [100.0, 0.0, 1.0]}),
    )
    record_path = run_directory / 'eval' / 'record.npz'
    with np.load(record_path) as record_file:
        record = {key: record_file[key] for key in record_file.files}

    drone_time = record['drone_true/time']
    record['drone_true/orientation'] = np.tile([0.0, 0.0, 0.0, 1.0], (drone_time.size, 1))
    np.savez(record_path, **record)

    (run,) = claims.collect_runs([run_directory], _options())

    assert run.values['glare_light_in_view_share'] == 1.0


def test_glare_is_reported_without_entering_the_holm_family():
    runs = []

    for seed in range(6):
        for method, glare_share in (('cine', 0.01), ('baseline', 0.2 + seed / 100)):
            runs.append(
                claims.RunMetrics(
                    name=f'run_ab12-{seed}-{method}',
                    batch='ab12',
                    scenario='office',
                    method=method,
                    seed=seed,
                    failed=False,
                    values={metric.name: None for metric in claims.METRICS}
                    | {'glare_saturated_share': glare_share},
                ),
            )

    report = claims.build_report(runs)

    assert report['comparisons']['office']['glare_saturated_share']['holm_p'] is None


def test_runs_at_different_cruise_speeds_never_pair(tmp_path):
    for index, speed in enumerate((0.83, 1.5)):
        cine = _write_run(tmp_path, f'run_ab12-0{2 * index}', method='cine')
        baseline = _write_run(tmp_path, f'run_ab12-0{2 * index + 1}', method='baseline')
        for run_directory in (cine, baseline):
            plan_path = run_directory / 'plan.json'
            plan = json.loads(plan_path.read_text())
            plan['cruise_speed_mps'] = speed
            plan_path.write_text(json.dumps(plan))

    runs = claims.collect_runs(sorted(tmp_path.iterdir()), _options())
    report = claims.build_report(runs)

    assert sorted(claims.pair_runs(runs)) == [
        ('ab12', 'office', 0, 0.83),
        ('ab12', 'office', 0, 1.5),
    ]
    assert report['comparisons']['office @ 1.5 m/s']['depth_max_deviation_m']['pairs'] == 1


def test_detector_jitter_on_a_still_subject_does_not_read_as_image_motion(tmp_path):
    run_directory = _write_run(tmp_path, 'run_ab12-00', method='cine')
    record_path = run_directory / 'eval' / 'record.npz'
    with np.load(record_path) as record_file:
        record = {key: record_file[key] for key in record_file.files}

    detection_time = np.arange(0.0, FLIGHT_S, 1.0 / 15.0)
    jitter = np.where(np.arange(detection_time.size) % 2 == 0, 3.0, -3.0)
    record['detections/time'] = detection_time
    record['detections/center_pixel'] = np.stack(
        [576.0 + jitter, np.full_like(detection_time, 324.0)],
        axis=1,
    )
    np.savez(record_path, **record)

    (run,) = claims.collect_runs([run_directory], _options())

    assert run.values['framing_image_speed_px_s'] < 10.0
