"""Paper claim tables: CINE against the EGO-Planner baseline, paired run by run, from scored runs.

Usage: python -m cine_eval.claims 'eval/runs/modal/*LABEL*' [...] --out-dir DIR

Each run directory holds plan.json and the scorer's eval/score.json, eval/record.npz and
eval/metrics.npz. A run pairs with the other method's run of the same batch (the four hex
digits before the run index in its run_id), scenario and seed. The baseline flies no focus
target, so its depth is judged against the paired CINE run's target: the same shot asked of
both. Speeds come from the true positions rather than the scorer's motion channel, which holds
values only inside the filming window. A run that did not complete or that collided is left
out of every metric and counted in the success table instead.

Writes runs.csv (one row per run), claims.json and claims.md (paired tests per scenario and
pooled: Hodges-Lehmann difference CINE minus baseline, bootstrap 95% interval, exact Wilcoxon
signed-rank p, Holm-adjusted across each scope's claims, matched-pairs rank-biserial).
"""

import argparse
import csv
import glob
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from cine_eval.statistics import (
    hodges_lehmann,
    holm_adjust,
    paired_bootstrap_interval,
    wilcoxon_exact_p,
    wilson_interval,
)

CINE = 'cine'
BASELINE = 'baseline'
POOLED = 'pooled'
RESAMPLE_HZ = 50.0
SAVGOL_WINDOW = 25
SAVGOL_ORDER = 3
DEPTH_TOLERANCES_M = (0.10, 0.25)
FRAMING_RADIUS_PX = 50.0
IMAGE_SPEED_STEP_S = 0.5
BATCH_PATTERN = re.compile(r'_([0-9a-f]{4})-\d+$')
FOCUS_CONFIG = Path('cine_config/config/trajectory_constraints/focus.json')


@dataclass(frozen=True)
class Metric:
    name: str
    claim: str
    # None marks a descriptive metric: reported, never tested.
    lower_is_better: bool | None


METRICS = (
    Metric('depth_max_deviation_m', 'depth stabilisation', True),
    Metric('depth_within_0.10m_share', 'depth stabilisation', False),
    Metric('depth_within_0.25m_share', 'depth stabilisation', False),
    Metric('depth_rmse_m', 'depth stabilisation', True),
    Metric('filming_mean_speed_mps', 'velocity limiting', True),
    Metric('filming_peak_speed_mps', 'velocity limiting', True),
    Metric('filming_speed_limit_share', 'velocity limiting', False),
    Metric('filming_peak_vertical_speed_mps', 'vertical stability', True),
    Metric('filming_altitude_sd_m', 'vertical stability', True),
    Metric('rms_jerk_mps3', 'smoothness', True),
    Metric('sparc', 'smoothness', False),
    Metric('log_dimensionless_jerk', 'smoothness', False),
    Metric('framing_thirds_error_px', 'rule-of-thirds framing', True),
    Metric('framing_within_50px_share', 'rule-of-thirds framing', False),
    Metric('framing_center_error_px', 'framing at the commanded point', True),
    Metric('framing_image_speed_px_s', 'apparent subject motion', True),
    # Glare is a measured outcome, not a claim: CINE ranks framing above glare while filming.
    Metric('glare_saturated_share', 'descriptive', None),
    Metric('glare_light_angle_deg', 'descriptive', None),
    Metric('glare_light_in_view_share', 'descriptive', None),
    Metric('min_static_clearance_m', 'safety', False),
    Metric('min_subject_clearance_m', 'descriptive', None),
    Metric('mission_peak_horizontal_speed_mps', 'descriptive', None),
    Metric('filming_s', 'descriptive', None),
    Metric('duration_s', 'descriptive', None),
)


@dataclass(frozen=True)
class ClaimOptions:
    filming_speed_limit_mps: float
    speed_limit_margin_mps: float
    image_width_px: int
    image_height_px: int
    horizontal_fov_deg: float = 98.3
    vertical_fov_deg: float = 66.1
    # Positive tilts the optical axis below the body's forward axis.
    camera_pitch_deg: float = 0.0


@dataclass
class RunMetrics:
    name: str
    batch: str
    scenario: str
    method: str
    seed: int | None
    failed: bool
    cruise_speed_mps: float | None = None
    values: dict[str, float | None] = field(default_factory=dict)

    @property
    def pair_key(self) -> tuple:
        return (self.batch, self.scenario, self.seed, self.cruise_speed_mps)

    @property
    def scope(self) -> str:
        return scope_label(self.scenario, self.cruise_speed_mps)


def scope_label(scenario: str, cruise_speed_mps: float | None) -> str:
    """Table name for one condition; runs flown at another cruise speed are another table."""

    return scenario if cruise_speed_mps is None else f'{scenario} @ {cruise_speed_mps:g} m/s'


@dataclass
class _LoadedRun:
    directory: Path
    plan: dict
    channels: dict
    record: dict
    metrics: dict


def thirds_error_px(center_pixels: np.ndarray, width_px: int, height_px: int) -> np.ndarray:
    """Distance from each pixel to the nearest of the four rule-of-thirds intersections."""

    intersections = np.array(
        [(width_px * column / 3, height_px * row / 3) for column in (1, 2) for row in (1, 2)],
    )
    offsets = np.asarray(center_pixels, dtype=float)[:, None, :] - intersections[None, :, :]

    return np.linalg.norm(offsets, axis=2).min(axis=1)


def paired_comparison(cine_values: np.ndarray, baseline_values: np.ndarray) -> dict:
    """Paired statistics of CINE minus baseline; a positive difference means CINE is higher."""

    cine = np.asarray(cine_values, dtype=float)
    baseline = np.asarray(baseline_values, dtype=float)
    pairs = int(cine.size)
    result = {
        'pairs': pairs,
        'cine_mean': None,
        'cine_sd': None,
        'baseline_mean': None,
        'baseline_sd': None,
        'difference_hodges_lehmann': None,
        'difference_ci95': None,
        'wilcoxon_p': None,
        'rank_biserial': None,
    }

    if pairs == 0:
        return result

    differences = np.round(cine - baseline, 12)
    nonzero = differences[differences != 0]
    if nonzero.size:
        ranks = stats.rankdata(np.abs(nonzero))
        positive_rank_sum = ranks[nonzero > 0].sum()
        negative_rank_sum = ranks[nonzero < 0].sum()
        rank_biserial = (positive_rank_sum - negative_rank_sum) / ranks.sum()
    else:
        rank_biserial = 0.0

    result.update(
        cine_mean=float(cine.mean()),
        cine_sd=_sample_sd(cine),
        baseline_mean=float(baseline.mean()),
        baseline_sd=_sample_sd(baseline),
        difference_hodges_lehmann=hodges_lehmann(differences),
        difference_ci95=list(paired_bootstrap_interval(differences)),
        wilcoxon_p=wilcoxon_exact_p(differences),
        rank_biserial=float(rank_biserial),
    )

    return result


def _sample_sd(values: np.ndarray) -> float | None:
    return float(values.std(ddof=1)) if values.size > 1 else None


def collect_runs(directories: list[Path], options: ClaimOptions) -> list[RunMetrics]:
    loaded = [_load(Path(directory)) for directory in directories]
    cine_targets = {
        _pair_key(run): _cine_target(run)
        for run in loaded
        if run.plan.get('method', CINE) == CINE and _cine_target(run) is not None
    }
    scenario_targets: dict[str, list[float]] = {}

    for key, target in cine_targets.items():
        scenario_targets.setdefault(key[1], []).append(target)

    runs = []

    for run in loaded:
        key = _pair_key(run)
        target = cine_targets.get(key)
        if target is None and scenario_targets.get(key[1]):
            target = float(np.median(scenario_targets[key[1]]))

        runs.append(_run_metrics(run, target, options))

    return runs


def _load(directory: Path) -> _LoadedRun:
    plan = json.loads((directory / 'plan.json').read_text(encoding='utf-8'))
    channels = json.loads((directory / 'eval' / 'score.json').read_text(encoding='utf-8'))[
        'channels'
    ]

    with np.load(directory / 'eval' / 'record.npz') as record_file:
        record = {key: record_file[key] for key in record_file.files}

    with np.load(directory / 'eval' / 'metrics.npz') as metrics_file:
        metrics = {key: metrics_file[key] for key in metrics_file.files}

    return _LoadedRun(directory, plan, channels, record, metrics)


def _pair_key(run: _LoadedRun) -> tuple:
    run_id = run.plan.get('run_id', run.directory.name)
    match = BATCH_PATTERN.search(run_id)

    return (
        match.group(1) if match else run_id,
        run.plan.get('scenario'),
        run.plan.get('seed'),
        run.plan.get('cruise_speed_mps'),
    )


def _summary(run: _LoadedRun, channel_name: str) -> dict:
    channel = run.channels.get(channel_name) or {}

    return channel.get('summary') or {}


def _cine_target(run: _LoadedRun) -> float | None:
    focus = run.channels.get('focus') or {}
    target = (focus.get('summary') or {}).get('target_m')

    return float(target) if focus.get('status') == 'ok' and target is not None else None


def _run_metrics(run: _LoadedRun, target_m: float | None, options: ClaimOptions) -> RunMetrics:
    mission = _summary(run, 'mission')
    clearance = _summary(run, 'clearance')
    motion = _summary(run, 'motion')
    batch, scenario, seed, cruise_speed_mps = _pair_key(run)
    failed = mission.get('completed') != 1.0 or clearance.get('collision_free') != 1.0
    metrics = RunMetrics(
        name=run.plan.get('run_id', run.directory.name),
        batch=batch,
        scenario=scenario,
        method=run.plan.get('method', CINE),
        seed=seed,
        failed=failed,
        cruise_speed_mps=cruise_speed_mps,
    )
    metrics.values = {metric.name: None for metric in METRICS}
    metrics.values.update(
        filming_s=motion.get('filming_s'),
        duration_s=mission.get('duration_s'),
        min_subject_clearance_m=clearance.get('min_subject_clearance_m'),
    )

    if failed:
        return metrics

    metrics.values.update(
        min_static_clearance_m=clearance.get('min_static_clearance_m'),
        rms_jerk_mps3=motion.get('rms_jerk_mps3'),
        sparc=motion.get('sparc'),
        log_dimensionless_jerk=motion.get('log_dimensionless_jerk'),
    )
    metrics.values.update(_trajectory_metrics(run, target_m, options))

    return metrics


def _trajectory_metrics(
    run: _LoadedRun,
    target_m: float | None,
    options: ClaimOptions,
) -> dict[str, float | None]:
    drone_time = run.record['drone_true/time']
    drone_position = run.record['drone_true/position']
    clock = np.arange(drone_time[0], drone_time[-1], 1.0 / RESAMPLE_HZ)
    position = _resampled(drone_time, drone_position, clock)
    velocity = _velocity(position)
    speed = np.linalg.norm(velocity, axis=1)
    filming = _filming_mask(run, clock)
    values: dict[str, float | None] = {
        'mission_peak_horizontal_speed_mps': float(np.linalg.norm(velocity[:, :2], axis=1).max()),
    }

    if not filming.any():
        return values

    film_speed = speed[filming]
    limit = options.filming_speed_limit_mps + options.speed_limit_margin_mps
    values.update(
        filming_mean_speed_mps=float(film_speed.mean()),
        filming_peak_speed_mps=float(film_speed.max()),
        filming_speed_limit_share=float((film_speed <= limit).mean()),
        filming_peak_vertical_speed_mps=float(np.abs(velocity[filming, 2]).max()),
        filming_altitude_sd_m=float(position[filming, 2].std()),
    )

    if target_m is not None:
        subject = _resampled(
            run.record['subject_true/time'],
            run.record['subject_true/position'],
            clock,
        )
        depth_error = np.abs(np.linalg.norm(position - subject, axis=1) - target_m)[filming]
        values.update(
            depth_max_deviation_m=float(depth_error.max()),
            depth_rmse_m=float(math.sqrt(np.mean(depth_error**2))),
        )

        for tolerance in DEPTH_TOLERANCES_M:
            values[f'depth_within_{tolerance:.2f}m_share'] = float(
                (depth_error <= tolerance + 1e-9).mean(),
            )

    values.update(_framing_metrics(run, options))
    values.update(_glare_metrics(run, clock, position, filming, options))

    return values


def _resampled(time: np.ndarray, samples: np.ndarray, clock: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(clock, time, samples[:, axis]) for axis in range(3)], axis=1)


def _velocity(position: np.ndarray) -> np.ndarray:
    window = min(SAVGOL_WINDOW, position.shape[0] - (1 - position.shape[0] % 2))
    if window <= SAVGOL_ORDER:
        return np.gradient(position, 1.0 / RESAMPLE_HZ, axis=0)

    return savgol_filter(
        position,
        window,
        SAVGOL_ORDER,
        deriv=1,
        delta=1.0 / RESAMPLE_HZ,
        axis=0,
    )


def _filming_mask(run: _LoadedRun, clock: np.ndarray) -> np.ndarray:
    cue_time = run.metrics.get('motion/time')
    cue = run.metrics.get('motion/filming')
    if cue_time is None or cue is None or cue_time.size == 0:
        return np.zeros(clock.size, dtype=bool)

    return np.interp(clock, cue_time, cue.astype(float), left=0.0, right=0.0) > 0.5


def _framing_metrics(run: _LoadedRun, options: ClaimOptions) -> dict[str, float]:
    detection_time = run.record.get('detections/time')
    pixels = run.record.get('detections/center_pixel')
    if detection_time is None or pixels is None or detection_time.size == 0:
        return {}

    during_filming = _filming_mask(run, detection_time)
    if not during_filming.any():
        return {}

    errors = thirds_error_px(
        pixels[during_filming],
        options.image_width_px,
        options.image_height_px,
    )

    film_pixels = pixels[during_filming]
    film_time = detection_time[during_filming]
    centre = np.array([options.image_width_px / 2.0, options.image_height_px / 2.0])
    values = {
        'framing_thirds_error_px': float(errors.mean()),
        'framing_within_50px_share': float((errors <= FRAMING_RADIUS_PX).mean()),
        'framing_center_error_px': float(np.linalg.norm(film_pixels - centre, axis=1).mean()),
    }
    # A step across a gap in the filming window would count travel made while not filming.
    segment = np.concatenate([[0], np.cumsum(np.diff(np.flatnonzero(during_filming)) != 1)])
    # Frame-to-frame steps measure detector jitter (15 Hz, about 2 px a frame), not motion.
    kept = [0]

    for index in range(1, film_time.size):
        if (
            segment[index] != segment[kept[-1]]
            or film_time[index] - film_time[kept[-1]] >= IMAGE_SPEED_STEP_S
        ):
            kept.append(index)

    kept_time, kept_pixels, kept_segment = film_time[kept], film_pixels[kept], segment[kept]
    step_time = np.diff(kept_time)
    usable = (np.diff(kept_segment) == 0) & (step_time > 0.0)
    if usable.any():
        step_pixels = np.linalg.norm(np.diff(kept_pixels, axis=0), axis=1)
        values['framing_image_speed_px_s'] = float(
            step_pixels[usable].sum() / step_time[usable].sum(),
        )

    return values


def _light_position(run: _LoadedRun) -> np.ndarray | None:
    light = run.plan.get('light_position_m')

    # The sim writes run.json beside the bag it records, not at the run's top level.
    for run_metadata in (run.directory / 'run.json', run.directory / 'bag' / 'run.json'):
        if light is None and run_metadata.is_file():
            light = json.loads(run_metadata.read_text(encoding='utf-8')).get('light_position_m')

    return None if light is None else np.asarray(light, dtype=float)


def _glare_metrics(
    run: _LoadedRun,
    clock: np.ndarray,
    position: np.ndarray,
    filming: np.ndarray,
    options: ClaimOptions,
) -> dict[str, float]:
    values = {}
    glare_time = run.record.get('glare/time')
    saturated = run.record.get('glare/saturated_fraction')
    if glare_time is not None and saturated is not None and glare_time.size:
        values['glare_saturated_share'] = float(
            np.interp(clock, glare_time, saturated)[filming].mean(),
        )

    light = _light_position(run)
    orientation_time = run.record.get('drone_true/time')
    orientation = run.record.get('drone_true/orientation')
    if light is None or orientation is None or orientation.size == 0:
        return values

    nearest = np.clip(
        np.searchsorted(orientation_time, clock[filming]),
        0,
        orientation_time.size - 1,
    )
    camera_to_world = Rotation.from_quat(orientation[nearest]) * Rotation.from_euler(
        'y',
        options.camera_pitch_deg,
        degrees=True,
    )
    in_camera = camera_to_world.inv().apply(light - position[filming])
    forward, left, up = in_camera[:, 0], in_camera[:, 1], in_camera[:, 2]
    in_view = (
        (forward > 0.0)
        & (np.degrees(np.abs(np.arctan2(left, forward))) <= options.horizontal_fov_deg / 2.0)
        & (np.degrees(np.abs(np.arctan2(up, forward))) <= options.vertical_fov_deg / 2.0)
    )
    values['glare_light_angle_deg'] = float(
        np.degrees(np.arctan2(np.hypot(left, up), forward)).min(),
    )
    values['glare_light_in_view_share'] = float(in_view.mean())

    return values


def pair_runs(runs: list[RunMetrics]) -> dict[tuple, dict[str, RunMetrics]]:
    """Pair key to its runs by method; only keys flown by both methods are kept."""

    grouped: dict[tuple, dict[str, RunMetrics]] = {}

    for run in runs:
        grouped.setdefault(run.pair_key, {})[run.method] = run

    return {key: arms for key, arms in grouped.items() if CINE in arms and BASELINE in arms}


def build_report(runs: list[RunMetrics]) -> dict:
    pairs = pair_runs(runs)
    conditions = sorted(
        {(key[1], key[3]) for key in pairs},
        key=lambda condition: (condition[1] is None, condition[1] or 0.0, condition[0]),
    )
    scopes = {scope_label(scenario, speed): (scenario, speed) for scenario, speed in conditions}

    # Pooling stays within one cruise speed: speed is a condition, not noise.
    for speed in dict.fromkeys(speed for _, speed in conditions):
        scopes[scope_label(POOLED, speed)] = (None, speed)

    comparisons = {}

    for scope, (scenario, speed) in scopes.items():
        scope_pairs = [
            arms for key, arms in pairs.items() if key[3] == speed and scenario in (None, key[1])
        ]
        comparisons[scope] = _scope_comparisons(scope_pairs)

    success: dict[str, dict[str, dict[str, int]]] = {}

    for run in runs:
        tally = success.setdefault(run.scope, {}).setdefault(
            run.method,
            {'successes': 0, 'runs': 0},
        )
        tally['runs'] += 1
        tally['successes'] += 0 if run.failed else 1

    return {
        'runs': len(runs),
        'pairs': len(pairs),
        'comparisons': comparisons,
        'success': success,
    }


def _scope_comparisons(scope_pairs: list[dict[str, RunMetrics]]) -> dict[str, dict]:
    comparisons = {}

    for metric in METRICS:
        both = [
            (arms[CINE].values[metric.name], arms[BASELINE].values[metric.name])
            for arms in scope_pairs
            if arms[CINE].values[metric.name] is not None
            and arms[BASELINE].values[metric.name] is not None
        ]
        cine_values = np.array([pair[0] for pair in both], dtype=float)
        baseline_values = np.array([pair[1] for pair in both], dtype=float)
        comparisons[metric.name] = {
            'claim': metric.claim,
            'lower_is_better': metric.lower_is_better,
            **paired_comparison(cine_values, baseline_values),
        }

    tested = [
        name
        for name, comparison in comparisons.items()
        if comparison['lower_is_better'] is not None and comparison['wilcoxon_p'] is not None
    ]
    adjusted = holm_adjust([comparisons[name]['wilcoxon_p'] for name in tested]) if tested else []

    for name in comparisons:
        comparisons[name]['holm_p'] = None

    for name, holm_p in zip(tested, adjusted, strict=True):
        comparisons[name]['holm_p'] = holm_p

    return comparisons


def _number(value: float | None, digits: int = 3) -> str:
    return '-' if value is None else f'{value:.{digits}f}'


def _mean_sd(mean: float | None, sd: float | None) -> str:
    if mean is None:
        return '-'

    return f'{mean:.3f} ± {sd:.3f}' if sd is not None else f'{mean:.3f}'


def format_markdown(report: dict) -> str:
    lines = [
        '# CINE against EGO-Planner: paired claim tables',
        '',
        f'{report["runs"]} runs, {report["pairs"]} CINE/baseline pairs. Difference is CINE minus '
        'baseline (Hodges-Lehmann), 95% paired bootstrap interval, exact Wilcoxon signed-rank p, '
        'Holm-adjusted over the tested claims of each table, matched-pairs rank-biserial r. '
        'Failed runs are left out of the metrics and counted in the success table.',
        '',
        '## Mission success (completed and collision-free), Wilson 95% interval',
        '',
        '| Scenario | Method | Successes | Runs | Interval |',
        '|---|---|---|---|---|',
    ]

    for scenario, methods in sorted(report['success'].items()):
        for method, tally in sorted(methods.items()):
            lower, upper = wilson_interval(tally['successes'], tally['runs'])
            lines.append(
                f'| {scenario} | {method} | {tally["successes"]} | {tally["runs"]} | '
                f'[{lower:.2f}, {upper:.2f}] |',
            )

    for scope, comparisons in report['comparisons'].items():
        lines += [
            '',
            f'## {scope}',
            '',
            '| Claim | Metric | Pairs | CINE mean ± SD | Baseline mean ± SD | Difference '
            '[95% CI] | Wilcoxon p | Holm p | r |',
            '|---|---|---|---|---|---|---|---|---|',
        ]

        for name, comparison in comparisons.items():
            interval = comparison['difference_ci95']
            interval_text = (
                f' [{interval[0]:.3f}, {interval[1]:.3f}]' if interval is not None else ''
            )
            lines.append(
                f'| {comparison["claim"]} | {name} | {comparison["pairs"]} | '
                f'{_mean_sd(comparison["cine_mean"], comparison["cine_sd"])} | '
                f'{_mean_sd(comparison["baseline_mean"], comparison["baseline_sd"])} | '
                f'{_number(comparison["difference_hodges_lehmann"])}{interval_text} | '
                f'{_number(comparison["wilcoxon_p"], 4)} | {_number(comparison["holm_p"], 4)} | '
                f'{_number(comparison["rank_biserial"], 2)} |',
            )

    lines.append('')

    return '\n'.join(lines)


def format_csv(runs: list[RunMetrics]) -> str:
    buffer = []
    header = ['run', 'batch', 'scenario', 'cruise_speed_mps', 'method', 'seed', 'failed'] + [
        metric.name for metric in METRICS
    ]
    rows = [
        [
            run.name,
            run.batch,
            run.scenario,
            '' if run.cruise_speed_mps is None else run.cruise_speed_mps,
            run.method,
            run.seed,
            int(run.failed),
        ]
        + ['' if run.values[metric.name] is None else run.values[metric.name] for metric in METRICS]
        for run in runs
    ]

    class _Lines:
        def write(self, text: str) -> None:
            buffer.append(text)

    writer = csv.writer(_Lines(), lineterminator='\n')
    writer.writerow(header)
    writer.writerows(rows)

    return ''.join(buffer)


def _default_speed_limit() -> float | None:
    if not FOCUS_CONFIG.is_file():
        return None

    focus = json.loads(FOCUS_CONFIG.read_text(encoding='utf-8'))

    return float(focus['focus_velocity_constraints']['focus_max_velocity_mps'])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('patterns', nargs='+', help='run directory globs, quoted')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument(
        '--filming-speed-limit',
        type=float,
        default=None,
        help=f'm/s; default focus_max_velocity_mps from {FOCUS_CONFIG}',
    )
    parser.add_argument('--speed-limit-margin', type=float, default=0.05)
    parser.add_argument('--image-width', type=int, default=1152)
    parser.add_argument('--image-height', type=int, default=648)
    parser.add_argument('--horizontal-fov', type=float, default=98.3, help='degrees')
    parser.add_argument('--vertical-fov', type=float, default=66.1, help='degrees')
    parser.add_argument(
        '--camera-pitch',
        type=float,
        default=0.0,
        help='degrees the optical axis tilts below the body forward axis',
    )
    arguments = parser.parse_args(argv)

    speed_limit = arguments.filming_speed_limit
    if speed_limit is None:
        speed_limit = _default_speed_limit()

    if speed_limit is None:
        print(f'no --filming-speed-limit and no {FOCUS_CONFIG}', file=sys.stderr)

        return 2

    directories = sorted(
        {
            Path(path)
            for pattern in arguments.patterns
            for path in glob.glob(pattern)
            if (Path(path) / 'eval' / 'score.json').is_file()
        },
    )
    if not directories:
        print('no scored run directories matched', file=sys.stderr)

        return 2

    options = ClaimOptions(
        filming_speed_limit_mps=speed_limit,
        speed_limit_margin_mps=arguments.speed_limit_margin,
        image_width_px=arguments.image_width,
        image_height_px=arguments.image_height,
        horizontal_fov_deg=arguments.horizontal_fov,
        vertical_fov_deg=arguments.vertical_fov,
        camera_pitch_deg=arguments.camera_pitch,
    )
    runs = collect_runs(directories, options)
    report = build_report(runs)
    out_directory = Path(arguments.out_dir)
    out_directory.mkdir(parents=True, exist_ok=True)
    (out_directory / 'runs.csv').write_text(format_csv(runs), encoding='utf-8', newline='\n')
    (out_directory / 'claims.json').write_text(
        json.dumps(report, indent=2) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    (out_directory / 'claims.md').write_text(
        format_markdown(report),
        encoding='utf-8',
        newline='\n',
    )
    print(f'{len(runs)} runs, {report["pairs"]} pairs written to {out_directory}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
