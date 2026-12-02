#!/usr/bin/env python3
"""Export one CINE result set as a self-describing folder and zip: raw runs, tables, README.

    python tools/export_results.py NAME --runs 'eval/runs/modal/*_ab12-*' [...] \\
        [--superseded 'eval/runs/modal/*_cd34-*' ...] [--note TEXT] [--out-root DIR]
    python tools/export_results.py --spec selection.json

The spec file holds the same fields as JSON (name, runs, superseded, note, out_root); flags
given beside it win. Globs are relative to the repository root. The paired statistics are
cine_eval.claims run in-process on the `runs` globs, so the tables here are that script's
numbers reshaped, never recomputed. Superseded runs get their raw files and per-run metrics
in superseded/ and stay out of every statistic.

Writes <out-root>/cine_results_<NAME>/ and <out-root>/cine_results_<NAME>.zip.
"""

import argparse
import csv
import datetime
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = Path.home() / 'Downloads'
RUN_COLUMNS = ('run', 'batch', 'scenario', 'cruise_speed_mps', 'method', 'seed', 'failed')
PAIR_KEY_COLUMNS = ('batch', 'scenario', 'seed', 'cruise_speed_mps')
CINE = 'cine'
BASELINE = 'baseline'
HOLM_ALPHA = 0.05
# Published name to its source inside a run directory; the .mcap bags are left out on purpose.
RAW_FILES = {
    'run.json': Path('bag') / 'run.json',
    'plan.json': Path('plan.json'),
    'score.json': Path('eval') / 'score.json',
    'result.json': Path('result.json'),
}
STATS_COLUMNS = (
    'table',
    'claim',
    'metric',
    'pairs',
    'cine_mean',
    'cine_sd',
    'baseline_mean',
    'baseline_sd',
    'difference_hodges_lehmann',
    'ci95_low',
    'ci95_high',
    'wilcoxon_p',
    'holm_p',
    'rank_biserial',
    'direction',
    'in_holm_family',
    'significant_holm_0.05',
)
SUCCESS_COLUMNS = ('table', 'method', 'successes', 'runs', 'rate', 'wilson_low', 'wilson_high')
# Pre-registered in eval/paper_protocol.md (Analysis plan): parity is claimed only if the whole
# 95% interval of the CINE minus baseline difference lies within this margin.
EQUIVALENCE_MARGINS = {'rms_jerk_mps3': 0.05}
EQUIVALENCE_COLUMNS = (
    'table',
    'metric',
    'pairs',
    'margin',
    'difference_hodges_lehmann',
    'ci95_low',
    'ci95_high',
    'equivalent',
)


@dataclass
class ExportSpec:
    name: str
    runs: list[str]
    superseded: list[str] = field(default_factory=list)
    note: str = ''
    out_root: Path = DEFAULT_OUT_ROOT
    overwrite: bool = False


def resolve_spec(argv: list[str]) -> ExportSpec:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('name', nargs='?', help='result set name, e.g. 2026-12-01_prefix')
    parser.add_argument('--runs', nargs='+', help='run directory globs that enter the stats')
    parser.add_argument('--superseded', nargs='+', help='globs exported apart, never in stats')
    parser.add_argument('--note', help='run-selection note copied into the README')
    parser.add_argument('--out-root', help=f'default {DEFAULT_OUT_ROOT}')
    parser.add_argument('--spec', help='JSON file with name, runs, superseded, note, out_root')
    parser.add_argument('--overwrite', action='store_true', help='replace an existing export')
    arguments = parser.parse_args(argv)

    from_file = {}

    if arguments.spec:
        from_file = json.loads(Path(arguments.spec).read_text(encoding='utf-8'))

    name = arguments.name or from_file.get('name')
    runs = arguments.runs or from_file.get('runs')
    if not name or not runs:
        parser.error('a name and at least one --runs glob are required (flags or --spec)')

    return ExportSpec(
        name=name,
        runs=list(runs),
        superseded=list(arguments.superseded or from_file.get('superseded') or []),
        note=arguments.note or from_file.get('note') or '',
        out_root=Path(arguments.out_root or from_file.get('out_root') or DEFAULT_OUT_ROOT),
        overwrite=arguments.overwrite,
    )


def _sort_key(value: str):
    return (0, float(value), '') if _is_number(value) else (1, 0.0, value)


def _is_number(value: str) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False

    return True


def build_pair_rows(runs_rows: list[dict]) -> list[dict]:
    """One row per CINE/baseline pair from claims' runs.csv rows, keyed as claims pairs them."""

    if not runs_rows:
        return []

    metric_names = [column for column in runs_rows[0] if column not in RUN_COLUMNS]
    arms: dict[tuple, dict[str, dict]] = {}

    for row in runs_rows:
        key = tuple(row[column] for column in PAIR_KEY_COLUMNS)
        if row['method'] in arms.setdefault(key, {}):
            # claims keeps the later run too; say so rather than hide it.
            print(f'warning: two {row["method"]} runs share pair key {key}', file=sys.stderr)

        arms[key][row['method']] = row

    pair_rows = []

    for key, by_method in arms.items():
        if CINE not in by_method or BASELINE not in by_method:
            continue

        cine, baseline = by_method[CINE], by_method[BASELINE]
        pair = dict(zip(PAIR_KEY_COLUMNS, key, strict=True))
        pair.update(
            cine_run=cine['run'],
            baseline_run=baseline['run'],
            cine_failed=cine['failed'],
            baseline_failed=baseline['failed'],
        )

        for metric in metric_names:
            cine_value, baseline_value = cine[metric], baseline[metric]
            pair[f'cine_{metric}'] = cine_value
            pair[f'baseline_{metric}'] = baseline_value
            both = cine_value != '' and baseline_value != ''
            pair[f'difference_{metric}'] = float(cine_value) - float(baseline_value) if both else ''

        pair_rows.append(pair)

    column_order = ('scenario', 'cruise_speed_mps', 'batch', 'seed')
    pair_rows.sort(key=lambda pair: [_sort_key(pair[column]) for column in column_order])

    return [
        {
            'scenario': pair['scenario'],
            'cruise_speed_mps': pair['cruise_speed_mps'],
            'seed': pair['seed'],
            'batch': pair['batch'],
            **{column: value for column, value in pair.items() if column not in PAIR_KEY_COLUMNS},
        }
        for pair in pair_rows
    ]


def _blank_if_none(value):
    return '' if value is None else value


def build_stats_rows(report: dict) -> list[dict]:
    """One row per claim table and metric, copied from claims.json without recomputing."""

    rows = []

    for table, comparisons in report['comparisons'].items():
        for metric, comparison in comparisons.items():
            interval = comparison['difference_ci95'] or [None, None]
            lower_is_better = comparison['lower_is_better']
            holm_p = comparison['holm_p']

            if lower_is_better is None:
                direction = 'descriptive'
            else:
                direction = 'lower_is_better' if lower_is_better else 'higher_is_better'

            if holm_p is None:
                significant = ''
            else:
                significant = 'yes' if holm_p < HOLM_ALPHA else 'no'

            values = {
                'table': table,
                'claim': comparison['claim'],
                'metric': metric,
                'pairs': comparison['pairs'],
                'cine_mean': comparison['cine_mean'],
                'cine_sd': comparison['cine_sd'],
                'baseline_mean': comparison['baseline_mean'],
                'baseline_sd': comparison['baseline_sd'],
                'difference_hodges_lehmann': comparison['difference_hodges_lehmann'],
                'ci95_low': interval[0],
                'ci95_high': interval[1],
                'wilcoxon_p': comparison['wilcoxon_p'],
                'holm_p': holm_p,
                'rank_biserial': comparison['rank_biserial'],
                'direction': direction,
                'in_holm_family': 'no' if holm_p is None else 'yes',
                'significant_holm_0.05': significant,
            }
            rows.append({column: _blank_if_none(values[column]) for column in STATS_COLUMNS})

    return rows


def build_equivalence_rows(stats_rows: list[dict]) -> list[dict]:
    """Equivalence verdict per table for each metric with a pre-registered margin."""

    rows = []

    for stats_row in stats_rows:
        margin = EQUIVALENCE_MARGINS.get(stats_row['metric'])
        if margin is None:
            continue

        low, high = stats_row['ci95_low'], stats_row['ci95_high']
        if low == '' or high == '':
            equivalent = ''
        else:
            equivalent = 'yes' if -margin <= float(low) and float(high) <= margin else 'no'

        rows.append(
            {
                'table': stats_row['table'],
                'metric': stats_row['metric'],
                'pairs': stats_row['pairs'],
                'margin': margin,
                'difference_hodges_lehmann': stats_row['difference_hodges_lehmann'],
                'ci95_low': low,
                'ci95_high': high,
                'equivalent': equivalent,
            },
        )

    return rows


def build_success_rows(report: dict) -> list[dict]:
    """Mission success (completed and collision-free) per table and method, Wilson 95%."""

    from cine_eval.statistics import wilson_interval

    rows = []

    for table, methods in sorted(report['success'].items()):
        for method, tally in sorted(methods.items()):
            lower, upper = wilson_interval(tally['successes'], tally['runs'])
            rows.append(
                {
                    'table': table,
                    'method': method,
                    'successes': tally['successes'],
                    'runs': tally['runs'],
                    'rate': tally['successes'] / tally['runs'],
                    'wilson_low': lower,
                    'wilson_high': upper,
                },
            )

    return rows


def _columns(name: str, values: np.ndarray) -> tuple[list[str], np.ndarray]:
    if values.dtype == bool:
        values = values.astype(int)

    if values.ndim == 1:
        return [name], values[:, None]

    flat = values.reshape(values.shape[0], -1)

    return [f'{name}_{index}' for index in range(flat.shape[1])], flat


def channel_tables(metrics_path: Path) -> dict[str, list[list]]:
    """metrics.npz as one table per channel: header row, then rows of time and its series.

    A series whose length differs from its channel's time gets a table of its own,
    `<channel>__<series>`, rather than being padded.
    """

    with np.load(metrics_path) as metrics_file:
        arrays = {key: metrics_file[key] for key in metrics_file.files}

    by_channel: dict[str, dict[str, np.ndarray]] = {}

    for key, values in arrays.items():
        channel, _, series = key.partition('/')
        by_channel.setdefault(channel, {})[series or channel] = values

    tables = {}

    for channel, series_by_name in by_channel.items():
        # Without a time series the first series sets the channel's length.
        reference = series_by_name.get('time', next(iter(series_by_name.values())))
        length = reference.shape[0]
        header, blocks = [], []
        ordered = sorted(series_by_name.items(), key=lambda item: item[0] != 'time')
        for series, values in ordered:
            names, block = _columns(series, np.asarray(values))
            if block.shape[0] != length:
                tables[f'{channel}__{series}'] = [names, *block.tolist()]
                continue

            header += names
            blocks.append(block)

        if blocks:
            columns = [column.tolist() for block in blocks for column in block.T]
            tables[channel] = [header, *(list(row) for row in zip(*columns, strict=True))]

    return tables


def _write_csv(path: Path, rows: list, header: list | tuple | None = None) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open('w', encoding='utf-8', newline='') as file_handle:
        if header is not None:
            writer = csv.DictWriter(file_handle, fieldnames=list(header), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)

            return len(rows)

        writer = csv.writer(file_handle, lineterminator='\n')
        writer.writerows(rows)

    return max(len(rows) - 1, 0)


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as file_handle:
        return list(csv.DictReader(file_handle))


def resolve_run_directories(patterns: list[str]) -> list[Path]:
    """Scored run directories matching any glob, the same filter claims applies."""

    return sorted(
        {
            Path(path)
            for pattern in patterns
            for path in glob.glob(pattern)
            if (Path(path) / 'eval' / 'score.json').is_file()
        },
    )


def recorded_tables(record_path: Path) -> dict[str, list[list]]:
    """record.npz as one table per stream, with yaw in degrees beside any xyzw orientation."""

    tables = channel_tables(record_path)

    with np.load(record_path) as record_file:
        for stream, rows in tables.items():
            key = f'{stream}/orientation'
            if key not in record_file.files or len(rows) - 1 != record_file[key].shape[0]:
                continue

            x, y, z, w = np.asarray(record_file[key], dtype=float).T
            yaw_deg = np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
            rows[0].append('yaw_deg')

            for row, yaw in zip(rows[1:], yaw_deg.tolist()):
                row.append(yaw)

    return tables


def export_raw_runs(directories: list[Path], destination: Path) -> dict[str, int]:
    """Copy each whole run directory, its JSON files, and its npz files as per-stream CSVs."""

    counts = {
        'runs': 0,
        'json_files': 0,
        'timeseries_csvs': 0,
        'recorded_csvs': 0,
        'original_files': 0,
        'missing_files': 0,
    }

    for directory in directories:
        run_destination = destination / directory.name
        run_destination.mkdir(parents=True, exist_ok=True)
        counts['runs'] += 1
        shutil.copytree(directory, run_destination / 'original', dirs_exist_ok=True)
        counts['original_files'] += sum(1 for path in directory.rglob('*') if path.is_file())

        for published, source in RAW_FILES.items():
            if (directory / source).is_file():
                shutil.copy2(directory / source, run_destination / published)
                counts['json_files'] += 1
            else:
                counts['missing_files'] += 1

        record_path = directory / 'eval' / 'record.npz'
        if record_path.is_file():
            for stream, rows in recorded_tables(record_path).items():
                _write_csv(run_destination / 'recorded' / f'{stream}.csv', rows)
                counts['recorded_csvs'] += 1
        else:
            counts['missing_files'] += 1

        metrics_path = directory / 'eval' / 'metrics.npz'
        if not metrics_path.is_file():
            counts['missing_files'] += 1
            continue

        for channel, rows in channel_tables(metrics_path).items():
            _write_csv(run_destination / 'timeseries' / f'{channel}.csv', rows)
            counts['timeseries_csvs'] += 1

    return counts


def _run_claims(patterns: list[str], out_directory: Path) -> None:
    from cine_eval import claims

    status = claims.main([*patterns, '--out-dir', str(out_directory)])
    if status != 0:
        raise SystemExit(f'cine_eval.claims exited {status}')


def _git_state() -> str:
    try:
        commit = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        ).stdout.strip()
        dirty = subprocess.run(
            ['git', 'status', '--porcelain'],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown (git unavailable)'

    return f'{commit}{" with uncommitted changes" if dirty else ""}'


def _manifest(folder: Path) -> list[dict]:
    entries = []

    for path in sorted(folder.rglob('*')):
        if not path.is_file():
            continue

        rows = ''

        if path.suffix == '.csv':
            with path.open(encoding='utf-8') as file_handle:
                rows = max(sum(1 for _ in file_handle) - 1, 0)

        entries.append(
            {
                'path': path.relative_to(folder).as_posix(),
                'bytes': path.stat().st_size,
                'data_rows': rows,
            },
        )

    return entries


def _bullets(items: list[str]) -> str:
    return '\n'.join(f'- `{item}`' for item in items) if items else '- none'


def format_readme(
    spec: ExportSpec,
    report: dict,
    command: str,
    counts: dict,
    manifest: list[dict],
) -> str:
    top_level = [
        entry
        for entry in manifest
        if not entry['path'].startswith(('raw/runs/', 'superseded/runs/'))
    ]
    manifest_lines = '\n'.join(
        f'| `{entry["path"]}` | {entry["data_rows"]} | {entry["bytes"]} |' for entry in top_level
    )
    tables = ', '.join(f'`{table}`' for table in report['comparisons'])
    superseded_section = (
        f'{counts["superseded"]["runs"]} runs, selected by:\n\n{_bullets(spec.superseded)}\n\n'
        'Their raw files are in `superseded/runs/` and their per-run metrics (the same '
        'cine_eval.claims computation, run on these runs alone) in '
        '`superseded/runs_superseded.csv`. They enter no statistic in `processed/`.'
        if spec.superseded
        else 'None.'
    )

    return f"""# CINE results: {spec.name}

Exported {datetime.date.today().isoformat()} from repository commit {_git_state()}.
{report['runs']} runs in {report['pairs']} CINE/baseline pairs enter the statistics. Tables:
{tables}.

## Run selection

Runs that enter the statistics (globs relative to the repository root; a directory counts
only if it holds `eval/score.json`):

{_bullets(spec.runs)}

{spec.note}

Superseded runs: {superseded_section}

## How it was produced

```
{command}
```

The tool runs `python -m cine_eval.claims <the runs globs> --out-dir processed` in-process
(cine_eval/cine_eval/claims.py), copies its `runs.csv`, `claims.json` and `claims.md`
unchanged, and reshapes `runs.csv` and `claims.json` into `pairs.csv`, `stats.csv` and
`success.csv` without recomputing any statistic.

## Statistical method

A CINE run pairs with the baseline (EGO-Planner) run of the same batch label, scenario, seed
and cruise speed. A run that did not complete or that collided is left out of every metric
and counted in the success table instead. Each table (one per scenario and cruise speed,
plus `pooled`, all scenarios at one cruise speed) reports, per metric, the Hodges-Lehmann
estimate of the CINE minus baseline difference (the median of the pairwise Walsh averages
of the paired differences), a 95% paired bootstrap interval for it, the exact Wilcoxon
signed-rank p, the Holm-adjusted p and the matched-pairs rank-biserial r. Holm adjustment
runs within each table over that table's tested claims only. Metrics whose claim is
`descriptive` (the glare metrics, subject clearance, peak mission speed, filming and
mission duration) are reported but never tested and sit outside the Holm family.
`direction` says whether a lower or a higher value is the better one for the claim.
Mission success uses the Wilson 95% score interval. Smoothness parity is claimed only where
the whole 95% interval of the `rms_jerk_mps3` difference lies within ±0.05 m/s³
(`equivalence.csv`), which is stricter than a 90% two one-sided test.

## Files

- `processed/runs.csv`: one row per run, every per-run metric from cine_eval.claims;
  blank where the run failed or the metric does not apply.
- `processed/pairs.csv`: one row per CINE/baseline pair: scenario, cruise speed, seed,
  batch, both run names and failure flags, then `cine_<metric>`, `baseline_<metric>` and
  `difference_<metric>` (CINE minus baseline, blank unless both values exist).
- `processed/stats.csv`: one row per table and metric, the numbers in `claims.json`
  flattened; `significant_holm_0.05` is blank for rows outside the Holm family.
- `processed/equivalence.csv`: per table, the pre-registered smoothness equivalence check:
  margin, difference, interval, and `equivalent` (yes, no, or blank without an interval).
- `processed/success.csv`: completed and collision-free runs per table and method, rate
  and Wilson 95% interval.
- `processed/claims.md`, `processed/claims.json`: cine_eval.claims output, unchanged.
- `raw/runs/<run directory>/`: `run.json` (the simulator's record of scenario, method,
  seed and jitter), `plan.json` (the launch plan claims reads to pair runs), `score.json`
  (the scorer's per-channel summaries), `result.json` (the cloud run's outcome), and
  `timeseries/<channel>.csv`, the scorer's metrics.npz converted to one CSV per channel
  with `time` first, and `recorded/<stream>.csv`, the extracted flight record (record.npz):
  true and estimated drone and subject position and xyzw orientation with `yaw_deg`, the
  estimate's velocity, setpoints, per-frame detection centre pixel, framing flag, focus
  target and glare, each with its own `time` (simulation seconds) first, and
  `original/`, a byte-for-byte copy of the whole run directory as it came back from the
  cloud: the flight bag (`bag/*.mcap` with `metadata.yaml`), `launch.log`, `samples.jsonl`,
  `eval/record.npz`, `eval/record.json`, `eval/metrics.npz` and `eval/score.json`.
- `superseded/`: runs kept for the record but replaced; see Run selection.
- `selection.json`: the run selection as a spec file for `--spec`.
- `manifest.csv`: every file in this folder with its size and CSV data-row count.

## Manifest

{counts['raw']['runs']} run directories in `raw/runs/` holding {counts['raw']['json_files']}
JSON files, {counts['raw']['timeseries_csvs']} time-series CSVs and
{counts['raw']['recorded_csvs']} recorded-stream CSVs, plus
{counts['raw']['original_files']} original run files; files missing from
the source runs: {counts['raw']['missing_files']}.

| File | Data rows | Bytes |
|---|---|---|
{manifest_lines}
"""


def export(spec: ExportSpec, command: str) -> tuple[Path, Path]:
    out_root = spec.out_root.resolve()
    folder = out_root / f'cine_results_{spec.name}'
    zip_path = folder.with_suffix('.zip')
    if folder.exists() or zip_path.exists():
        if not spec.overwrite:
            raise SystemExit(f'{folder} or its zip already exists; pass --overwrite to replace')

        shutil.rmtree(folder, ignore_errors=True)
        zip_path.unlink(missing_ok=True)

    run_directories = resolve_run_directories(spec.runs)
    superseded_directories = resolve_run_directories(spec.superseded)
    overlap = set(run_directories) & set(superseded_directories)
    if overlap:
        raise SystemExit(f'runs listed both as results and superseded: {sorted(overlap)}')

    if not run_directories:
        raise SystemExit('no scored run directories matched the runs globs')

    processed = folder / 'processed'
    _run_claims(spec.runs, processed)
    report = json.loads((processed / 'claims.json').read_text(encoding='utf-8'))
    if report['runs'] != len(run_directories):
        raise SystemExit(f'claims saw {report["runs"]} runs, globs matched {len(run_directories)}')

    runs_rows = _read_csv(processed / 'runs.csv')
    pair_rows = build_pair_rows(runs_rows)
    if len(pair_rows) != report['pairs']:
        raise SystemExit(f'{len(pair_rows)} pairs rebuilt, claims reports {report["pairs"]}')

    _write_csv(processed / 'pairs.csv', pair_rows, list(pair_rows[0]) if pair_rows else [])
    stats_rows = build_stats_rows(report)
    _write_csv(processed / 'stats.csv', stats_rows, STATS_COLUMNS)
    _write_csv(
        processed / 'equivalence.csv',
        build_equivalence_rows(stats_rows),
        EQUIVALENCE_COLUMNS,
    )
    _write_csv(processed / 'success.csv', build_success_rows(report), SUCCESS_COLUMNS)

    counts = {
        'raw': export_raw_runs(run_directories, folder / 'raw' / 'runs'),
        'superseded': {'runs': 0},
    }

    if superseded_directories:
        counts['superseded'] = export_raw_runs(
            superseded_directories,
            folder / 'superseded' / 'runs',
        )

        with tempfile.TemporaryDirectory() as scratch:
            _run_claims(spec.superseded, Path(scratch))
            shutil.copy2(
                Path(scratch) / 'runs.csv',
                folder / 'superseded' / 'runs_superseded.csv',
            )

        (folder / 'superseded' / 'SUPERSEDED.md').write_text(
            '# Superseded runs: not part of the results\n\n'
            f'{spec.note}\n\nThese runs were replaced and enter no statistic in processed/.\n',
            encoding='utf-8',
        )

    (folder / 'selection.json').write_text(
        json.dumps(
            {
                'name': spec.name,
                'runs': spec.runs,
                'superseded': spec.superseded,
                'note': spec.note,
            },
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )
    manifest = _manifest(folder)
    readme = format_readme(spec, report, command, counts, manifest)
    (folder / 'README.md').write_text(readme, encoding='utf-8')
    manifest = _manifest(folder)
    _write_csv(folder / 'manifest.csv', manifest, ('path', 'bytes', 'data_rows'))

    shutil.make_archive(str(folder), 'zip', root_dir=out_root, base_dir=folder.name)

    with zipfile.ZipFile(zip_path) as archive:
        broken = archive.testzip()
        if broken is not None:
            raise SystemExit(f'zip member {broken} failed its CRC check')

        print(f'{zip_path}: {len(archive.namelist())} entries, CRC check passed')

    return folder, zip_path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    spec = resolve_spec(argv)
    command = shlex.join(['python', 'tools/export_results.py', *argv])
    sys.path.insert(0, str(REPO_ROOT / 'cine_eval'))
    # Globs and claims' config path are relative to the repository root.
    spec.out_root = spec.out_root.resolve()
    os.chdir(REPO_ROOT)
    folder, zip_path = export(spec, command)
    print(f'wrote {folder}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
