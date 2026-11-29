"""One row per scenario and method, mean ± sample deviation over repeats, from scored Modal runs.

Usage: python -m cine_eval.matrix_table [eval/runs/modal] [--markdown table.md] [--csv table.csv]

Each run directory holds plan.json (scenario and method) and eval/score.json (from
`python -m cine_eval`). A run whose plan.json names no scenario predates the scenario catalog
and the standing subject, so it is grouped apart rather than with the default scenario. A
metric counts only from channels whose status is 'ok'; each cell reports how many runs it
averages. Standard library only, so it runs in the cloud runner's environment too.
"""

import argparse
import csv
import io
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_RUNS_ROOT = Path('eval/runs/modal')
PRE_CATALOG_SCENARIO = 'pre-catalog'
DEFAULT_METHOD = 'cine'
OK_STATUS = 'ok'


@dataclass(frozen=True)
class Metric:
    key: str
    channel: str
    label: str


METRICS = (
    Metric('completed', 'mission', 'mission completed'),
    Metric('collision_free', 'clearance', 'collision free'),
    Metric('min_subject_clearance_m', 'clearance', 'min subject clearance (m)'),
    Metric('held_share', 'focus', 'focus held share'),
    Metric('filming_s', 'focus', 'filming (s)'),
    Metric('peak_speed_mps', 'motion', 'peak filming speed (m/s)'),
    Metric('sparc', 'motion', 'SPARC'),
    Metric('median_error_m', 'estimate', 'median estimate error (m)'),
)


@dataclass(frozen=True)
class ScoredRun:
    name: str
    scenario: str
    method: str
    values: dict[str, float]


@dataclass(frozen=True)
class CollectedRuns:
    runs: list[ScoredRun]
    unscored: list[str]


@dataclass(frozen=True)
class Statistic:
    mean: float | None
    std: float | None
    count: int


@dataclass(frozen=True)
class MatrixRow:
    scenario: str
    method: str
    run_count: int
    metrics: dict[str, Statistic]


def _metric_values(score: dict) -> dict[str, float]:
    channels = score.get('channels', {})
    values = {}

    for metric in METRICS:
        channel = channels.get(metric.channel, {})
        if channel.get('status') != OK_STATUS:
            continue

        value = (channel.get('summary') or {}).get(metric.key)
        if isinstance(value, bool | int | float):
            values[metric.key] = float(value)

    return values


def collect_runs(runs_root: Path) -> CollectedRuns:
    runs = []
    unscored = []

    for run_directory in sorted(path for path in Path(runs_root).iterdir() if path.is_dir()):
        score_path = run_directory / 'eval' / 'score.json'
        plan_path = run_directory / 'plan.json'

        if not score_path.is_file():
            unscored.append(run_directory.name)
            continue

        plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
        runs.append(
            ScoredRun(
                name=run_directory.name,
                scenario=plan.get('scenario', PRE_CATALOG_SCENARIO),
                method=plan.get('method', DEFAULT_METHOD),
                values=_metric_values(json.loads(score_path.read_text())),
            ),
        )

    return CollectedRuns(runs=runs, unscored=unscored)


def _statistic(values: list[float]) -> Statistic:
    if not values:
        return Statistic(mean=None, std=None, count=0)

    deviation = statistics.stdev(values) if len(values) > 1 else None

    return Statistic(mean=statistics.fmean(values), std=deviation, count=len(values))


def summarise(runs: list[ScoredRun]) -> list[MatrixRow]:
    groups: dict[tuple[str, str], list[ScoredRun]] = {}

    for run in runs:
        groups.setdefault((run.scenario, run.method), []).append(run)

    return [
        MatrixRow(
            scenario=scenario,
            method=method,
            run_count=len(group),
            metrics={
                metric.key: _statistic(
                    [run.values[metric.key] for run in group if metric.key in run.values],
                )
                for metric in METRICS
            },
        )
        for (scenario, method), group in sorted(groups.items())
    ]


def _cell(statistic: Statistic) -> str:
    if statistic.mean is None:
        return 'n/a'

    if statistic.std is None:
        return f'{statistic.mean:.2f}'

    return f'{statistic.mean:.2f} ± {statistic.std:.2f}'


def format_markdown(rows: list[MatrixRow]) -> str:
    header = ['scenario', 'method', 'runs', *(metric.label for metric in METRICS)]
    lines = [
        '| ' + ' | '.join(header) + ' |',
        '|' + '|'.join('---' for _ in header) + '|',
    ]

    for row in rows:
        cells = [row.scenario, row.method, str(row.run_count)]
        cells += [_cell(row.metrics[metric.key]) for metric in METRICS]
        lines.append('| ' + ' | '.join(cells) + ' |')

    return '\n'.join(lines)


def format_csv(rows: list[MatrixRow]) -> str:
    columns = ['scenario', 'method', 'runs']

    for metric in METRICS:
        columns += [f'{metric.key}_mean', f'{metric.key}_std', f'{metric.key}_n']

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(columns)

    for row in rows:
        cells = [row.scenario, row.method, row.run_count]

        for metric in METRICS:
            statistic = row.metrics[metric.key]
            cells += [
                '' if statistic.mean is None else repr(statistic.mean),
                '' if statistic.std is None else repr(statistic.std),
                statistic.count,
            ]

        writer.writerow(cells)

    return buffer.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('runs_root', nargs='?', type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument('--markdown', type=Path, help='also write the Markdown table here')
    parser.add_argument('--csv', type=Path, help='write the CSV table here')
    arguments = parser.parse_args(argv)
    if not arguments.runs_root.is_dir():
        print(f'{arguments.runs_root} is not a directory', file=sys.stderr)

        return 2

    collected = collect_runs(arguments.runs_root)
    rows = summarise(collected.runs)
    markdown = format_markdown(rows)
    # Windows redirects stdout in the locale code page, which has no ± sign.
    sys.stdout.reconfigure(encoding='utf-8')
    print(markdown)

    if collected.unscored:
        print(f'\nNo eval/score.json, left out: {", ".join(collected.unscored)}')

    if arguments.markdown:
        arguments.markdown.write_text(markdown + '\n', encoding='utf-8')

    if arguments.csv:
        arguments.csv.write_text(format_csv(rows), encoding='utf-8')

    return 0


if __name__ == '__main__':
    sys.exit(main())
