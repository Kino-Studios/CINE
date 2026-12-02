"""Plans a batch of Modal simulator runs: scenarios x methods x repeats x cruise speeds, its
cost and its cap.

Imports nothing from Modal, so bare pytest covers it; run_sim_batch.py launches the plan.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sim_cli import parse_arguments, plan_from_arguments
from sim_plan import (
    DEFAULT_SCENARIO,
    METHODS,
    NAV_SOURCES,
    PRICES_READ_ON,
    Scenario,
    SimRunPlan,
    estimate_cost,
)

DESCRIPTION = """Plan, price and launch a matrix of CINE Gazebo missions on Modal.

Each scenario (cine_gazebo/config/sim_scenarios.json) is flown by each method, --repeats
times. Repeat r gets seed --first-seed + r for every scenario and method, so a CINE run and
its baseline pair in the scorer. --cruise-speeds adds the planner's cruise speed cap as a
factor: every scenario, method and seed is flown once at each speed, and each speed gets its
own batch label, so a run pairs only with the other method at its own speed. Without
--confirm-spend this only prints the plan and its cost; with it, every run is launched in
parallel and downloaded to eval/runs/modal/ when it finishes. The batch is refused when its
ceiling cost exceeds --max-spend-usd."""


@dataclass(frozen=True)
class BatchEntry:
    scenario: str
    method: str
    repeat: int
    seed: int
    cruise_speed_mps: float | None = None


@dataclass(frozen=True)
class BatchCost:
    run_count: int
    typical_usd: float
    ceiling_usd: float
    # The runs fly in parallel, so the batch takes about as long as its longest run.
    longest_typical_seconds: int


def _positive_integer(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f'{value} is not a positive integer')

    return value


def _positive_speed(text: str) -> float:
    value = float(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f'{value} m/s is not a positive speed')

    return value


def parse_batch_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--scenarios', nargs='+', default=[DEFAULT_SCENARIO])
    parser.add_argument('--methods', nargs='+', default=list(METHODS), choices=METHODS)
    parser.add_argument('--repeats', type=_positive_integer, default=1)
    parser.add_argument('--first-seed', type=int, default=0)
    parser.add_argument(
        '--cruise-speeds',
        nargs='+',
        type=_positive_speed,
        default=None,
        metavar='MPS',
        help=(
            "cruise speed caps in m/s to fly each run at (the planner's default_max_vel); "
            'default: the config value only. The filming cap is unchanged'
        ),
    )
    parser.add_argument(
        '--max-spend-usd',
        type=float,
        required=True,
        help="refuse the batch when the sum of its runs' ceiling costs exceeds this",
    )
    parser.add_argument('--cpu', type=float, default=None, help='as run_sim_modal.py')
    parser.add_argument('--memory-gib', type=float, default=None, help='as run_sim_modal.py')
    parser.add_argument('--gpu', default=None, help='as run_sim_modal.py')
    parser.add_argument('--flight-seconds', type=int, default=None, help='as run_sim_modal.py')
    parser.add_argument('--nav-source', default=None, choices=NAV_SOURCES)
    parser.add_argument(
        '--confirm-spend',
        action='store_true',
        help='launch every run in the batch and pay for them',
    )

    return parser.parse_args(argv)


def expand_matrix(
    scenarios: list[str],
    methods: list[str],
    repeats: int,
    first_seed: int,
    cruise_speeds: Sequence[float | None] = (None,),
) -> list[BatchEntry]:
    # Repeats outermost: a batch stopped part-way has every scenario, method and speed equally
    # often.
    return [
        BatchEntry(
            scenario=scenario,
            method=method,
            repeat=repeat,
            seed=first_seed + repeat,
            cruise_speed_mps=cruise_speed_mps,
        )
        for repeat in range(repeats)
        for cruise_speed_mps in cruise_speeds
        for scenario in scenarios
        for method in methods
    ]


def speed_level_token(batch_token: str, level: int) -> str:
    """The batch label for the level-th cruise speed: the batch token counted up by the level.

    The scorer pairs runs by this label, scenario and seed, so runs at different speeds must
    not share it. Level 0 keeps the token, so a batch at one speed is labelled as before.
    """

    return f'{(int(batch_token, 16) + level) % 0x10000:04x}'


def _run_arguments(arguments: argparse.Namespace, entry: BatchEntry) -> list[str]:
    run_argv = [
        '--mode',
        'mission',
        '--scenario',
        entry.scenario,
        '--method',
        entry.method,
        '--seed',
        str(entry.seed),
    ]
    passed_through = {
        '--cruise-speed': entry.cruise_speed_mps,
        '--cpu': arguments.cpu,
        '--memory-gib': arguments.memory_gib,
        '--gpu': arguments.gpu,
        '--flight-seconds': arguments.flight_seconds,
        '--nav-source': arguments.nav_source,
    }
    for flag, value in passed_through.items():
        if value is not None:
            run_argv += [flag, str(value)]

    return run_argv


def plan_batch(
    arguments: argparse.Namespace,
    wind_names: list[str],
    scenarios: dict[str, Scenario],
    now: datetime,
    batch_token: str,
) -> tuple[list[SimRunPlan], list[str]]:
    """One plan per matrix entry, through the single-run planner, and every problem found."""

    cruise_speeds = arguments.cruise_speeds or [None]
    entries = expand_matrix(
        arguments.scenarios,
        arguments.methods,
        arguments.repeats,
        arguments.first_seed,
        cruise_speeds,
    )
    plans = []
    problems = []

    for index, entry in enumerate(entries):
        token = speed_level_token(batch_token, cruise_speeds.index(entry.cruise_speed_mps))
        plan, run_problems = plan_from_arguments(
            parse_arguments(_run_arguments(arguments, entry)),
            wind_names,
            now,
            f'{token}-{index:02d}',
            scenarios,
        )
        plans.append(plan)
        problems += [
            f'{entry.scenario}/{entry.method}/repeat {entry.repeat}: {problem}'
            for problem in run_problems
        ]

    return plans, problems


def batch_cost(plans: list[SimRunPlan]) -> BatchCost:
    estimates = [estimate_cost(plan) for plan in plans]

    return BatchCost(
        run_count=len(plans),
        typical_usd=sum(estimate.typical_usd for estimate in estimates),
        ceiling_usd=sum(estimate.ceiling_usd for estimate in estimates),
        longest_typical_seconds=max(
            (estimate.typical_seconds for estimate in estimates),
            default=0,
        ),
    )


def spend_problems(cost: BatchCost, max_spend_usd: float) -> list[str]:
    # The ceiling, not the typical cost: a batch of runs that all hit their timeout must still
    # fit, since nothing stops them part-way once launched.
    if cost.ceiling_usd <= max_spend_usd:
        return []

    return [
        f'the batch ceiling ${cost.ceiling_usd:.2f} exceeds --max-spend-usd ${max_spend_usd:.2f}; '
        'lower --repeats or the matrix, or raise the cap',
    ]


def format_batch(
    plans: list[SimRunPlan],
    cost: BatchCost,
    max_spend_usd: float,
    launching: bool,
) -> str:
    lines = [f'Batch of {cost.run_count} runs:']

    for plan in plans:
        speed = '' if plan.cruise_speed_mps is None else f' / cruise {plan.cruise_speed_mps:g} m/s'
        lines.append(
            f'  {plan.run_id}  {plan.scenario} / {plan.method} / seed {plan.seed}{speed}',
        )

    if plans:
        first = plans[0]
        lines.append(
            f'  each: {first.cpu_cores:g} cores, {first.memory_gib:g} GiB, gpu {first.gpu or "none"}, '
            f'flight {first.flight_seconds} s',
        )

    lines += [
        f'  typical total: ${cost.typical_usd:.2f}, about {cost.longest_typical_seconds / 60:.0f} min '
        'in parallel (assumed stage durations, not measured on Modal)',
        f'  ceiling total: ${cost.ceiling_usd:.2f} (every run hitting its timeout once; '
        f'Modal list prices read {PRICES_READ_ON})',
        f'  cap: ${max_spend_usd:.2f}, checked against the ceiling total',
        '  not included: the one-time image build, which the pricing page does not price',
    ]

    if not launching:
        lines.append(
            f'Nothing was launched. Add --confirm-spend to launch all {cost.run_count} runs.',
        )

    return '\n'.join(lines)
