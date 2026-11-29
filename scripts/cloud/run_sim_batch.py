"""Launch a matrix of CINE Gazebo missions on Modal in parallel and download each result.

Usage: python scripts/cloud/run_sim_batch.py --max-spend-usd 20 \\
           --scenarios open_field obstacles_near_subject windy --repeats 3

Without --confirm-spend this prints the batch and its cost and launches nothing. The plan
logic lives in sim_batch.py; this file only adds the Modal calls, reusing run_sim_modal.py's
app, remote function and download.
"""

import secrets
import sys
from dataclasses import asdict, replace
from datetime import datetime

import modal
from run_sim_modal import (
    MIB_PER_GIB,
    REPO_ROOT,
    SCENARIOS,
    SOURCE_REPOSITORIES,
    WIND_PROFILES,
    _source_directory,
    _wait_for,
    app,
    download_run,
    fly_simulator,
    print_summary,
    use_utf8_output,
)
from sim_batch import (
    batch_cost,
    format_batch,
    parse_batch_arguments,
    plan_batch,
    spend_problems,
)
from sim_cli import plan_with_git_state
from sim_plan import SimRunPlan, parse_scenarios, time_budget, wind_profile_names


def _configured_function(plan: SimRunPlan):
    memory_mib = int(plan.memory_gib * MIB_PER_GIB)

    return fly_simulator.with_options(
        cpu=(plan.cpu_cores, plan.cpu_cores),
        memory=(memory_mib, memory_mib),
        gpu=plan.gpu,
        timeout=time_budget(plan).function_timeout_seconds,
    )


def _launch_and_wait(plans: list[SimRunPlan]) -> None:
    with modal.enable_output(), app.run(detach=True):
        calls = []

        for plan in plans:
            call = _configured_function(plan).spawn(asdict(plan))
            calls.append((plan, call))
            print(f'Launched {plan.run_id} as call {call.object_id}.', flush=True)

        print(
            'If this terminal disconnects the runs continue; fetch each with '
            'run_sim_modal.py --fetch <run id>.',
        )

        try:
            for plan, call in calls:
                try:
                    _wait_for(call)
                    print(f'{plan.run_id} finished.', flush=True)
                # Broad on purpose: one failed or timed-out run must not stop the wait for
                # the others; whatever it saved is still fetched below.
                except Exception as exception:
                    print(f'{plan.run_id} ended with {type(exception).__name__}: {exception}')
        except KeyboardInterrupt:
            print('Stopped waiting. The runs continue on Modal; fetch them with --fetch:')
            print('\n'.join(f'  {plan.run_id}' for plan in plans))

            raise


def main(argv: list[str] | None = None) -> int:
    use_utf8_output()
    arguments = parse_batch_arguments(argv)

    plans, problems = plan_batch(
        arguments,
        wind_profile_names(WIND_PROFILES.read_text(encoding='utf-8')),
        parse_scenarios(SCENARIOS.read_text(encoding='utf-8')),
        datetime.now(),
        secrets.token_hex(2),
    )
    # One git read for the batch: every run uploads the same working tree.
    if plans:
        stamped = plan_with_git_state(plans[0], REPO_ROOT)
        plans = [
            replace(plan, git_commit=stamped.git_commit, git_dirty=stamped.git_dirty)
            for plan in plans
        ]

    cost = batch_cost(plans)
    problems += spend_problems(cost, arguments.max_spend_usd)
    problems += [
        f'missing source checkout next to CINE: {_source_directory(name)}'
        for name in SOURCE_REPOSITORIES
        if not _source_directory(name).is_dir()
    ]

    launching = arguments.confirm_spend and not problems
    print(format_batch(plans, cost, arguments.max_spend_usd, launching=launching))

    if problems:
        print('The batch is not valid:\n  ' + '\n  '.join(problems))

        return 2

    if not arguments.confirm_spend:
        return 0

    try:
        _launch_and_wait(plans)
    except KeyboardInterrupt:
        return 130

    statuses = [print_summary(download_run(plan.run_id)) for plan in plans]

    return 0 if not any(statuses) else 1


if __name__ == '__main__':
    sys.exit(main())
