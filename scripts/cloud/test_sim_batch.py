"""Tests for planning a batch of Modal runs, which needs no Modal install."""

from datetime import datetime

import pytest
from sim_batch import (
    BatchCost,
    BatchEntry,
    batch_cost,
    expand_matrix,
    format_batch,
    parse_batch_arguments,
    plan_batch,
    spend_problems,
)
from sim_plan import Scenario

WIND_NAMES = ['calm', 'gusty']
NOW = datetime(2026, 11, 20, 12, 0, 0)
SCENARIOS = {
    'cine_field_mission': Scenario(
        name='cine_field_mission',
        label='test field',
        world='cine_field',
        wind='calm',
    ),
    'windy': Scenario(
        name='windy',
        label='gusty field',
        world='cine_field',
        wind='gusty',
    ),
    'open_field': Scenario(
        name='open_field',
        label='open field',
        world='open_field',
        wind='calm',
    ),
}


def _arguments(*extra):
    return parse_batch_arguments(['--max-spend-usd', '20', *extra])


def test_the_matrix_holds_every_scenario_method_and_repeat_once():
    entries = expand_matrix(['open_field', 'windy'], ['cine', 'baseline'], repeats=3, first_seed=0)

    assert len(set(entries)) == 12


def test_the_matrix_lists_repeats_outermost_so_a_cut_short_batch_stays_balanced():
    entries = expand_matrix(['open_field', 'windy'], ['cine', 'baseline'], repeats=2, first_seed=0)

    assert entries[:4] == [
        BatchEntry(scenario='open_field', method='cine', repeat=0, seed=0),
        BatchEntry(scenario='open_field', method='baseline', repeat=0, seed=0),
        BatchEntry(scenario='windy', method='cine', repeat=0, seed=0),
        BatchEntry(scenario='windy', method='baseline', repeat=0, seed=0),
    ]


def test_a_cine_run_and_its_baseline_share_a_seed_so_they_pair():
    entries = expand_matrix(['windy'], ['cine', 'baseline'], repeats=2, first_seed=10)

    assert [(entry.method, entry.seed) for entry in entries] == [
        ('cine', 10),
        ('baseline', 10),
        ('cine', 11),
        ('baseline', 11),
    ]


def test_zero_repeats_is_refused():
    with pytest.raises(SystemExit):
        _arguments('--repeats', '0')


def test_the_batch_is_a_dry_run_unless_spend_is_confirmed():
    assert _arguments().confirm_spend is False


def test_the_spend_cap_is_required():
    with pytest.raises(SystemExit):
        parse_batch_arguments([])


def test_every_planned_run_flies_its_scenario_and_method_with_its_seed():
    arguments = _arguments('--scenarios', 'windy', '--methods', 'baseline', '--repeats', '1')

    plans, problems = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')

    assert [(plan.scenario, plan.method, plan.wind, plan.seed) for plan in plans] == [
        ('windy', 'baseline', 'gusty', 0),
    ]
    assert problems == []


def test_planned_run_ids_are_unique_and_share_the_batch_token():
    arguments = _arguments('--scenarios', 'windy', 'open_field', '--repeats', '3')

    plans, _ = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')
    run_ids = [plan.run_id for plan in plans]

    assert (len(set(run_ids)), all('_ab12-' in run_id for run_id in run_ids)) == (12, True)


def test_an_unknown_scenario_in_the_matrix_is_reported_with_its_run():
    arguments = _arguments('--scenarios', 'moon', '--methods', 'cine', '--repeats', '1')

    _, problems = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')

    assert problems == [
        "moon/cine/repeat 0: scenario 'moon' is not in sim_scenarios.json "
        '(cine_field_mission, open_field, windy)',
    ]


def test_the_batch_cost_adds_up_every_run():
    arguments = _arguments('--scenarios', 'windy', '--repeats', '2')
    plans, _ = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')
    single, _ = plan_batch(
        _arguments('--scenarios', 'windy', '--methods', 'cine', '--repeats', '1'),
        WIND_NAMES,
        SCENARIOS,
        NOW,
        'ab12',
    )

    total = batch_cost(plans)
    one = batch_cost(single)

    assert (total.typical_usd, total.ceiling_usd) == pytest.approx(
        (4 * one.typical_usd, 4 * one.ceiling_usd),
    )


def test_a_batch_whose_ceiling_exceeds_the_cap_is_refused_even_when_its_typical_cost_fits():
    cost = BatchCost(run_count=6, typical_usd=1.2, ceiling_usd=5.4, longest_typical_seconds=1380)

    assert spend_problems(cost, max_spend_usd=2.0) == [
        'the batch ceiling $5.40 exceeds --max-spend-usd $2.00; '
        'lower --repeats or the matrix, or raise the cap',
    ]


def test_a_batch_whose_ceiling_fits_the_cap_is_allowed():
    arguments = parse_batch_arguments(['--max-spend-usd', '1000', '--repeats', '1'])
    plans, _ = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')

    assert spend_problems(batch_cost(plans), max_spend_usd=1000) == []


def test_the_dry_run_text_says_nothing_was_launched_and_names_the_spend_flag():
    arguments = _arguments('--repeats', '1')
    plans, _ = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')

    text = format_batch(plans, batch_cost(plans), max_spend_usd=20.0, launching=False)

    assert ('Nothing was launched' in text, '--confirm-spend' in text) == (True, True)


def test_the_dry_run_text_lists_each_run_id():
    arguments = _arguments('--scenarios', 'windy', 'open_field', '--repeats', '1')
    plans, _ = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')

    text = format_batch(plans, batch_cost(plans), max_spend_usd=20.0, launching=False)

    assert all(plan.run_id in text for plan in plans)


def test_cruise_speed_is_a_matrix_factor_crossed_with_every_scenario_method_and_seed():
    entries = expand_matrix(
        ['open_field', 'windy'],
        ['cine', 'baseline'],
        repeats=3,
        first_seed=0,
        cruise_speeds=[0.83, 1.5],
    )

    assert len(set(entries)) == 24


def test_a_batch_without_cruise_speeds_overrides_no_run_and_keeps_its_run_ids():
    arguments = _arguments('--scenarios', 'windy', '--methods', 'cine', '--repeats', '1')

    plans, _ = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')

    assert [(plan.cruise_speed_mps, plan.run_id) for plan in plans] == [
        (None, '2026-11-20_12-00-00_mission_sim_gusty_windy_cine_ab12-00'),
    ]


def test_each_run_at_a_cruise_speed_carries_that_speed():
    arguments = _arguments(
        '--scenarios',
        'windy',
        '--repeats',
        '1',
        '--cruise-speeds',
        '0.83',
        '1.5',
    )

    plans, problems = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')

    assert [(plan.method, plan.cruise_speed_mps) for plan in plans] == [
        ('cine', 0.83),
        ('baseline', 0.83),
        ('cine', 1.5),
        ('baseline', 1.5),
    ]
    assert problems == []


def test_each_cruise_speed_gets_its_own_batch_label_so_runs_pair_only_at_one_speed():
    arguments = _arguments(
        '--scenarios',
        'windy',
        '--repeats',
        '1',
        '--cruise-speeds',
        '0.83',
        '1.5',
    )

    plans, _ = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')

    assert [plan.run_id for plan in plans] == [
        '2026-11-20_12-00-00_mission_sim_gusty_windy_cine_cruise0p83_ab12-00',
        '2026-11-20_12-00-00_mission_sim_gusty_windy_baseline_cruise0p83_ab12-01',
        '2026-11-20_12-00-00_mission_sim_gusty_windy_cine_cruise1p5_ab13-02',
        '2026-11-20_12-00-00_mission_sim_gusty_windy_baseline_cruise1p5_ab13-03',
    ]


def test_the_batch_cost_counts_every_run_at_every_cruise_speed():
    arguments = _arguments(
        '--scenarios',
        'cine_field_mission',
        'windy',
        'open_field',
        '--repeats',
        '3',
        '--cruise-speeds',
        '0.83',
        '1.5',
    )
    plans, _ = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')
    single, _ = plan_batch(
        _arguments('--scenarios', 'windy', '--methods', 'cine', '--repeats', '1'),
        WIND_NAMES,
        SCENARIOS,
        NOW,
        'ab12',
    )

    total = batch_cost(plans)
    one = batch_cost(single)

    assert total.run_count == 36
    assert (total.typical_usd, total.ceiling_usd) == pytest.approx(
        (36 * one.typical_usd, 36 * one.ceiling_usd),
    )


def test_the_dry_run_text_names_each_runs_cruise_speed():
    arguments = _arguments(
        '--scenarios',
        'windy',
        '--methods',
        'cine',
        '--repeats',
        '1',
        '--cruise-speeds',
        '1.5',
    )
    plans, _ = plan_batch(arguments, WIND_NAMES, SCENARIOS, NOW, 'ab12')

    text = format_batch(plans, batch_cost(plans), max_spend_usd=20.0, launching=False)

    assert 'windy / cine / seed 0 / cruise 1.5 m/s' in text


def test_a_cruise_speed_that_is_not_positive_is_refused():
    with pytest.raises(SystemExit):
        _arguments('--cruise-speeds', '0')
