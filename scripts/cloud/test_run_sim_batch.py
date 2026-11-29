"""Tests for the Modal half of the batch launcher; skipped where Modal is not installed."""

import pytest

modal = pytest.importorskip('modal')
run_sim_batch = pytest.importorskip('run_sim_batch')


class _RefusesToSpend:
    def __getattr__(self, name):
        raise AssertionError(f'{name} was reached without --confirm-spend')


def test_a_batch_without_the_spend_flag_launches_nothing(monkeypatch, capsys):
    monkeypatch.setattr(run_sim_batch, 'app', _RefusesToSpend())
    monkeypatch.setattr(run_sim_batch, 'fly_simulator', _RefusesToSpend())

    exit_code = run_sim_batch.main(['--max-spend-usd', '100', '--repeats', '1'])

    assert (exit_code, 'Nothing was launched' in capsys.readouterr().out) == (0, True)
