import numpy as np
import pandas as pd
import pytest

from backtest.engine import resolve, run_pair
from backtest.metrics import summary, verdict
from config import Strategy
from tests.helpers import frame, walk

S = Strategy(slippage_pips=0.5, max_hold_bars=3)
PIP = 0.0001


def go(rows, direction=1, stop=1.09, target=1.12, spread=0.0, s=S):
    return resolve(frame(rows, spread=spread), direction, stop, target, s, PIP)


def test_gap_past_stop_fills_at_open():
    x = go([(1.1, 1.105, 1.095, 1.1), (1.08, 1.085, 1.07, 1.08)])
    assert x.outcome == "loss" and x.bar == 1 and x.price == pytest.approx(1.08 - 0.00005)


def test_gap_past_stop_for_a_sell():
    x = go([(1.13, 1.14, 1.125, 1.13)], -1, stop=1.12, target=1.06)
    assert x.outcome == "loss" and x.price == pytest.approx(1.13 + 0.00005)


def test_stop_first_when_both_hit():
    assert go([(1.1, 1.13, 1.08, 1.1)]).outcome == "loss"


def test_exact_stop_counts_and_near_target_does_not():
    assert go([(1.1, 1.1, 1.09, 1.1)]).outcome == "loss"
    assert go([(1.1, 1.1199, 1.095, 1.1)]) is None


def test_spread_must_be_crossed_to_exit():
    # Mid touches 1.1200 but the bid only reaches 1.1199.
    assert go([(1.1, 1.12, 1.095, 1.1)], spread=0.0002) is None
    # Mid stays above the stop but the bid touches it.
    assert go([(1.1, 1.11, 1.0901, 1.1)], spread=0.0002).outcome == "loss"


def test_timeout():
    x = go([(1.1, 1.105, 1.095, 1.1)] * 4)
    assert x.outcome == "timeout" and x.bar == 2


def test_flat_round_trip_costs_spread_and_slippage(monkeypatch):
    h4 = frame([(1.1, 1.1001, 1.0999, 1.1)] * 10, spread=0.0002)
    e = h4.assign(signal=[1] + [0] * 9, atr=0.01)
    monkeypatch.setattr("backtest.engine.evaluate", lambda *a: e)
    t = run_pair("EUR_USD", h4, h4, S)
    # 2 pips of spread + 0.5 slippage each way, on a 150 pip risk
    assert t["r"].iloc[0] == pytest.approx(-3 / 150)
    assert t["entry_time"].iloc[0] == h4.index[1]


def test_one_trade_at_a_time_per_pair():
    s = Strategy(warmup_daily=20, warmup_h4=30, trend_fast=5, trend_slow=10, min_adx=5)
    t = run_pair("EUR_USD", walk(3000, "H4", 3), walk(600, "D", 9, start="2023-12-01 22:00"), s)
    assert len(t) > 5
    assert (t["entry_time"].iloc[1:].array >= t["exit_time"].iloc[:-1].array).all()


def test_summary_and_verdict():
    t = pd.DataFrame({"r": [2, -1, -1, 2.0], "exit_time": pd.date_range("2026", periods=4, tz="UTC"),
                      "outcome": ["win", "loss", "loss", "win"]})
    m = summary(t)
    assert (m["win_rate"], m["avg_r"], m["profit_factor"], m["max_drawdown_r"]) == (50, 0.5, 2, 2)
    assert verdict(m) == (False, "Too few trades to judge")
    assert not verdict(dict(trades=500, avg_r=0.05, margin=0.1, coin_beats_strategy_pct=20))[0]
    assert verdict(dict(trades=500, avg_r=0.2, margin=0.1, coin_beats_strategy_pct=1))[0]
    assert summary(t.iloc[:0]) == {"trades": 0}


def test_drawdown_counts_losses_from_the_start():
    t = pd.DataFrame({"r": [-1.0, -1, 2], "exit_time": pd.date_range("2026", periods=3, tz="UTC"), "outcome": "x"})
    assert summary(t)["max_drawdown_r"] == 2 and np.isclose(summary(t)["total_r"], 0)
