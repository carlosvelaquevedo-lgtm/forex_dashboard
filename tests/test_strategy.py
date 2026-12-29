from dataclasses import replace

import pandas as pd
import pytest

from config import Strategy
from strategy.indicators import rsi
from strategy.signals import evaluate, position_units
from tests.helpers import walk

S = Strategy(warmup_daily=20, warmup_h4=30, trend_fast=5, trend_slow=10, min_adx=5)


def data(seed=1):
    return walk(1500, "H4", seed), walk(300, "D", seed + 50, start="2023-12-01 22:00")


def test_4h_candle_sees_only_daily_candles_already_closed():
    h4, d1 = data()
    base = evaluate(h4, d1, S)
    k = 900
    now = base["close_time"].iloc[k]
    changed = d1.copy()
    later = changed["close_time"] > now  # includes the day still in progress
    changed.loc[later, list("ohlc")] *= 1.5
    again = evaluate(h4, changed, S)
    assert base["trend"].iloc[: k + 1].equals(again["trend"].iloc[: k + 1])
    assert not base["trend"].equals(again["trend"])


@pytest.mark.parametrize("mode", ["cross", "pullback"])
def test_signals_never_change_when_later_candles_arrive(mode):
    h4, d1 = data(3)
    s = replace(S, entry_mode=mode)
    full = evaluate(h4, d1, s)
    assert (full["signal"] != 0).sum() > 3
    for k in (700, 1000, 1300):
        cut = h4["close_time"].iloc[k]
        part = evaluate(h4.iloc[: k + 1], d1[d1["close_time"] <= cut], s)
        assert part["signal"].equals(full["signal"].iloc[: k + 1])


def test_unfinished_candle_is_ignored():
    h4, d1 = data()
    h4.iloc[-1, h4.columns.get_loc("complete")] = False
    e = evaluate(h4, d1, S)
    assert e.index[-1] == h4.index[-2] and len(e) == len(h4) - 1


def test_one_signal_per_cross():
    h4, d1 = data(3)
    sig = evaluate(h4, d1, S)["signal"]
    assert not ((sig != 0) & (sig.shift() == sig)).any()


def test_no_signal_before_warmup():
    h4, d1 = data()
    e = evaluate(h4, d1, replace(S, warmup_h4=1400))
    assert (e["signal"].iloc[:1399] == 0).all()


def test_rsi_without_losses_is_100_not_missing():
    assert rsi(pd.Series([1.0, 2, 3, 4])).iloc[-1] == 100
    assert rsi(pd.Series([1.0, 1, 1])).iloc[-1] == 50


def test_position_size_converts_quote_currency():
    mids = {"USD_CAD": 1.4, "CAD_CHF": 0.6}
    assert position_units("EUR_USD", 0.01, 10000, 1, {}) == 10000
    assert position_units("AUD_CAD", 0.01, 10000, 1, mids) == pytest.approx(14000, abs=1)
    assert position_units("CAD_CHF", 0.01, 10000, 1, mids) == pytest.approx(8400, abs=1)
    assert position_units("AUD_CAD", 0.01, 10000, 1, {}) is None
