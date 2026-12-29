import json

import pandas as pd
import pytest

from config import PAIRS, Strategy
from data.feed import Market
from data.oanda import DataError
from storage.db import Store
from strategy.signals import evaluate
from tests.helpers import walk
from worker import run as w

S = Strategy(warmup_daily=20, warmup_h4=30, trend_fast=5, trend_slow=10, min_adx=5)
H4, D1 = walk(1500, "H4", 3), walk(300, "D", 53, start="2023-12-01 22:00")
SIG = evaluate(H4, D1, S)
K = [int(i) for i in (SIG["signal"] != 0).to_numpy().nonzero()[0] if i > 500][0]


def market_at(k, stale=False):
    """What the source shows just after candle k closed: k finished, k+1 forming."""
    h = H4.iloc[: k + 2].copy()
    h.iloc[-1, h.columns.get_loc("complete")] = False
    return lambda pair: Market(pair, h, D1[D1["close_time"] <= h["close_time"].iloc[-2]], "test", ["old"], stale)


def only_eur(load):
    def f(pair):
        if pair != "EUR_USD":
            raise DataError("off")
        return load(pair)
    return f


@pytest.fixture
def store(tmp_path):
    return Store(str(tmp_path / "s.db"))


def outbox(result="sent"):
    sent = []

    def send(text, payload):
        sent.append(text)
        return result
    return sent, send


def go(store, k=K, send=None, late_min=3, stale=False):
    now = SIG["close_time"].iloc[k] + pd.Timedelta(minutes=late_min)
    return w.run_once(store, now, only_eur(market_at(k, stale)), send or outbox()[1], S)


def test_running_twice_logs_and_alerts_once(store):
    sent, send = outbox()
    assert go(store, send=send)["new"] == 1
    assert go(store, send=send, late_min=8)["new"] == 0
    assert len(store.signals()) == 1
    assert sum("demo signal" in t for t in sent) == 1
    assert sum("problem" in t for t in sent) == 1  # health alert once too


def test_live_entry_matches_backtest_entry(store):
    go(store)
    sig, d = store.signals()[0], int(SIG["signal"].iloc[K])
    raw = H4["ao" if d > 0 else "bo"].iloc[K + 1]
    assert sig["entry"] == pytest.approx(raw + d * S.slippage_pips * 0.0001)
    assert abs(sig["target"] - sig["entry"]) == pytest.approx(2 * abs(sig["entry"] - sig["stop"]))


def test_late_or_stale_signal_is_not_logged(store):
    assert go(store, late_min=90)["new"] == 0
    assert go(store, stale=True)["new"] == 0


def test_failed_alert_is_retried_and_unknown_is_not(store):
    go(store, send=outbox("failed")[1])
    assert store.signals()[0]["alert"] == "pending"
    go(store, send=outbox("unknown")[1], late_min=9)
    assert store.signals()[0]["alert"] == "unknown"
    sent, send = outbox()
    go(store, send=send, late_min=20)
    assert not any("demo signal" in t for t in sent)


def test_result_is_scored_with_real_exit_time_and_levels_stay(store):
    go(store)
    before = store.signals()[0]
    assert go(store, k=K + 200)["scored"] == 1
    after = store.signals()[-1]
    assert after["outcome"] in ("win", "loss", "timeout") and after["exit_time"] in {t.isoformat() for t in H4["close_time"]}
    same = [k for k in before if k not in ("outcome", "exit_price", "exit_time", "r", "alert")]
    assert all(before[k] == after[k] for k in same)


def test_one_open_trade_per_pair(store):
    go(store)
    row = dict(store.signals()[0], candle_time="later")
    assert store.add(row) is False


def test_all_sources_down_is_reported(store):
    def down(pair):
        raise DataError("no data")
    sent, send = outbox()
    out = w.run_once(store, pd.Timestamp("2026-01-07 14:03", tz="UTC"), down, send, S)
    assert len(out["problems"]) == len(PAIRS) and len(sent) == 1
    assert store.statuses()["EUR_USD"]["error"] == "no data"


@pytest.mark.parametrize("now,then", [("2026-01-07 14:04", "2026-01-07 18:03"), ("2026-01-07 14:01", "2026-01-07 14:03"),
                                      ("2026-01-09 22:10", "2026-01-12 02:03")])
def test_next_run(now, then):
    assert w.next_run(pd.Timestamp(now, tz="UTC")) == pd.Timestamp(then, tz="UTC")


def test_settings_are_saved_with_the_signal(store):
    go(store)
    assert Strategy(**json.loads(store.signals()[0]["settings"])) == S
