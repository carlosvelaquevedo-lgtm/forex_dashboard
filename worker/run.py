"""Runs a few minutes after each 4h candle closes.

    python -m worker.run          # once, for cron
    python -m worker.run --loop   # stays on and wakes itself up
"""
import argparse
import json
import logging
import time

import pandas as pd

import settings
from backtest.engine import resolve
from config import DISPLAY_TZ, MAX_SIGNAL_DELAY_MIN, PAIRS, STRATEGY, Strategy
from data.candles import closed, last_expected_close
from data.feed import load
from data.oanda import DataError, Oanda
from storage.db import Store
from strategy.signals import evaluate, levels, position_units
from worker import alerts

log = logging.getLogger("worker")
DELAY = pd.Timedelta(minutes=3)


def score_open(store: Store, markets: dict) -> int:
    """Close logged signals whose stop, target or time limit was reached. Uses the settings they were made with."""
    done = 0
    for sig in store.open_signals():
        m = markets.get(sig["pair"])
        if m is None:
            continue
        start = pd.Timestamp(sig["candle_close"])
        candles = closed(m.h4)
        if candles.index[0] > start:
            log.warning("%s: history no longer reaches signal %s", sig["pair"], sig["id"])
            continue
        after, s = candles[candles.index >= start], Strategy(**json.loads(sig["settings"]))
        x = resolve(after, sig["direction"], sig["stop"], sig["target"], s, PAIRS[sig["pair"]].pip)
        if x:
            r = sig["direction"] * (x.price - sig["entry"]) / abs(sig["entry"] - sig["stop"])
            store.close(sig["id"], x.outcome, x.price, after["close_time"].iloc[x.bar], r)
            done += 1
    return done


def make_signal(m, row, s: Strategy, now, mids) -> dict:
    """Enter at the next candle's open, as in the backtest. Falls back to the signal candle's close."""
    d, pip = int(row["signal"]), PAIRS[m.pair].pip
    nxt = m.h4[m.h4.index >= row["close_time"]]
    bid, ask = (nxt["bo"].iloc[0], nxt["ao"].iloc[0]) if len(nxt) else (row["bc"], row["ac"])
    entry = (ask if d > 0 else bid) + d * s.slippage_pips * pip
    stop, target = levels(d, entry, row["atr"], s)
    return dict(strategy_version=s.strategy_version, pair=m.pair, timeframe="H4", direction=d,
                candle_time=row.name.isoformat(), candle_close=row["close_time"].isoformat(), source=m.source,
                bid=float(bid), ask=float(ask), spread=float(ask - bid), entry=float(entry), stop=float(stop),
                target=float(target), atr=float(row["atr"]),
                units=position_units(m.pair, abs(entry - stop), settings.account_size(), s.risk_pct, mids),
                settings=json.dumps(s.to_dict()), created_at=now.isoformat())


def alert_text(sig: dict) -> str:
    when = pd.Timestamp(sig["candle_close"]).tz_convert(DISPLAY_TZ).strftime("%b %-d, %-I:%M %p")
    units = f"\nSize for {STRATEGY.risk_pct:g}% risk: {sig['units']:,} units" if sig["units"] else ""
    return (f"{'BUY' if sig['direction'] > 0 else 'SELL'} {PAIRS[sig['pair']].label} (demo signal)\n"
            f"Entry {sig['entry']:.5f}\nStop {sig['stop']:.5f}\nTarget {sig['target']:.5f}{units}\n"
            f"4h candle closed {when} Chicago time")


def send_alerts(store: Store, now, send) -> None:
    fresh = now - pd.Timedelta(minutes=MAX_SIGNAL_DELAY_MIN)
    for sig in store.signals("alert = 'pending'"):
        if pd.Timestamp(sig["candle_close"]) < fresh:
            store.set_alert(sig["id"], "expired")
        elif store.claim_alert(sig["id"]):
            keep = {k: sig[k] for k in ("id", "pair", "direction", "entry", "stop", "target", "units", "candle_close")}
            state = send(alert_text(sig), keep)
            store.set_alert(sig["id"], "pending" if state == "failed" else state)


def run_once(store: Store, now=None, load_market=None, send=alerts.send, s: Strategy = STRATEGY) -> dict:
    """Fetch, score open signals, look for new ones, save, alert. Safe to run twice."""
    now = now or pd.Timestamp.now("UTC")
    if load_market is None:
        try:
            oanda, setup_error = Oanda.from_settings(), None
        except DataError as e:
            oanda, setup_error = None, str(e)

        def load_market(pair):
            m = load(pair, now, oanda)
            if setup_error:
                m.notes.insert(0, setup_error)
            return m

    markets, problems = {}, []
    for pair in PAIRS:
        try:
            markets[pair] = load_market(pair)
        except Exception as e:
            why = str(e) if isinstance(e, DataError) else f"Unexpected {type(e).__name__}"
            log.warning("%s: %s", pair, why)
            problems.append(f"{PAIRS[pair].label}: {why}")
            store.set_status(pair, now, {"error": why})
    scored = score_open(store, markets)
    mids = {p: float(m.h4["c"].iloc[-1]) for p, m in markets.items()}
    busy, new = {x["pair"] for x in store.open_signals()}, 0
    for pair, m in markets.items():
        row = evaluate(m.h4, m.d1, s).iloc[-1]
        reason, late = row["reason"], now - row["close_time"] > pd.Timedelta(minutes=MAX_SIGNAL_DELAY_MIN)
        if m.stale:
            problems.append(f"{PAIRS[pair].label}: {m.notes[-1]}")
        if row["signal"]:
            if pair in busy:
                reason = "New signal skipped, a trade is already open"
            elif late or m.stale:
                reason = "Signal found too late to enter"
            else:
                new += store.add(make_signal(m, row, s, now, mids))
        daily = closed(m.d1)["c"].tail(2600)
        store.set_status(pair, now, dict(
            source=m.source, notes=m.notes, stale=bool(m.stale), reason=reason, price=mids[pair],
            candle_close=row["close_time"].isoformat(), adx=float(row["adx"]), rsi=float(row["rsi"]),
            atr=float(row["atr"]), trend=None if pd.isna(row["trend"]) else int(row["trend"]),
            daily=[round(float(v), 6) for v in daily]))
    send_alerts(store, now, send)
    # One health alert per distinct set of failing pairs, and again only after it changes.
    if store.first_time("health", ",".join(sorted(p.split(":")[0] for p in problems))) and problems:
        send("Forex worker problem\n" + "\n".join(problems), {"problem": True})
    return {"new": new, "scored": scored, "problems": problems}


def next_run(now: pd.Timestamp) -> pd.Timestamp:
    """A few minutes after the next 4h close, skipping the weekend."""
    t = now.floor("h")
    while last_expected_close(t) <= last_expected_close(now - DELAY):
        t += pd.Timedelta(hours=1)
    return t + DELAY


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--loop", action="store_true")
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = Store()
    if not args.loop:
        result = run_once(store)
        log.info("%s", result)
        raise SystemExit(1 if len(result["problems"]) == len(PAIRS) else 0)
    while True:
        wait = None
        try:
            result = run_once(store)
            log.info("%s", result)
            retry = bool(result["problems"]) or bool(store.signals("alert = 'pending'"))
        except Exception:
            log.exception("run failed")
            retry = True
        now = pd.Timestamp.now("UTC")
        wait = (next_run(now) - now).total_seconds()
        # Try again while a signal could still be entered; otherwise wait for the next candle.
        if retry and now - last_expected_close(now) < pd.Timedelta(minutes=MAX_SIGNAL_DELAY_MIN):
            wait = min(wait, 600)
        time.sleep(max(wait, 1))


if __name__ == "__main__":
    main()
