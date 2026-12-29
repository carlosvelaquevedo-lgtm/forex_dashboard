"""Trade simulation. resolve() is also used to score live signals."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import PAIRS, Strategy
from strategy.signals import evaluate, levels

COLUMNS = ["pair", "direction", "signal_close", "entry_time", "exit_time", "entry", "stop", "target",
           "exit", "outcome", "bars", "r", "r_opposite", "swap_r"]


@dataclass
class Exit:
    outcome: str  # win, loss, timeout
    price: float
    bar: int  # position in the candles passed in


def resolve(c: pd.DataFrame, direction: int, stop: float, target: float, s: Strategy, pip: float) -> Exit | None:
    """Walk finished candles, starting with the entry candle. None while the trade is still open.

    Buys close at the bid, sells at the ask. A gap past the stop fills at the open. If one candle
    holds both stop and target, the stop is assumed to come first. A gap past the target still
    pays only the target.
    """
    c = c.iloc[: s.max_hold_bars]
    side = "b" if direction > 0 else "a"
    slip = direction * s.slippage_pips * pip
    o, h, l, cl = (c[side + f].to_numpy() for f in "ohlc")
    worst, best = (l, h) if direction > 0 else (h, l)
    hit_stop = direction * (worst - stop) <= 0
    hit_target = direction * (best - target) >= 0
    hits = np.flatnonzero(hit_stop | hit_target)
    if len(hits):
        i = int(hits[0])
        if hit_stop[i]:
            fill = o[i] if direction * (o[i] - stop) < 0 else stop
            return Exit("loss", float(fill - slip), i)
        return Exit("win", float(target), i)
    if len(c) == s.max_hold_bars:
        return Exit("timeout", float(cl[-1] - slip), len(c) - 1)
    return None


def _trade(h, i, direction, atr_value, s, pip):
    """Enter at the open of candle i, buying at the ask or selling at the bid."""
    raw = h["ao" if direction > 0 else "bo"].iat[i]
    entry = raw + direction * s.slippage_pips * pip
    stop, target = levels(direction, entry, atr_value, s)
    x = resolve(h.iloc[i : i + s.max_hold_bars], direction, stop, target, s, pip)
    if x is None:
        return None
    return entry, stop, target, x, direction * (x.price - entry) / (s.atr_stop * atr_value)


def run_pair(pair: str, h4: pd.DataFrame, d1: pd.DataFrame, s: Strategy, start=None, end=None,
             financing: tuple | None = None) -> pd.DataFrame:
    """One trade at a time. Only trades that enter in [start, end) and finish inside the data count."""
    e = evaluate(h4, d1, s)
    pip, rows, free_from = PAIRS[pair].pip, [], 0
    for k in np.flatnonzero(e["signal"].to_numpy()):
        i = k + 1  # next candle's open
        if i >= len(e) or i < free_from:
            continue
        t = e.index[i]
        if (start is not None and t < start) or (end is not None and t >= end):
            continue
        d, a = int(e["signal"].iat[k]), e["atr"].iat[k]
        done = _trade(e, i, d, a, s, pip)
        if done is None:
            free_from = len(e)
            continue
        entry, stop, target, x, r = done
        free_from = i + x.bar + 1
        other = _trade(e, i, -d, a, s, pip)
        closed_at = e["close_time"].iat[i + x.bar]
        swap = np.nan
        if financing:
            years = (closed_at - t).total_seconds() / 86400 / 365
            swap = financing[0 if d > 0 else 1] * years * entry / (s.atr_stop * a)
        rows.append(dict(pair=pair, direction="BUY" if d > 0 else "SELL", signal_close=e["close_time"].iat[k],
                         entry_time=t, exit_time=closed_at, entry=entry, stop=stop, target=target,
                         exit=x.price, outcome=x.outcome, bars=x.bar + 1, r=r,
                         r_opposite=other[4] if other else np.nan, swap_r=swap))
    return pd.DataFrame(rows, columns=COLUMNS)
