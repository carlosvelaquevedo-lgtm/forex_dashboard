import numpy as np
import pandas as pd

from data.candles import add_spread, close_times


def frame(rows, start="2026-01-05 22:00", freq="4h", kind="H4", spread=0.0):
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC", name="time")
    df = add_spread(pd.DataFrame(rows, columns=list("ohlc"), index=idx, dtype=float), spread)
    df["close_time"] = close_times(idx, kind)
    df["complete"] = True
    return df


def walk(n, kind, seed=1, start="2024-01-01 22:00", vol=0.002, drift=0.0):
    rng = np.random.default_rng(seed)
    c = 1.1 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    o = np.concatenate([[1.1], c[:-1]])
    w = np.abs(rng.normal(0, vol, n))
    return frame(np.c_[o, np.maximum(o, c) * (1 + w), np.minimum(o, c) * (1 - w), c], start,
                 "4h" if kind == "H4" else "24h", kind, 0.0002)
