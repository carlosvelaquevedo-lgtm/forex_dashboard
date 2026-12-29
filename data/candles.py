"""One candle format for every source.

Index: candle START, UTC. Columns: o h l c (mid), bo bh bl bc (bid), ao ah al ac (ask),
close_time (UTC) and complete.
"""
import pandas as pd

from config import MARKET_TZ

PRICES = [side + f for side in ("", "b", "a") for f in "ohlc"]
AGG = {c: {"o": "first", "h": "max", "l": "min", "c": "last"}[c[-1]] for c in PRICES}


def close_times(start: pd.DatetimeIndex, frame: str) -> pd.DatetimeIndex:
    """Close of each candle. Sources stamp candles at their start."""
    if frame == "H4":
        return start + pd.Timedelta(hours=4)
    if frame == "D":  # 5 PM to 5 PM New York, so 23 or 25 hours when clocks change
        return (start.tz_convert(MARKET_TZ) + pd.DateOffset(days=1)).tz_convert("UTC")
    raise ValueError(f"unsupported frame {frame}")


def add_spread(df: pd.DataFrame, spread: float) -> pd.DataFrame:
    """Give mid-only data a fixed bid/ask spread (price units)."""
    df = df.copy()
    for f in "ohlc":
        df["b" + f] = df[f] - spread / 2
        df["a" + f] = df[f] + spread / 2
    return df


def resample(df: pd.DataFrame, frame: str, data_until: pd.Timestamp) -> pd.DataFrame:
    """Build H4 or daily candles, aligned to 5 PM New York, from smaller candles.

    data_until is the moment the small candles reach; later-closing candles are incomplete.
    """
    # Shift New York 5 PM to midnight, group on wall-clock time, then shift back.
    wall = (df.index.tz_convert(MARKET_TZ).tz_localize(None)) + pd.Timedelta(hours=7)
    key = wall.floor("4h" if frame == "H4" else "D")
    out = df.groupby(key)[PRICES].agg(AGG)
    start = (out.index - pd.Timedelta(hours=7)).tz_localize(
        MARKET_TZ, ambiguous=True, nonexistent="shift_forward"
    )
    out.index = start.tz_convert("UTC").rename("time")
    out["close_time"] = close_times(out.index, frame)
    out["complete"] = out["close_time"] <= data_until
    return out


def closed(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["complete"].astype(bool)]


def market_open(t: pd.Timestamp) -> bool:
    """Sunday 5 PM to Friday 5 PM New York. Holidays are not known here."""
    ny = t.tz_convert(MARKET_TZ)
    d, h = ny.weekday(), ny.hour
    return not (d == 5 or (d == 4 and h >= 17) or (d == 6 and h < 17))


def last_expected_close(now: pd.Timestamp) -> pd.Timestamp:
    """Close time of the newest 4h candle that should be finished at `now`."""
    wall = now.tz_convert(MARKET_TZ).tz_localize(None) + pd.Timedelta(hours=7)
    slot = wall.floor("4h")
    while True:
        close = (slot - pd.Timedelta(hours=7)).tz_localize(
            MARKET_TZ, ambiguous=True, nonexistent="shift_forward"
        ).tz_convert("UTC")
        if market_open(close - pd.Timedelta(hours=4)):
            return close
        slot -= pd.Timedelta(hours=4)
