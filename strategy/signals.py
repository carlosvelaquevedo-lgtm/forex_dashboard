"""The strategy. The worker and the backtest both call evaluate(), so they cannot drift apart."""
import numpy as np
import pandas as pd

from config import Strategy
from data.candles import closed
from strategy.indicators import adx, atr, ema, rsi


def evaluate(h4: pd.DataFrame, d1: pd.DataFrame, s: Strategy) -> pd.DataFrame:
    """One row per finished 4h candle. `signal` is 1 (buy), -1 (sell) or 0, with a plain `reason`."""
    h, d = closed(h4).copy(), closed(d1)
    dc = d["c"]
    trend = np.sign(ema(dc, s.trend_fast) - ema(dc, s.trend_slow))
    trend[np.arange(len(d)) < s.warmup_daily - 1] = np.nan
    daily = pd.DataFrame({"close_time": d["close_time"].array, "trend": trend.values})
    # A 4h candle may only see daily candles that had CLOSED by its own close.
    left = pd.DataFrame({"close_time": h["close_time"].array})
    h["trend"] = pd.merge_asof(left, daily, on="close_time")["trend"].values

    fast, slow = ema(h["c"], s.entry_fast), ema(h["c"], s.entry_slow)
    h["atr"], h["rsi"] = atr(h), rsi(h["c"])
    h["adx"], h["plus_di"], h["minus_di"] = adx(h)

    side = h["trend"].fillna(0)
    if s.entry_mode == "cross":
        above = np.sign(fast - slow)
        event = (above == side) & (above.shift() != side)
    elif s.entry_mode == "pullback":
        touched = ((side > 0) & (h["l"] <= slow)) | ((side < 0) & (h["h"] >= slow))
        back = side * (h["c"] - slow) > 0
        clear_before = side * (h["c"].shift() - slow.shift()) > 0
        event = touched & back & clear_before & ~touched.shift(fill_value=False)
    else:
        raise ValueError(f"unknown entry_mode {s.entry_mode}")

    warm = np.arange(len(h)) >= s.warmup_h4 - 1
    checks = [
        (~warm | h["trend"].isna(), "Not enough history yet"),
        (side == 0, "No daily trend"),
        (~event, "Waiting for a 4h entry"),
        (h["adx"] < s.min_adx, "4h trend too weak (ADX)"),
        (side * (h["plus_di"] - h["minus_di"]) <= 0, "4h direction disagrees (DI)"),
        ((side > 0) & (h["rsi"] > s.rsi_high), "Overbought (RSI)"),
        ((side < 0) & (h["rsi"] < s.rsi_low), "Oversold (RSI)"),
    ]
    h["reason"] = np.select([c for c, _ in checks], [r for _, r in checks], default="Signal")
    h["signal"] = np.where(h["reason"] == "Signal", side, 0).astype(int)
    return h


def levels(direction: int, entry: float, atr_value: float, s: Strategy) -> tuple[float, float]:
    """Stop and target around the real entry price."""
    risk = s.atr_stop * atr_value
    return entry - direction * risk, entry + direction * risk * s.target_r


def position_units(pair: str, stop_distance: float, account_usd: float, risk_pct: float, mids: dict) -> int | None:
    """Units that lose risk_pct of the account at the stop. None if a needed rate is missing."""
    quote = pair.split("_")[1]
    try:
        to_usd = {"USD": lambda: 1.0, "CAD": lambda: 1 / mids["USD_CAD"],
                  "CHF": lambda: 1 / (mids["CAD_CHF"] * mids["USD_CAD"])}[quote]()
    except KeyError:
        return None
    return int(account_usd * risk_pct / 100 / (stop_distance * to_usd))
