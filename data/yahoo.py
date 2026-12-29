"""Yahoo fallback. It has no bid/ask, so a fixed spread is added, and 4h and daily
candles are built from hourly ones to line up with OANDA's."""
import pandas as pd

from config import PAIRS
from data.candles import add_spread, resample
from data.oanda import DataError


def hourly(pair: str) -> pd.DataFrame:
    import yfinance as yf

    try:
        df = yf.download(PAIRS[pair].yahoo, period="730d", interval="1h", progress=False, auto_adjust=False)
    except Exception as e:
        raise DataError(f"Yahoo failed ({type(e).__name__})") from e
    if df is None or df.empty:
        raise DataError("Yahoo sent no data")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].set_axis(list("ohlc"), axis=1).dropna()
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return add_spread(df.sort_index(), PAIRS[pair].spread_pips * PAIRS[pair].pip)


def candles(pair: str, now: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    h1 = hourly(pair)
    until = min(now, h1.index[-1] + pd.Timedelta(hours=1))
    return resample(h1, "H4", until), resample(h1, "D", until)
