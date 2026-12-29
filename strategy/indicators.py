import numpy as np
import pandas as pd


def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def wilder(s: pd.Series, n: int = 14) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False).mean()


def atr(df: pd.DataFrame) -> pd.Series:
    prev = df["c"].shift()
    tr = pd.concat([df["h"] - df["l"], (df["h"] - prev).abs(), (df["l"] - prev).abs()], axis=1).max(axis=1)
    return wilder(tr)


def rsi(c: pd.Series) -> pd.Series:
    d = c.diff().fillna(0)
    gain, loss = wilder(d.clip(lower=0)), wilder(-d.clip(upper=0))
    total = gain + loss
    return (100 * gain / total.where(total > 0)).fillna(50)  # no losses gives 100, no movement gives 50


def adx(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """ADX, +DI, -DI."""
    up, down = df["h"].diff(), -df["l"].diff()
    plus = wilder(pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index))
    minus = wilder(pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index))
    a = atr(df)
    total = plus + minus
    dx = (100 * (plus - minus).abs() / total.where(total > 0)).fillna(0)
    safe = a.where(a > 0)
    return wilder(dx), (100 * plus / safe).fillna(0), (100 * minus / safe).fillna(0)
