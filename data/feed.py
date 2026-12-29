"""Get candles for a pair and say honestly where they came from."""
from dataclasses import dataclass, field

import pandas as pd

from data import yahoo
from data.candles import closed, last_expected_close
from data.oanda import DataError, Oanda

STALE_AFTER = pd.Timedelta(hours=4)  # one missed candle


@dataclass
class Market:
    pair: str
    h4: pd.DataFrame
    d1: pd.DataFrame
    source: str
    notes: list[str] = field(default_factory=list)
    stale: bool = False


def load(pair: str, now: pd.Timestamp, oanda: Oanda | None) -> Market:
    """OANDA first, Yahoo second. Raises DataError only when both fail."""
    notes = []
    try:
        if oanda is None:
            raise DataError("No OANDA token set")
        h4, d1, source = oanda.candles(pair, "H4"), oanda.candles(pair, "D", count=2600), "OANDA practice"
    except DataError as e:
        notes.append(str(e))
        try:
            h4, d1 = yahoo.candles(pair, now)
        except DataError as e2:
            raise DataError(f"{e}; {e2}") from e2
        source = "Yahoo (estimated spread)"
    done = closed(h4)
    if done.empty:
        raise DataError(f"{source} sent no finished 4h candles")
    behind = last_expected_close(now) - done["close_time"].iloc[-1]
    stale = behind >= STALE_AFTER
    if stale:
        notes.append(f"Data is {behind.total_seconds() / 3600:.0f} hours behind (normal on market holidays)")
    return Market(pair, h4, d1, source, notes, stale)
