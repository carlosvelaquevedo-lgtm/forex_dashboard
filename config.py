"""Every number that shapes a signal lives here. Change one, change strategy_version."""
from dataclasses import asdict, dataclass

DISPLAY_TZ = "America/Chicago"
MARKET_TZ = "America/New_York"  # forex days run 5 PM to 5 PM New York


@dataclass(frozen=True)
class Pair:
    name: str  # OANDA instrument
    yahoo: str
    spread_pips: float  # used only when a source has no real bid/ask
    pip: float = 0.0001

    @property
    def label(self) -> str:
        return self.name.replace("_", "")


PAIRS = {
    p.name: p
    for p in (
        Pair("EUR_USD", "EURUSD=X", 1.4),
        Pair("USD_CAD", "USDCAD=X", 2.2),
        Pair("CAD_CHF", "CADCHF=X", 3.0),
        Pair("AUD_CAD", "AUDCAD=X", 2.5),
        Pair("NZD_CAD", "NZDCAD=X", 3.0),
    )
}


@dataclass(frozen=True)
class Strategy:
    strategy_version: str = "trend-5.0"
    # Trend: daily EMA fast vs slow
    trend_fast: int = 50
    trend_slow: int = 200
    # Entry: "cross" = 4h EMA 9/21 cross, "pullback" = first touch of EMA 21 that closes back with the trend
    entry_mode: str = "cross"
    entry_fast: int = 9
    entry_slow: int = 21
    min_adx: float = 25.0  # picked by backtest.run on its tuning years
    rsi_low: float = 30.0
    rsi_high: float = 70.0
    # Trade
    atr_stop: float = 1.5
    target_r: float = 2.0
    max_hold_bars: int = 120  # 4h candles, about 20 trading days
    slippage_pips: float = 0.5  # on entry, on stops and on timeouts
    risk_pct: float = 1.0
    # History needed before a signal is allowed
    warmup_daily: int = 250
    warmup_h4: int = 250

    def to_dict(self) -> dict:
        return asdict(self)


STRATEGY = Strategy()

MAX_SIGNAL_DELAY_MIN = 60  # a signal found later than this is not logged: its entry price is gone
