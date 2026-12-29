import pandas as pd
import pytest

from data.candles import add_spread, close_times, last_expected_close, market_open, resample
from data.oanda import DataError, Oanda, parse


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_daily_close_follows_new_york_clock_changes():
    starts = pd.DatetimeIndex([ts("2026-03-05 22:00"), ts("2026-03-08 21:00"), ts("2026-10-30 21:00")])
    assert list(close_times(starts, "D")) == [ts("2026-03-06 22:00"), ts("2026-03-09 21:00"), ts("2026-10-31 21:00")]


def test_resample_aligns_to_5pm_new_york_and_marks_unfinished():
    idx = pd.date_range("2026-01-05 22:00", periods=30, freq="1h", tz="UTC")
    h1 = add_spread(pd.DataFrame({c: range(1, 31) for c in "ohlc"}, index=idx, dtype=float), 0.2)
    h4 = resample(h1, "H4", idx[-1] + pd.Timedelta(hours=1))
    assert h4.index[0] == ts("2026-01-05 22:00") and (h4["o"].iloc[0], h4["c"].iloc[0]) == (1, 4)
    assert h4["ao"].iloc[0] == pytest.approx(1.1)
    assert list(h4["complete"].tail(2)) == [True, False]
    d = resample(h1, "D", idx[-1] + pd.Timedelta(hours=1))
    assert list(d["complete"]) == [True, False] and d["close_time"].iloc[0] == ts("2026-01-06 22:00")


def test_market_hours_and_expected_close():
    assert not market_open(ts("2026-01-10 12:00")) and market_open(ts("2026-01-07 12:00"))
    assert last_expected_close(ts("2026-01-10 12:00")) == ts("2026-01-09 22:00")  # Saturday -> Friday close
    assert last_expected_close(ts("2026-01-07 14:05")) == ts("2026-01-07 14:00")


def candle(t, done=True):
    side = dict(o="1.1", h="1.2", l="1.0", c="1.15")
    return dict(time=t, mid=side, bid=side, ask=side, complete=done)


def test_parse_keeps_complete_flag():
    df = parse([candle("2026-01-05T22:00:00.000000000Z"), candle("2026-01-06T02:00:00.000000000Z", False)], "H4")
    assert list(df["complete"]) == [True, False]


class Reply:
    def __init__(self, status, body=None):
        self.status_code, self.body = status, body

    def json(self):
        return self.body


class Http:
    def __init__(self, replies):
        self.replies, self.headers, self.calls = list(replies), {}, []

    def get(self, url, params, timeout):
        self.calls.append((url, params))
        return self.replies.pop(0)


def test_retries_then_succeeds_on_practice_host():
    http = Http([Reply(503), Reply(200, {"candles": [candle("2026-01-05T22:00:00Z")]})])
    assert len(Oanda("x", session=http, sleep=lambda s: None).candles("EUR_USD", "H4")) == 1
    assert all("fxpractice" in u for u, _ in http.calls)


def test_bad_token_is_a_clear_error_without_retry():
    http = Http([Reply(401)])
    with pytest.raises(DataError, match="practice token"):
        Oanda("x", session=http).candles("EUR_USD", "H4")
    assert len(http.calls) == 1


def test_history_is_paged(monkeypatch):
    monkeypatch.setattr("data.oanda.PAGE", 3)
    t = [f"2026-01-0{d}T22:00:00Z" for d in range(1, 6)]
    http = Http([Reply(200, {"candles": [candle(x) for x in t[:3]]}), Reply(200, {"candles": [candle(t[3])]})])
    df = Oanda("x", session=http).candles("EUR_USD", "D", since=ts("2026-01-01"))
    assert len(df) == 4 and http.calls[1][1]["from"] == t[2]


def test_live_environment_is_refused(monkeypatch):
    monkeypatch.setenv("OANDA_TOKEN", "x")
    monkeypatch.setenv("OANDA_ENVIRONMENT", "live")
    with pytest.raises(DataError, match="practice"):
        Oanda.from_settings()
