import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config import PAIRS, STRATEGY
from storage.db import Store
from tests.helpers import walk


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("FOREX_DB", str(tmp_path / "s.db"))
    monkeypatch.setenv("APP_PASSWORD", "right")
    return AppTest.from_file("../app.py", default_timeout=60)


def login(app, word):
    app.run()
    app.text_input[0].input(word)
    return app.button[0].click().run()


def test_wrong_password_shows_nothing(app):
    login(app, "wrong")
    assert not app.tabs and app.error[0].value == "Wrong password"


def test_no_password_set_locks_the_page(app, monkeypatch):
    monkeypatch.delenv("APP_PASSWORD")
    monkeypatch.setattr("settings.SECRETS_FILE", __import__("pathlib").Path("/nonexistent"))
    app.run()
    assert not app.tabs and not app.text_input


def test_all_tabs_render_empty_and_full(app):
    login(app, "right")
    assert not app.exception and len(app.tabs) == 4
    store, now = Store(), pd.Timestamp.now("UTC")
    daily = [float(v) for v in walk(800, "D")["c"]]
    for p in PAIRS:
        store.set_status(p, now, dict(source="test", notes=[], stale=False, reason="Waiting for a 4h entry", price=1.1,
                                      candle_close=now.isoformat(), adx=20.0, rsi=50.0, atr=0.004, trend=1, daily=daily))
    for i, p in enumerate(["EUR_USD", "USD_CAD"]):
        store.add(dict(strategy_version=STRATEGY.strategy_version, pair=p, timeframe="H4", direction=1, candle_time="x",
                       candle_close=now.isoformat(), source="test", bid=1.1, ask=1.1, spread=0.0, entry=1.1, stop=1.09,
                       target=1.12, atr=0.004, units=1000, settings=json.dumps(STRATEGY.to_dict()), created_at=now.isoformat()))
    store.close(store.signals("pair='USD_CAD'")[0]["id"], "win", 1.12, now, 2.0)
    app.run()
    assert not app.exception
    text = " ".join(m.value for m in app.markdown)
    assert "BUY ▲ EURUSD" in text
    assert {"Target first", "Trades"} <= {m.label for m in app.metric}
