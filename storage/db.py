"""Signal log. A signal's levels are written once and never changed; only its result is added."""
import json
import sqlite3
from contextlib import contextmanager

import pandas as pd

import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS signal_log (
  id INTEGER PRIMARY KEY,
  strategy_version TEXT NOT NULL, pair TEXT NOT NULL, timeframe TEXT NOT NULL,
  direction INTEGER NOT NULL, candle_time TEXT NOT NULL, candle_close TEXT NOT NULL,
  source TEXT NOT NULL, bid REAL NOT NULL, ask REAL NOT NULL, spread REAL NOT NULL,
  entry REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL, atr REAL NOT NULL,
  units INTEGER, settings TEXT NOT NULL, created_at TEXT NOT NULL,
  outcome TEXT NOT NULL DEFAULT 'open', exit_price REAL, exit_time TEXT, r REAL,
  alert TEXT NOT NULL DEFAULT 'pending',
  UNIQUE (strategy_version, pair, timeframe, direction, candle_time)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_per_pair ON signal_log (strategy_version, pair) WHERE outcome = 'open';
CREATE TABLE IF NOT EXISTS pair_status (pair TEXT PRIMARY KEY, checked_at TEXT NOT NULL, status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
FIELDS = ["strategy_version", "pair", "timeframe", "direction", "candle_time", "candle_close", "source", "bid",
          "ask", "spread", "entry", "stop", "target", "atr", "units", "settings", "created_at"]


class Store:
    def __init__(self, path: str | None = None):
        self.path = path or settings.db_path()
        with self._db() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _db(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            with c:
                yield c
        finally:
            c.close()

    def add(self, sig: dict) -> bool:
        """True if this is a new signal. Repeats, and a second open trade on a pair, are ignored."""
        with self._db() as c:
            q = f"INSERT OR IGNORE INTO signal_log ({','.join(FIELDS)}) VALUES ({','.join('?' * len(FIELDS))})"
            return c.execute(q, [sig[f] for f in FIELDS]).rowcount == 1

    def signals(self, where: str = "1=1", args: tuple = ()) -> list[dict]:
        with self._db() as c:
            return [dict(r) for r in c.execute(f"SELECT * FROM signal_log WHERE {where} ORDER BY candle_close DESC", args)]

    def open_signals(self) -> list[dict]:
        return self.signals("outcome = 'open'")

    def close(self, signal_id: int, outcome: str, price: float, when: pd.Timestamp, r: float) -> None:
        with self._db() as c:
            c.execute("UPDATE signal_log SET outcome=?, exit_price=?, exit_time=?, r=? WHERE id=? AND outcome='open'",
                      (outcome, price, when.isoformat(), r, signal_id))

    # Alerts: pending -> sending -> sent. Only one worker can claim a pending alert.
    def claim_alert(self, signal_id: int) -> bool:
        with self._db() as c:
            return c.execute("UPDATE signal_log SET alert='sending' WHERE id=? AND alert='pending'",
                             (signal_id,)).rowcount == 1

    def set_alert(self, signal_id: int, state: str) -> None:
        with self._db() as c:
            c.execute("UPDATE signal_log SET alert=? WHERE id=?", (state, signal_id))

    def set_status(self, pair: str, now: pd.Timestamp, status: dict) -> None:
        with self._db() as c:
            c.execute("INSERT OR REPLACE INTO pair_status VALUES (?,?,?)", (pair, now.isoformat(), json.dumps(status)))

    def statuses(self) -> dict:
        with self._db() as c:
            return {r["pair"]: json.loads(r["status"]) | {"checked_at": r["checked_at"]}
                    for r in c.execute("SELECT * FROM pair_status")}

    def first_time(self, key: str, value: str) -> bool:
        """True if `key` did not already hold `value`. Used to send one health alert per problem."""
        with self._db() as c:
            return c.execute("INSERT INTO meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value "
                             "WHERE value <> excluded.value", (key, value)).rowcount == 1
