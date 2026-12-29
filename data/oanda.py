"""OANDA v20 REST, practice accounts only."""
import time

import pandas as pd
import requests

import settings
from data.candles import PRICES, close_times

HOST = "https://api-fxpractice.oanda.com"  # practice host, on purpose not configurable
PAGE = 5000


class DataError(Exception):
    """A readable reason why data could not be fetched."""


class Oanda:
    def __init__(self, token: str, account_id: str | None = None, session=None, sleep=time.sleep):
        self.account_id, self.sleep = account_id, sleep
        self.http = session or requests.Session()
        self.http.headers["Authorization"] = f"Bearer {token}"

    @classmethod
    def from_settings(cls) -> "Oanda | None":
        token = settings.get("OANDA", "access_token")
        if not token:
            return None
        if settings.get("OANDA", "environment", "practice") != "practice":
            raise DataError("OANDA environment must be 'practice'. This app does not use live accounts.")
        return cls(token, settings.get("OANDA", "account_id"))

    def _get(self, path: str, params: dict, tries: int = 3) -> dict:
        for n in range(tries):
            try:
                r = self.http.get(HOST + path, params=params, timeout=20)
                if r.status_code == 200:
                    return r.json()
                reason = f"OANDA answered {r.status_code}"
                if r.status_code in (401, 403):
                    raise DataError(reason + ": check the practice token")
                if r.status_code < 500 and r.status_code != 429:
                    raise DataError(reason)
            except requests.RequestException as e:
                reason = f"OANDA unreachable ({type(e).__name__})"
            if n < tries - 1:
                self.sleep(2**n)
        raise DataError(reason)

    def candles(self, pair: str, frame: str, count: int = 1500, since: pd.Timestamp | None = None) -> pd.DataFrame:
        """Newest `count` candles, or everything from `since`, page by page."""
        params = {"granularity": frame, "price": "MBA", "dailyAlignment": 17,
                  "alignmentTimezone": "America/New_York"}
        path = f"/v3/instruments/{pair}/candles"
        if since is None:
            rows = self._get(path, params | {"count": count}).get("candles", [])
        else:
            rows, start = [], since.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            while True:
                page = self._get(path, params | {"count": PAGE, "from": start,
                                                 "includeFirst": "false" if rows else "true"}).get("candles", [])
                rows += page
                if len(page) < PAGE - 1:
                    break
                start = page[-1]["time"]
        if not rows:
            raise DataError(f"OANDA sent no {frame} candles for {pair}")
        return parse(rows, frame)

    def financing(self) -> dict:
        """Today's yearly swap rates: {pair: (long, short)}. Negative means you pay."""
        if not self.account_id:
            return {}
        items = self._get(f"/v3/accounts/{self.account_id}/instruments", {}).get("instruments", [])
        return {i["name"]: (float(i["financing"]["longRate"]), float(i["financing"]["shortRate"]))
                for i in items if "financing" in i}


def parse(rows: list, frame: str) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime([r["time"] for r in rows], utc=True), name="time")
    sides = {"": "mid", "b": "bid", "a": "ask"}
    df = pd.DataFrame({c: [float(r[sides[c[:-1]]][c[-1]]) for r in rows] for c in PRICES}, index=idx)
    df["close_time"] = close_times(df.index, frame)
    df["complete"] = [bool(r["complete"]) for r in rows]
    return df[~df.index.duplicated(keep="last")].sort_index()
