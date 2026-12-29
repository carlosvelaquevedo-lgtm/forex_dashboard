"""Tune on the earlier years, then test once on later years the tuning never saw.

    python -m backtest.run                          # OANDA practice candles
    python -m backtest.run --source csv --folder X  # X/EUR_USD.csv: time,o,h,l,c, UTC start times, 1h or smaller
"""
import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backtest.engine import COLUMNS, run_pair
from backtest.metrics import report, summary, verdict
from config import PAIRS, STRATEGY
from data.candles import add_spread, resample
from data.oanda import Oanda

REPORTS = Path(__file__).parent.parent / "reports"
GRID = [dict(entry_mode=m, min_adx=a) for m in ("cross", "pullback") for a in (15.0, 20.0, 25.0)]


def from_oanda(years: int):
    api = Oanda.from_settings()
    if api is None:
        raise SystemExit("Add your OANDA practice token first. See README.")
    since = pd.Timestamp.now("UTC") - pd.DateOffset(years=years)
    warm = since - pd.DateOffset(years=2)
    data = {p: (api.candles(p, "H4", since=since), api.candles(p, "D", since=warm)) for p in PAIRS}
    return data, api.financing(), "OANDA practice, real bid/ask"


def from_csv(folder: str):
    data = {}
    for p, spec in PAIRS.items():
        f = Path(folder) / f"{p}.csv"
        if not f.exists():
            print(f"{p}: no file, skipped")
            continue
        df = pd.read_csv(f, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True)
        df = add_spread(df[list("ohlc")], spec.spread_pips * spec.pip)
        data[p] = resample(df, "H4", df.index[-1]), resample(df, "D", df.index[-1])
    return data, {}, "CSV files, estimated spread"


def run_all(data, s, start=None, end=None, financing=None) -> pd.DataFrame:
    parts = [run_pair(p, h4, d1, s, start, end, (financing or {}).get(p)) for p, (h4, d1) in data.items()]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def study(data, financing, source, tune_share=0.65) -> dict:
    lo = max(h4.index[0] for h4, _ in data.values())
    hi = min(h4.index[-1] for h4, _ in data.values())
    split = (lo + (hi - lo) * tune_share).floor("D")
    # Trades still open at the split would be scored on unseen candles, so tuning data stops there.
    early = {p: (h4[h4["close_time"] <= split], d1[d1["close_time"] <= split]) for p, (h4, d1) in data.items()}
    tuning = []
    for g in GRID:
        tuning.append(g | summary(run_all(early, replace(STRATEGY, **g))))
    good = [t for t in tuning if t["trades"] >= 50]
    if not good:
        raise SystemExit("Too few trades in the tuning years. Use a longer history.")
    best = max(good, key=lambda t: t["avg_r"])
    s = replace(STRATEGY, entry_mode=best["entry_mode"], min_adx=best["min_adx"])
    trades = run_all(data, s, start=split, financing=financing)
    test = report(trades)
    ok, why = verdict(test)
    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": source,
        "pairs": list(data), "tune_years": [str(lo.date()), str(split.date())],
        "test_years": [str(split.date()), str(hi.date())], "tuning": tuning, "strategy": s.to_dict(),
        "live_settings_match": s == STRATEGY, "test": test, "passed": ok, "verdict": why,
        "swap_included": bool(financing),
        "curve": [[t.isoformat(), round(float(v), 2)] for t, v in
                  trades.sort_values("exit_time").set_index("exit_time")["r"].cumsum().items()] if len(trades) else [],
    }


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--source", choices=["oanda", "csv"], default="oanda")
    a.add_argument("--folder")
    a.add_argument("--years", type=int, default=12)
    a.add_argument("--out", default=str(REPORTS / "latest.json"))
    args = a.parse_args()
    if args.source == "csv" and not args.folder:
        a.error("--source csv needs --folder")
    data, fin, source = from_csv(args.folder) if args.source == "csv" else from_oanda(args.years)
    if not data:
        raise SystemExit("No price data found")
    result = study(data, fin, source)
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=1))


if __name__ == "__main__":
    main()
