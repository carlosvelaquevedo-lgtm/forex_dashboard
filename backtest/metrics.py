import numpy as np
import pandas as pd


def summary(t: pd.DataFrame) -> dict:
    """Results in R: 1R is the amount risked on one trade."""
    n = len(t)
    if n == 0:
        return {"trades": 0}
    r = t.sort_values("exit_time")["r"].to_numpy()
    curve = np.concatenate([[0], np.cumsum(r)])
    lost = -r[r < 0].sum()
    out = {
        "trades": n,
        "win_rate": round(float((r > 0).mean() * 100), 1),
        "avg_r": round(float(r.mean()), 3),
        "margin": round(float(1.96 * r.std(ddof=1) / np.sqrt(n)), 3) if n > 1 else None,
        "profit_factor": round(float(r[r > 0].sum() / lost), 2) if lost > 0 else None,
        "total_r": round(float(r.sum()), 1),
        "max_drawdown_r": round(float((np.maximum.accumulate(curve) - curve).max()), 1),
        "timeouts": int((t["outcome"] == "timeout").sum()),
    }
    if "swap_r" in t and t["swap_r"].notna().all():
        out["avg_r_after_swap"] = round(float((t["r"] + t["swap_r"]).mean()), 3)
    return out


def coin_flip(t: pd.DataFrame, runs: int = 5000, seed: int = 7) -> dict:
    """Same entry times, but a coin picks buy or sell. How often does the coin do at least as well?"""
    t = t.dropna(subset=["r_opposite"])
    if len(t) == 0:
        return {}
    pair = t[["r", "r_opposite"]].to_numpy()
    pick = np.random.default_rng(seed).integers(0, 2, (runs, len(t)))
    means = pair[np.arange(len(t)), pick].mean(axis=1)
    return {"coin_avg_r": round(float(pair.mean()), 3),
            "coin_beats_strategy_pct": round(float((means >= pair[:, 0].mean()).mean() * 100), 1)}


def report(t: pd.DataFrame) -> dict:
    return summary(t) | coin_flip(t) | {
        "by_pair": {k: summary(g) for k, g in t.groupby("pair")},
        "by_direction": {k: summary(g) for k, g in t.groupby("direction")},
    }


def verdict(r: dict) -> tuple[bool, str]:
    """Pass only if the whole margin of error is above zero and a coin rarely does as well."""
    if r.get("trades", 0) < 100:
        return False, "Too few trades to judge"
    if r["avg_r"] <= 0:
        return False, "Lost money on unseen data"
    if r["avg_r"] - r["margin"] <= 0 or r.get("coin_beats_strategy_pct", 100) > 5:
        return False, "Not clearly better than luck"
    if r.get("avg_r_after_swap", r["avg_r"]) <= 0:
        return False, "Swap fees erase the profit"
    return True, "Profitable on unseen data, after costs"
