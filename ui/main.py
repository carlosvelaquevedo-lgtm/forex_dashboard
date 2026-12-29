import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from backtest.metrics import summary
from backtest.run import REPORTS
from config import DISPLAY_TZ, PAIRS, STRATEGY
from data.candles import last_expected_close
from odds.engine import first_touch, fit, ranges, simulate
from storage.db import Store
from ui.login import require_login
from worker import alerts
from worker.run import run_once

BLUE = "#2a78d6"
HORIZONS = {"1 week": 5, "1 month": 21, "3 months": 63}


def local(t) -> str:
    return pd.Timestamp(t).tz_convert(DISPLAY_TZ).strftime("%b %-d, %-I:%M %p")


def signed(r) -> str:
    return "–" if r is None or pd.isna(r) else f"{r:+.2f}R"


def side(d) -> str:
    return "BUY ▲" if d > 0 else "SELL ▼"


def load_report() -> dict | None:
    f = REPORTS / "latest.json"
    return json.loads(f.read_text()) if f.exists() else None


def trust_banner(rep: dict | None) -> None:
    if rep is None:
        st.warning("**Unproven.** No backtest has been run yet. Demo only.")
    elif not rep["live_settings_match"]:
        st.warning("**Unproven.** The live settings differ from the tested ones. Demo only.")
    elif not rep["passed"]:
        st.warning(f"**Unproven.** Backtest on unseen years: {rep['verdict'].lower()}. Demo only.")
    else:
        st.info(f"Backtest: {rep['verdict'].lower()}. Stay on demo until the track record agrees.")


# ── Signals ──────────────────────────────────────────────────────────────────
def signals_page(store: Store, status: dict) -> None:
    trust_banner(load_report())
    now = pd.Timestamp.now("UTC")
    checked = [pd.Timestamp(s["checked_at"]) for s in status.values()]
    left, right = st.columns([3, 1], vertical_alignment="center")
    if checked:
        left.caption(f"Last check {local(max(checked))} Chicago time")
        if max(checked) < last_expected_close(now) and now - last_expected_close(now) > pd.Timedelta(minutes=30):
            st.error("The last 4h candle was not checked. Is the worker running?")
    if right.button("Check now", width="stretch"):
        with st.spinner("Checking five pairs"):
            out = run_once(store)
        st.session_state.flash = f"{out['new']} new, {out['scored']} finished"
        st.rerun()
    if msg := st.session_state.pop("flash", None):
        st.toast(msg)

    st.subheader("Open signals")
    live = store.open_signals()
    if not live:
        st.write("None right now.")
    for s in live:
        with st.container(border=True):
            price = status.get(s["pair"], {}).get("price")
            r = s["direction"] * (price - s["entry"]) / abs(s["entry"] - s["stop"]) if price else None
            st.markdown(f"**{side(s['direction'])} {PAIRS[s['pair']].label}** · now {signed(r)}")
            for col, (name, v) in zip(st.columns(4), [
                ("Entry", f"{s['entry']:.5f}"), ("Stop", f"{s['stop']:.5f}"), ("Target", f"{s['target']:.5f}"),
                (f"Size, {STRATEGY.risk_pct:g}% risk", f"{s['units']:,} units" if s["units"] else "–")]):
                col.metric(name, v)
            st.caption(f"4h candle closed {local(s['candle_close'])} · {s['source']} · alert {s['alert']}")

    st.subheader("All pairs")
    rows = []
    for p, spec in PAIRS.items():
        x = status.get(p)
        if not x:
            rows.append({"Pair": spec.label, "Status": "Not checked yet"})
        elif "error" in x:
            rows.append({"Pair": spec.label, "Status": x["error"], "Checked": local(x["checked_at"])})
        else:
            rows.append({"Pair": spec.label, "Price": f"{x['price']:.5f}",
                         "Daily trend": {1: "Up ▲", -1: "Down ▼"}.get(x["trend"], "–"), "Status": x["reason"],
                         "ADX": f"{x['adx']:.0f}", "RSI": f"{x['rsi']:.0f}",
                         "Source": x["source"] + (" · OLD DATA" if x["stale"] else ""),
                         "Notes": "; ".join(x["notes"]), "Checked": local(x["checked_at"])})
    st.dataframe(pd.DataFrame(rows).fillna(""), hide_index=True, width="stretch")
    if not alerts.configured():
        st.caption("No alert channel is set up. Add Telegram, a webhook or email in your secrets.")


# ── Odds ─────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Simulating", max_entries=20)
def paths(daily: tuple):
    v = fit(np.array(daily))
    return simulate(v, 126)


def odds_page(status: dict) -> None:
    st.write("How far price may move, and which level it may reach first. This assumes up and down are equally likely.")
    ready = [p for p in PAIRS if "daily" in status.get(p, {})]
    if not ready:
        st.info("Press **Check now** on the Signals tab to load prices.")
        return
    a, b = st.columns(2)
    pair = a.segmented_control("Pair", ready, default=ready[0], format_func=lambda p: PAIRS[p].label) or ready[0]
    name = b.segmented_control("Time", list(HORIZONS), default="1 month") or "1 month"
    s, days = status[pair], HORIZONS[name]
    price = s["price"]
    try:
        x, var = paths(tuple(s["daily"]))
    except ValueError as e:
        st.info(f"{PAIRS[pair].label} {e}.")
        return
    q80, q50 = (np.concatenate([[0], ranges(x[:, :days], q)]) for q in (0.8, 0.5))
    st.subheader(f"80% chance {PAIRS[pair].label} ends between {price * np.exp(-q80[-1]):.4f} and {price * np.exp(q80[-1]):.4f}")
    st.caption(f"{name} from {local(s['checked_at'])}, price {price:.5f}. One time in five it ends outside."
               + (" **This price is old.**" if s["stale"] else ""))
    df = pd.DataFrame({"day": range(days + 1), "lo80": price * np.exp(-q80), "hi80": price * np.exp(q80),
                       "lo50": price * np.exp(-q50), "hi50": price * np.exp(q50)})
    base = alt.Chart(df).encode(x=alt.X("day:Q", title="Trading days from now", scale=alt.Scale(domain=[0, days], nice=False)))
    tip = [alt.Tooltip("day", title="Day")] + [alt.Tooltip(c, title=t, format=".4f") for c, t in (
        ("hi80", "80% high"), ("hi50", "50% high"), ("lo50", "50% low"), ("lo80", "80% low"))]
    y = alt.Y("lo80:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(format=".4f"))
    st.altair_chart(alt.layer(
        base.mark_area(color=BLUE, opacity=0.25).encode(y=y, y2="hi80", tooltip=tip),
        base.mark_area(color=BLUE, opacity=0.45).encode(y=alt.Y("lo50:Q", title=None), y2="hi50", tooltip=tip),
    ).properties(height=300), width="stretch")
    st.caption("Light band: 80%. Dark band: 50%.")

    st.subheader("Target or stop first?")
    d = 1 if st.segmented_control("Side", ["Buy", "Sell"], default="Buy", key=f"side{pair}") != "Sell" else -1
    gap = STRATEGY.atr_stop * s["atr"]
    c1, c2 = st.columns(2)
    kind = dict(format="%.5f", step=0.0005, min_value=0.0001)
    target = c1.number_input("Target", value=round(price + d * gap * STRATEGY.target_r, 5), key=f"t{pair}{d}", **kind)
    stop = c2.number_input("Stop", value=round(price - d * gap, 5), key=f"s{pair}{d}", **kind)
    if d * (target - price) <= 0 or d * (price - stop) <= 0:
        st.error(f"For a {'buy' if d > 0 else 'sell'}, price {price:.5f} must sit between the stop and the target.")
        return
    o = first_touch(x, var, np.log(target / price), np.log(stop / price))
    for col, (k, t) in zip(st.columns(3), [("target", "Target first"), ("stop", "Stop first"), ("neither", "Neither in 6 months")]):
        col.metric(t, f"{o[k]:.0%}")
    need = abs(price - stop) / (abs(price - stop) + abs(target - price))
    st.caption(f"This trade needs to win more than {need:.0%} of the time to make money, before costs. "
               "That is about what chance gives, so any profit must come from picking direction.")


# ── Backtest ─────────────────────────────────────────────────────────────────
def show_numbers(m: dict) -> None:
    if not m.get("trades"):
        st.write("No finished trades yet.")
        return
    margin = f"±{m['margin']:.2f}R" if m.get("margin") is not None else None
    items = [("Trades", m["trades"], None), ("Win rate", f"{m['win_rate']:.0f}%", None),
             ("Average result", signed(m["avg_r"]), margin),
             ("Profit factor", m["profit_factor"] if m["profit_factor"] is not None else "–", None),
             ("Worst drop", f"{m['max_drawdown_r']:.1f}R", None)]
    for col, (k, v, delta) in zip(st.columns(5), items):
        col.metric(k, v, delta, delta_color="off", delta_arrow="off")


def curve(points: list) -> None:
    df = pd.DataFrame(points, columns=["time", "r"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    st.altair_chart(alt.Chart(df).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=40, color=BLUE)).encode(
        x=alt.X("time:T", title=None), y=alt.Y("r:Q", title="Total result (R)"),
        tooltip=[alt.Tooltip("time:T", title="Closed"), alt.Tooltip("r:Q", title="Total R", format="+.1f")]),
        width="stretch")


def table(groups: dict, first: str) -> None:
    st.dataframe(pd.DataFrame([{first: PAIRS[k].label if k in PAIRS else k, "Trades": m["trades"],
                                "Win rate": f"{m['win_rate']:.0f}%", "Average": signed(m["avg_r"]),
                                "Profit factor": "–" if m["profit_factor"] is None else f"{m['profit_factor']:.2f}",
                                "Worst drop": f"{m['max_drawdown_r']:.1f}R"} for k, m in groups.items()]),
                 hide_index=True, width="stretch")


def backtest_page() -> None:
    rep = load_report()
    if rep is None:
        st.info("No backtest yet. Run `python -m backtest.run`.")
        return
    t = rep["test"]
    st.subheader(rep["verdict"])
    st.caption(f"Unseen period {rep['test_years'][0]} to {rep['test_years'][1]} · {rep['source']} · "
               f"{', '.join(PAIRS[p].label for p in rep['pairs'])}. 1R is the amount risked on one trade.")
    show_numbers(t)
    if "coin_beats_strategy_pct" in t:
        st.write(f"**Coin test:** same entry times, buy or sell picked by a coin, averaged {signed(t['coin_avg_r'])}. "
                 f"The coin did at least as well in {t['coin_beats_strategy_pct']:.0f}% of 5,000 tries. Under 5% would suggest real skill.")
    if "avg_r_after_swap" in t:
        st.write(f"After swap fees, at today's rates: {signed(t['avg_r_after_swap'])} per trade.")
    elif not rep["swap_included"]:
        st.caption("Swap fees are not included in this run.")
    if rep["curve"]:
        curve(rep["curve"])
    table(t.get("by_pair", {}), "Pair")
    table(t.get("by_direction", {}), "Side")
    with st.expander(f"Settings tried on the earlier years, {rep['tune_years'][0]} to {rep['tune_years'][1]}"):
        table({f"{x['entry_mode']}, ADX {x['min_adx']:.0f}+": x for x in rep["tuning"] if x["trades"]}, "Setting")


# ── Track record ─────────────────────────────────────────────────────────────
def record_page(store: Store) -> None:
    st.write("Signals logged live, before the result was known. Backtest results are never mixed in.")
    done = [s for s in store.signals("outcome <> 'open'") if s["strategy_version"] == STRATEGY.strategy_version]
    show_numbers(summary(pd.DataFrame(done)) if done else {})
    if done:
        by_time = sorted(done, key=lambda s: s["exit_time"])
        curve(list(zip([s["exit_time"] for s in by_time], np.cumsum([s["r"] for s in by_time]))))
    if every := store.signals():
        st.subheader("Every signal")
        st.dataframe(pd.DataFrame([{
            "Closed candle": local(s["candle_close"]), "Pair": PAIRS[s["pair"]].label, "Side": side(s["direction"]),
            "Entry": f"{s['entry']:.5f}", "Stop": f"{s['stop']:.5f}", "Target": f"{s['target']:.5f}",
            "Result": s["outcome"], "R": signed(s["r"]), "Ended": local(s["exit_time"]) if s["exit_time"] else "",
            "Source": s["source"], "Version": s["strategy_version"]} for s in every]), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Forex signals", page_icon="📈", layout="wide")
    require_login()
    store = Store()
    status = store.statuses()
    st.title("Forex signals")
    tabs = st.tabs(["Signals", "Odds", "Backtest", "Track record"])
    with tabs[0]:
        signals_page(store, status)
    with tabs[1]:
        odds_page(status)
    with tabs[2]:
        backtest_page()
    with tabs[3]:
        record_page(store)
