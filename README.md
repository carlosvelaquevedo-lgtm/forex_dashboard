# Forex signals

Signals, price odds and an honest track record for EURUSD, USDCAD, CADCHF, AUDCAD and NZDCAD.
It places no trades. **OANDA practice accounts only, and the signals are unproven:** see the Backtest tab.

## Set up

Needs Python 3.11 or newer.

```
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then fill it in
python -m backtest.run      # about 12 years of OANDA candles, writes reports/latest.json
streamlit run app.py        # dashboard
python -m worker.run --loop # signals and alerts, in a second terminal
```

Without an OANDA token the app uses Yahoo prices with an estimated spread, and says so.

**Hosting.** The worker and dashboard must share one `signals.db` on a disk that survives restarts. Set its
place with `FOREX_DB`. Streamlit Community Cloud wipes its disk, so the track record would be lost there. With
cron instead of `--loop`, run `python -m worker.run` a few minutes after each 4h close (1, 5 and 9, AM and PM,
New York time), and again 10 minutes later as a retry. Running it twice never duplicates a signal or an alert.

## Strategy `trend-5.0`

All settings are in `config.py`. Change one and you must change `strategy_version`.

- **Trend:** daily EMA 50 against EMA 200, using only days that have closed.
- **Entry:** 4h EMA 9/21 cross in the trend's direction, ADX 25 or more, DI agrees, RSI between 30 and 70 on the
  trend's side. Finished candles only, one signal per cross.
- **Trade:** enter at the next candle's open. Stop 1.5 ATR, target twice the stop, out after 120 candles.
  One open trade per pair. Size risks 1% of the account.

## Backtest

`backtest.run` tries 6 settings on the first 65% of the history, picks the best, and tests it on the rest.
Buys fill at the ask and sells at the bid, plus slippage. A gap past the stop fills at the open. If a candle holds
both stop and target, the stop counts. It passes only if the average result is above zero by more than the margin
of error, a coin flip rarely matches it, and swap fees at today's rates don't erase it.
Testing many ideas on the same unseen years makes them seen, so do not keep re-running with new rules until one passes.

The report committed here used hourly bid files (HistData and Dukascopy, 2015 to Dec 16, 2026) for EURUSD, USDCAD
and CADCHF, with estimated spreads and no swap fees. The rules lost money on the unseen years. Those files label summer
hours one hour late; this was corrected before the run. An OANDA run replaces the report and adds AUDCAD and NZDCAD.

## Odds

Port of the Forex odds page: no direction, just volatility. Checked monthly over 172 start dates on Federal Reserve
daily rates (2012-2026), the 80% ranges held 77-85% of the time across the five pairs at 1 week, 1 month and 3 months.

## Code

`data/` candles and sources · `strategy/` rules · `backtest/` simulation and report · `odds/` ranges ·
`storage/` signal log · `worker/` scheduled run and alerts · `ui/` dashboard · `tests/`

Tests: `pip install -r requirements-dev.txt && pytest`

Not included: news-day calendar, interest-rate gaps as a signal.
