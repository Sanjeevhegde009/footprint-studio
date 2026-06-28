# Footprint Studio: order-flow charting + AI strategy lab

Chart any market (your OHLCV CSVs, Yahoo Finance, or order-flow tick data), describe
a strategy in plain English, and **backtest it over the full price history**.
Footprint order-flow, candlesticks, indicators and an LLM-powered **AI Strategy
Lab**, in a fast FastAPI + HTML5-Canvas web app. Opens on the **NIFTY 50 (^NSEI)**
out of the box, with no data setup required.

![Footprint order-flow chart](docs/footprint.png)
*Bid×Ask footprint with imbalance, POC, value area, volume profile and cumulative delta.*

![Candlestick chart, any source](docs/candlestick.png)
*Source-agnostic candlestick + volume (here a full option contract life), auto-scaled.*

It also ships a **NIFTY 0-DTE gamma-blast research case study**: a leak-checked
pipeline (parquet lake → put-call-parity synthetic spot → triple-barrier labels →
walk-forward CV → LightGBM/GRU) with a deliberately honest verdict in
**[`RESULTS.md`](RESULTS.md)** (the framework is solid; no model beats random
out-of-sample under realistic costs).

## Layout
```
config/        settings.yaml (paths, costs, exits, CV) + labeling.yaml (versioned)
src/nifty_gamma/
  io/          contracts.py (registry/calendar), ingest.py (CSV->parquet, 0-DTE)
  bars/        build_bars.py (1s/1min bars, tick-rule CVD, OI delta)
  spot/        parity.py (put-call-parity synthetic spot), yahoo.py (cross-check)
  labeling/    triple_barrier.py (blast regime + onset target + duration)
  features/    build_features.py (causal feature store)
  backtest/    engine.py, execution.py (NSE costs+slippage), metrics.py (Sortino+CI)
  cv/          walkforward.py (expiry-level, lockbox)
  models/      baseline_gbm.py (LightGBM classifier + duration regressor)
scripts/       run_pipeline.py, validate_backtester.py
tests/         costs, leakage (causal), parity, oracle>random
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

# 1) Launch the charting app + AI Strategy Lab (works with NO local data via Yahoo)
python scripts/run_footprint.py                     # http://127.0.0.1:8000
# 2) (optional) run the 0-DTE research pipeline if you have the tick CSVs
python scripts/run_pipeline.py --stage all
pytest -q
```
A fresh clone works out of the box: the app ships a `sample_data/ohlcv/DEMO.csv`
for the **ohlcv_csv** source, and **yahoo** needs no data at all. To chart the NIFTY
tick footprints, point `NIFTY_RAW_CSV_DIR` at your option-tick CSV folder (or drop it
in `./nifty_tick_dec2024_nov2025/`). All paths in `config/settings.yaml` are
repo-relative by default and overridable via env vars, with no machine-specific paths.

## Data sources & chart types (data-agnostic)
The chart/backtest engine is decoupled from any single data format via **pluggable
data sources** (config `data:` in `settings.yaml`, switchable in the UI **Source**
dropdown):
- **nifty_options** (tick): the original NIFTY option tick CSVs, full order flow.
- **ohlcv_csv** (bar): *bring your own* OHLCV CSVs (header with datetime + open/
  high/low/close/volume) dropped in the configured folder.
- **yahoo** (bar): any equity / index / crypto via `yfinance` (e.g. `AAPL`,
  `^NSEI`, `BTC-USD`); works with **no local data at all**.

**Two chart types** (UI **Chart** dropdown):
- **Footprint**: order-flow cluster chart; requires a *tick* source.
- **Candlestick**: OHLC candles + volume; works for **any** source (no volume
  profile / footprint / order-flow panels, as those need ticks).

So a fresh clone with zero order-flow data can still **chart (candlestick),
create, visualize and backtest** strategies, e.g. via Yahoo. Annualization is
inferred from the data (not hard-coded to NSE hours), so crypto/US/FX work too.

## Footprint chart (order-flow web app)
Full-stack Bid×Ask footprint charting over the raw tick files (FastAPI + Canvas).
```bash
python scripts/run_footprint.py     # http://127.0.0.1:8000
```
Open the URL in your browser, search a contract (e.g. "25000 CE"), pick a date/timeframe.
Features: tick-rule Bid×Ask cells, diagonal **imbalance** highlighting (adjustable ratio),
per-bar **POC** + **Value Area**, bar **delta** footer, **cumulative-delta** subpanel,
**OHLC** overlay, session **volume profile**, and full **zoom/pan/crosshair/tooltip**
(wheel = time zoom, Shift+wheel = price zoom, drag = pan). Modes: Bid×Ask / Delta / Volume.
Code: `src/nifty_gamma/footprint/` (`aggregate.py`, `server.py`, `static/`).

## AI Strategy Lab (LLM strategy co-pilot)
Built into the footprint app (click **🧠 Strategy**). Describe a strategy in plain
English → an LLM writes a `generate_signals(df)` function → **visualize signals on
the chart** (▲ long / ▼ short / ✕ exit) → **Backtest** across the symbol's history
→ metrics (Sortino, Sharpe, win rate, profit factor, max DD, …) + equity curve.

```bash
cp .env.example .env      # then add ANTHROPIC_API_KEY (Claude, preferred) or OPENAI_API_KEY
# restart the server to pick up the key
```
- Provider-agnostic: uses Anthropic/Claude if its key is set, else OpenAI.
- **Built-in example strategies** (CVD momentum, delta reversal, VWAP trend) work
  with **no key** so the pipeline is usable immediately.
- AI-generated code is **shown for review before it runs** and executed in a
  **restricted sandbox** (AST-checked: no imports/file/network/eval, numpy+pandas
  only, thread timeout). Backtests are intraday (flat overnight) with fees+slippage.
- Code: `footprint/llm.py` (provider client), `footprint/strategy_runtime.py`
  (bar series, sandbox, backtester), endpoints `/api/llm/*` and `/api/strategy/*`.

## Key facts
- Data: 10,316 CSVs / 356M ticks → filtered to **40M expiry-day rows** (254 MB parquet).
- Synthetic spot via put-call parity matches NIFTY daily close to **~0.1 points**.
- Backtester validated: oracle Sortino ≈ 4.2; random ATM 0-DTE ≈ flat (the benchmark to beat).
