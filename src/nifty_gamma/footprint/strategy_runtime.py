"""Strategy runtime: bar-series builder, sandboxed strategy executor, backtester.

A strategy is a Python snippet defining:

    def generate_signals(df):
        # df: pandas DataFrame with columns open, high, low, close, volume,
        #     buy_vol, sell_vol, delta, cum_delta, vwap, oi  (one row per bar)
        # return: array-like of target positions per bar, +1 long / 0 flat / -1 short
        ...
        return positions

The code is AST-validated (no imports / dunder / file / network / eval) and run
in a restricted namespace with only numpy (np) and pandas (pd) available, in a
worker thread with a timeout. This is AI-/user-authored code on the user's own
local data — review-before-run in the UI plus these guards keep it contained.
"""
from __future__ import annotations

import ast
import datetime as dt
import threading

import numpy as np
import pandas as pd
import polars as pl

from nifty_gamma.footprint.aggregate import _classify, _json_safe, _valid_date, clamp_interval
from nifty_gamma.footprint.datasources import get_source

FEATURE_COLS = ["open", "high", "low", "close", "volume", "buy_vol", "sell_vol",
                "delta", "cum_delta", "vwap", "oi"]
# columns that only exist when the data source provides order flow (tick data)
ORDERFLOW_COLS = ["buy_vol", "sell_vol", "delta", "cum_delta", "oi"]


# ---------------------------------------------------------------- bar series ---
def build_bar_series(symbol: str, interval_sec: int = 300, start: str | None = None,
                     end: str | None = None, source_id: str | None = None) -> pl.DataFrame:
    """Unified bar series. Tick sources get full order-flow columns; bar (OHLCV)
    sources get OHLCV + an approximate vwap, with order-flow columns zeroed/null."""
    symbol = (symbol or "").strip()
    if not symbol:
        return pl.DataFrame()
    for d in (start, end):
        if not _valid_date(d):
            raise ValueError(f"invalid date {d!r} (expected YYYY-MM-DD)")
    interval_sec = clamp_interval(interval_sec)
    src = get_source(source_id)
    if src.capability == "tick":
        ticks = src.load_ticks(symbol, start, end)
        if ticks.height == 0:
            return pl.DataFrame()
        has_oi = "oi" in ticks.columns
        df = _classify(ticks.sort("ts")).with_columns(bar=pl.col("ts").dt.truncate(f"{interval_sec}s"))
        aggs = [pl.col("price").first().alias("open"), pl.col("price").max().alias("high"),
                pl.col("price").min().alias("low"), pl.col("price").last().alias("close"),
                pl.col("volume").sum().alias("volume"), pl.col("buy").sum().alias("buy_vol"),
                pl.col("sell").sum().alias("sell_vol"),
                (pl.col("price") * pl.col("volume")).sum().alias("pv")]
        if has_oi:
            aggs.append(pl.col("oi").last().alias("oi"))
        bars = (df.group_by("bar").agg(aggs).sort("bar")
                .with_columns(vwap=(pl.col("pv") / pl.col("volume")),
                              delta=(pl.col("buy_vol") - pl.col("sell_vol")))
                .with_columns(cum_delta=pl.col("delta").cum_sum())
                .rename({"bar": "ts"}).drop("pv"))
        if not has_oi:
            bars = bars.with_columns(oi=pl.lit(None, dtype=pl.Float64))
    else:
        bars = src.load_bars(symbol, interval_sec, start, end)
        if bars.height == 0:
            return pl.DataFrame()
        bars = bars.with_columns(
            buy_vol=pl.lit(0.0), sell_vol=pl.lit(0.0), delta=pl.lit(0.0),
            cum_delta=pl.lit(0.0), oi=pl.lit(None, dtype=pl.Float64),
            vwap=((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0))
    return bars.select("ts", *FEATURE_COLS)


def to_pandas(bars: pl.DataFrame) -> pd.DataFrame:
    pdf = bars.to_pandas()
    pdf["ts"] = pd.to_datetime(pdf["ts"])
    return pdf


# --------------------------------------------------------------- sandbox ------
# Pure escape vectors — never legitimate as identifiers. Other "dangerous"
# builtins (open, getattr, exit, ...) are simply absent from the sandbox
# namespace, so they fail at runtime if referenced and need no name ban — that
# also lets strategies use words like `exit`/`open` as ordinary variables.
_BANNED_NAMES = {"eval", "exec", "compile"}
# only these (safe, computation-only) modules may be imported by strategy code
ALLOWED_IMPORTS = {"numpy", "pandas", "math", "statistics"}


def _validate_ast(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise ValueError(f"import '{a.name}' is not allowed "
                                     f"(only {sorted(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise ValueError(f"import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"dunder attribute '{node.attr}' is not allowed")
        elif isinstance(node, ast.Name) and (node.id in _BANNED_NAMES
                                             or node.id.startswith("__")):
            raise ValueError(f"use of '{node.id}' is not allowed")
    if "generate_signals" not in code:
        raise ValueError("strategy must define a function `generate_signals(df)`")


def _safe_import(name, *args, **kwargs):
    if name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of '{name}' is not allowed in strategy code")
    return __import__(name, *args, **kwargs)


_SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                  for k in ("abs", "min", "max", "range", "len", "float", "int", "bool",
                            "round", "sum", "enumerate", "zip", "sorted", "list", "dict",
                            "tuple", "set", "print", "isinstance", "map", "filter")}
_SAFE_BUILTINS["__import__"] = _safe_import


def run_strategy_code(code: str, pdf: pd.DataFrame, timeout: float = 8.0):
    """Validate + execute the strategy.

    Returns (positions, overlays):
      positions : np.ndarray of target positions, len == nbars
      overlays  : {name: np.ndarray} for any NEW numeric column the strategy
                  assigned onto df (e.g. df['ema5'] = ...) -> plotted as a line.
    """
    _validate_ast(code)
    ns: dict = {"__builtins__": _SAFE_BUILTINS, "np": np, "pd": pd}
    work = pdf.copy()
    base = set(pdf.columns)
    out: dict = {}
    err: list = []

    def _work():
        try:
            exec(compile(code, "<strategy>", "exec"), ns)
            fn = ns.get("generate_signals")
            if not callable(fn):
                raise ValueError("`generate_signals` is not defined or not callable")
            out["pos"] = fn(work)   # strategy may mutate `work` (add indicator columns)
        except Exception as e:  # noqa: BLE001
            err.append(e)

    t = threading.Thread(target=_work, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"strategy execution exceeded {timeout}s")
    if err:
        raise err[0]
    pos = np.asarray(out.get("pos"), dtype=float).reshape(-1)
    if pos.shape[0] != len(pdf):
        raise ValueError(f"generate_signals returned {pos.shape[0]} values, expected {len(pdf)}")
    pos = np.clip(np.nan_to_num(pos, nan=0.0), -1.0, 1.0)

    overlays: dict = {}
    for c in work.columns:
        if c in base:
            continue
        try:
            arr = np.asarray(work[c], dtype=float).reshape(-1)
        except Exception:  # noqa: BLE001
            continue
        if arr.shape[0] == len(pdf):
            overlays[c] = arr
    return pos, overlays


# --------------------------------------------------------------- backtest -----
def _segments(pos: np.ndarray):
    """Yield (entry_idx, exit_idx, dir) for each contiguous nonzero-position run."""
    n = len(pos)
    i = 0
    while i < n:
        s = np.sign(pos[i])
        if s == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and np.sign(pos[j + 1]) == s:
            j += 1
        yield i, j, s
        i = j + 1


def backtest(bars: pl.DataFrame, pos: np.ndarray, cost_bps: float = 2.0,
             slippage_bps: float = 2.0, interval_sec: int = 300) -> dict:
    close = bars.get_column("close").to_numpy().astype(float)
    ts = bars.get_column("ts").to_numpy()
    n = len(close)
    if n < 3:
        return {"error": "not enough bars"}
    # bars-per-day, inferred from the data itself (robust to source interval quirks)
    day = ts.astype("datetime64[D]")
    ndays = max(1, len(np.unique(day)))
    bars_per_day = n / ndays
    intraday = bars_per_day > 1.5                    # many bars per day => intraday

    ret_fwd = np.zeros(n)
    ret_fwd[:-1] = close[1:] / close[:-1] - 1.0
    # Intraday strategies are flat overnight, so drop P&L across the session gap.
    # For DAILY+ bars every bar is a new day and close-to-close IS the return
    # (the position is held overnight) — zeroing it would erase all returns.
    if intraday:
        boundary = day[1:] != day[:-1]
        ret_fwd[:-1][boundary] = 0.0
    fee = (cost_bps + slippage_bps) / 1e4
    prev = np.concatenate([[0.0], pos[:-1]])
    trade_amt = np.abs(pos - prev)                  # position change each bar
    tc = trade_amt * fee
    step = pos * ret_fwd - tc                        # per-bar net return
    step[-1] -= abs(pos[-1]) * fee                   # close-out cost at the end

    equity = np.cumprod(1.0 + step)
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0

    # annualization from the inferred bars-per-day (market-agnostic)
    ann = bars_per_day * 252
    # Annualizing the TERMINAL return is only meaningful over a real window:
    # geometrically extrapolating a short, high-return sample to a year explodes
    # (e.g. 8x over 27 days -> tens of billions of %). Suppress it below ~1 quarter.
    MIN_ANN_DAYS = 63
    downside = step[step < 0]
    dstd = np.sqrt(np.mean(downside ** 2)) if len(downside) else 0.0
    sortino = float(step.mean() / dstd * np.sqrt(ann)) if dstd > 0 else float("nan")
    sstd = step.std(ddof=1) if n > 2 else 0.0
    sharpe = float(step.mean() / sstd * np.sqrt(ann)) if sstd > 0 else float("nan")

    trades = []
    for a, b, d in _segments(pos):
        seg_ret = float(np.prod(1.0 + step[a:b + 1]) - 1.0)
        trades.append({
            "entry_t0": int(pd.Timestamp(ts[a]).timestamp()),
            "exit_t0": int(pd.Timestamp(ts[min(b + 1, n - 1)]).timestamp()),
            "entry_price": round(float(close[a]), 2),
            "exit_price": round(float(close[min(b + 1, n - 1)]), 2),
            "dir": int(d), "ret": seg_ret,
        })
    tr_ret = np.array([t["ret"] for t in trades]) if trades else np.array([])
    wins = tr_ret[tr_ret > 0]
    gross_w = tr_ret[tr_ret > 0].sum()
    gross_l = -tr_ret[tr_ret < 0].sum()

    # downsample equity for transport
    stepd = max(1, n // 1500)
    eq = [{"t0": int(pd.Timestamp(ts[i]).timestamp()), "eq": round(float(equity[i]), 5)}
          for i in range(0, n, stepd)]

    return {
        "metrics": {
            "total_return": float(equity[-1] - 1.0),
            "ann_return": (float(equity[-1] ** (252.0 / ndays) - 1.0)
                           if (equity[-1] > 0 and ndays >= MIN_ANN_DAYS) else float("nan")),
            "trading_days": int(ndays),
            "sortino": sortino, "sharpe": sharpe,
            "max_drawdown": float(dd.min()),
            "win_rate": float(len(wins) / len(tr_ret)) if len(tr_ret) else 0.0,
            "profit_factor": float(gross_w / gross_l) if gross_l > 0 else float("inf"),
            "n_trades": int(len(trades)),
            "exposure": float(np.mean(np.abs(pos) > 0)),
            "avg_trade": float(tr_ret.mean()) if len(tr_ret) else 0.0,
            "n_bars": int(n),
        },
        "equity": eq,
        "trades": trades,
    }


def markers_from_positions(bars: pl.DataFrame, pos: np.ndarray) -> list[dict]:
    """Entry/exit markers aligned to bar timestamps for chart overlay."""
    close = bars.get_column("close").to_numpy().astype(float)
    ts = bars.get_column("ts").to_numpy()
    n = len(close)
    out = []
    for a, b, d in _segments(pos):
        out.append({"t0": int(pd.Timestamp(ts[a]).timestamp()), "price": round(float(close[a]), 2),
                    "type": "long_entry" if d > 0 else "short_entry"})
        ex = min(b + 1, n - 1)
        out.append({"t0": int(pd.Timestamp(ts[ex]).timestamp()), "price": round(float(close[ex]), 2),
                    "type": "exit"})
    return out


# ------------------------------------------------------ convenience wrappers ---
def signals_for_view(symbol: str, interval_sec: int, code: str,
                     start: str | None = None, end: str | None = None,
                     source_id: str | None = None) -> dict:
    bars = build_bar_series(symbol, interval_sec, start=start, end=end, source_id=source_id)
    if bars.height == 0:
        return {"markers": [], "overlays": [], "error": "no bars"}
    pdf = to_pandas(bars)
    pos, overlays = run_strategy_code(code, pdf)
    t0s = [int(pd.Timestamp(t).timestamp()) for t in bars.get_column("ts").to_numpy()]
    ov_out = []
    for name, vals in overlays.items():
        pts = [{"t0": t0s[i], "v": round(float(vals[i]), 4)}
               for i in range(len(t0s)) if np.isfinite(vals[i])]
        if pts:
            ov_out.append({"name": name, "points": pts})
    return _json_safe({"markers": markers_from_positions(bars, pos), "overlays": ov_out,
                       "n_signals": int(np.sum(np.abs(np.diff(np.concatenate([[0], pos]))) > 0))})


def backtest_strategy(symbol: str, code: str, interval_sec: int,
                      start: str | None, end: str | None,
                      cost_bps: float = 2.0, slippage_bps: float = 2.0,
                      source_id: str | None = None) -> dict:
    bars = build_bar_series(symbol, interval_sec, start=start, end=end, source_id=source_id)
    if bars.height < 3:
        return {"error": "not enough data for backtest"}
    pdf = to_pandas(bars)
    pos, _ = run_strategy_code(code, pdf)
    res = backtest(bars, pos, cost_bps, slippage_bps, interval_sec)
    res["date_range"] = [start, end]
    res["symbol"] = symbol
    return _json_safe(res)
