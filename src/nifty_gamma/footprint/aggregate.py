"""Footprint + candle aggregation, routed through pluggable data sources.

Footprint (order-flow) needs a TICK source: each trade is classified buy/sell by
the tick rule, then split into Bid×Ask cells per price box / time bar (+ delta,
POC, value area, cumulative delta, volume profile). Candles work for ANY source
(tick → aggregated to OHLCV; bar → used directly).
"""
from __future__ import annotations

import datetime as dt
import math

import polars as pl

from nifty_gamma.footprint.datasources import default_source_id, get_source, list_sources  # noqa: F401

TICK = 0.05
_NICE = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 500, 1000]

# bar interval is clamped to a sane window: >=1s (polars cannot truncate to a
# non-positive duration) and <=1 week (the coarsest interval the UI offers).
MIN_INTERVAL = 1
MAX_INTERVAL = 604_800   # 1 week


def clamp_interval(interval_sec: int) -> int:
    """Coerce an arbitrary interval into the supported [1s, 1w] range."""
    try:
        v = int(interval_sec)
    except (TypeError, ValueError):
        return 60
    return max(MIN_INTERVAL, min(v, MAX_INTERVAL))


def _valid_date(s: str | None) -> bool:
    """True if `s` is empty/None or a YYYY-MM-DD date the sources can parse."""
    if not s:
        return True
    try:
        dt.date.fromisoformat(s)
        return True
    except (ValueError, TypeError):
        return False


def _json_safe(obj):
    """Replace NaN/Inf floats with None so Starlette (allow_nan=False) can serialize."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def nice_box(raw: float) -> float:
    for c in _NICE:
        if c >= raw:
            return c
    return _NICE[-1]


# ----------------------------------------------- symbol / date discovery ------
def list_symbols(source_id: str | None = None, q: str = "", limit: int = 5000) -> list[dict]:
    src = get_source(source_id)
    syms = src.list_symbols(q, limit)
    for s in syms:
        s.setdefault("capability", src.capability)
    return syms


def available_dates(symbol: str, source_id: str | None = None) -> list[str]:
    return get_source(source_id).available_dates(symbol)


# ------------------------------------------------------- tick classification --
def _classify(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.with_columns(_d=pl.col("price").diff().sign())
        .with_columns(_s=pl.when(pl.col("_d") == 0).then(None).otherwise(pl.col("_d")))
        .with_columns(side=pl.col("_s").fill_null(strategy="forward").fill_null(1.0))
        .with_columns(
            buy=pl.when(pl.col("side") > 0).then(pl.col("volume")).otherwise(0),
            sell=pl.when(pl.col("side") < 0).then(pl.col("volume")).otherwise(0))
        .drop("_d", "_s"))


def _value_area(levels, totals, poc_i, bar_vol, frac=0.70):
    n = len(levels)
    lo = hi = poc_i
    va = totals[poc_i]
    target = frac * bar_vol
    while va < target and (lo > 0 or hi < n - 1):
        above = totals[hi + 1] if hi < n - 1 else -1.0
        below = totals[lo - 1] if lo > 0 else -1.0
        if above >= below:
            hi += 1; va += totals[hi]
        else:
            lo -= 1; va += totals[lo]
    return levels[lo], levels[hi]


# --------------------------------------------------------------- footprint ----
def build_footprint(symbol: str, date: str, interval_sec: int = 60,
                    box: float = 0.0, source_id: str | None = None) -> dict:
    symbol = (symbol or "").strip()
    if not symbol:
        return {"symbol": symbol, "date": date, "bars": [], "error": "symbol is required"}
    if not (date or "").strip() or not _valid_date(date):
        return {"symbol": symbol, "date": date, "bars": [],
                "error": f"invalid date {date!r} (expected YYYY-MM-DD)"}
    interval_sec = clamp_interval(interval_sec)
    src = get_source(source_id)
    if src.capability != "tick":
        return {"symbol": symbol, "date": date, "bars": [],
                "error": "footprint requires a tick (order-flow) data source; "
                         "use the Candlestick chart for this source."}
    ticks = src.load_ticks(symbol, date, date)
    if ticks.height == 0:
        return {"symbol": symbol, "date": date, "bars": [], "error": "no data for date"}

    pmin = float(ticks.get_column("price").min())
    pmax = float(ticks.get_column("price").max())
    if box <= 0:
        box = nice_box(max(pmax - pmin, TICK) / 40.0)
    box = max(box, TICK)
    has_oi = "oi" in ticks.columns

    day = _classify(ticks.sort("ts")).with_columns(
        bar=pl.col("ts").dt.truncate(f"{interval_sec}s"),
        level=((pl.col("price") / box).round() * box).round(2))

    cells = (day.group_by(["bar", "level"])
             .agg(bid=pl.col("sell").sum(), ask=pl.col("buy").sum())
             .with_columns(total=(pl.col("bid") + pl.col("ask"))).sort(["bar", "level"]))
    agg = [pl.col("price").first().alias("open"), pl.col("price").max().alias("high"),
           pl.col("price").min().alias("low"), pl.col("price").last().alias("close"),
           pl.col("volume").sum().alias("volume"), pl.col("buy").sum().alias("buy"),
           pl.col("sell").sum().alias("sell"),
           (pl.col("price") * pl.col("volume")).sum().alias("pv"),
           (pl.col("side") > 0).sum().alias("buy_tr"), (pl.col("side") < 0).sum().alias("sell_tr"),
           pl.len().alias("n")]
    if has_oi:
        agg.append(pl.col("oi").last().alias("oi"))
    bars_df = day.group_by("bar").agg(agg).sort("bar")

    cell_map: dict = {}
    for r in cells.iter_rows(named=True):
        cell_map.setdefault(r["bar"], []).append(r)

    out_bars = []
    cum_delta = 0.0
    for r in bars_df.iter_rows(named=True):
        bar = r["bar"]
        clist = sorted(cell_map.get(bar, []), key=lambda x: x["level"])
        levels = [c["level"] for c in clist]
        totals = [float(c["total"]) for c in clist]
        bar_vol = float(r["buy"] + r["sell"])
        delta = float(r["buy"] - r["sell"])
        cum_delta += delta
        poc = va_lo = va_hi = None
        if levels:
            poc_i = max(range(len(levels)), key=lambda i: totals[i])
            poc = levels[poc_i]
            va_lo, va_hi = _value_area(levels, totals, poc_i, bar_vol)
        out_bars.append({
            "t0": int(bar.timestamp()), "t": bar.strftime("%H:%M"),
            "open": round(float(r["open"]), 2), "high": round(float(r["high"]), 2),
            "low": round(float(r["low"]), 2), "close": round(float(r["close"]), 2),
            "volume": bar_vol, "delta": delta, "cum_delta": cum_delta,
            "buy_vol": float(r["buy"]), "sell_vol": float(r["sell"]),
            "vwap": round(float(r["pv"]) / bar_vol, 2) if bar_vol else None,
            "oi": int(r["oi"]) if (has_oi and r.get("oi") is not None) else None,
            "buy_trades": int(r["buy_tr"]), "sell_trades": int(r["sell_tr"]),
            "poc": poc, "va_low": va_lo, "va_high": va_hi, "n_ticks": int(r["n"]),
            "cells": [{"p": c["level"], "bid": int(c["bid"]), "ask": int(c["ask"])}
                      for c in sorted(clist, key=lambda x: -x["level"])]})

    prof = (day.group_by("level").agg(bid=pl.col("sell").sum(), ask=pl.col("buy").sum())
            .sort("level", descending=True))
    profile = [{"p": r["level"], "bid": int(r["bid"]), "ask": int(r["ask"])}
               for r in prof.iter_rows(named=True)]
    sess_vol = float(day.get_column("volume").sum())
    sess_pv = float((day.get_column("price") * day.get_column("volume")).sum())
    return _json_safe({
        "symbol": symbol, "date": date, "interval_sec": interval_sec, "box": box, "tick": TICK,
        "chart_type": "footprint", "has_orderflow": True,
        "price_min": pmin, "price_max": pmax,
        "session_delta": float(day.get_column("buy").sum() - day.get_column("sell").sum()),
        "session_volume": sess_vol,
        "session_buy_vol": float(day.get_column("buy").sum()),
        "session_sell_vol": float(day.get_column("sell").sum()),
        "session_vwap": round(sess_pv / sess_vol, 2) if sess_vol else None,
        "session_buy_trades": int((day.get_column("side") > 0).sum()),
        "session_sell_trades": int((day.get_column("side") < 0).sum()),
        "bars": out_bars, "profile": profile})


# ----------------------------------------------------------------- candles ----
def _ticks_to_ohlcv(ticks: pl.DataFrame, interval_sec: int) -> pl.DataFrame:
    return (
        _classify(ticks.sort("ts")).with_columns(bar=pl.col("ts").dt.truncate(f"{interval_sec}s"))
        .group_by("bar").agg(
            open=pl.col("price").first(), high=pl.col("price").max(),
            low=pl.col("price").min(), close=pl.col("price").last(),
            volume=pl.col("volume").sum(),
            delta=(pl.col("buy").sum() - pl.col("sell").sum()))
        .sort("bar").rename({"bar": "ts"}))


def build_candles(symbol: str, interval_sec: int = 300, start: str | None = None,
                  end: str | None = None, source_id: str | None = None,
                  max_bars: int = 6000) -> dict:
    symbol = (symbol or "").strip()
    if not symbol:
        return {"symbol": symbol, "bars": [], "error": "symbol is required"}
    for label, d in (("start", start), ("end", end)):
        if not _valid_date(d):
            return {"symbol": symbol, "bars": [],
                    "error": f"invalid {label} date {d!r} (expected YYYY-MM-DD)"}
    interval_sec = clamp_interval(interval_sec)
    src = get_source(source_id)
    if src.capability == "tick":
        ticks = src.load_ticks(symbol, start, end)
        if ticks.height == 0:
            return {"symbol": symbol, "bars": [], "error": "no data"}
        bars = _ticks_to_ohlcv(ticks, interval_sec)
    else:
        bars = src.load_bars(symbol, interval_sec, start, end)
        if bars.height == 0:
            return {"symbol": symbol, "bars": [], "error": "no data (check ticker/range)"}
        bars = bars.with_columns(delta=pl.lit(None, dtype=pl.Float64))
    if bars.height > max_bars:
        bars = bars.tail(max_bars)

    rows = []
    for r in bars.iter_rows(named=True):
        ts = r["ts"]
        rows.append({
            "t0": int(ts.timestamp()), "t": ts.strftime("%H:%M"),
            "date": ts.strftime("%Y-%m-%d"),
            "open": round(float(r["open"]), 4), "high": round(float(r["high"]), 4),
            "low": round(float(r["low"]), 4), "close": round(float(r["close"]), 4),
            "volume": float(r["volume"]) if r["volume"] is not None else 0.0,
            "delta": (None if r.get("delta") is None else float(r["delta"]))})
    prices = bars.select(pl.col("low").min().alias("lo"), pl.col("high").max().alias("hi")).row(0)
    pmin, pmax = float(prices[0]), float(prices[1])
    # a price-scale unit so the frontend's price<->pixel transform works for candles too
    rng = max(pmax - pmin, 1e-6)
    box = nice_box(rng / 300.0) if rng > 0.5 else max(rng / 300.0, 1e-4)
    return _json_safe({
        "symbol": symbol, "interval_sec": interval_sec, "chart_type": "candle",
        "has_orderflow": src.capability == "tick", "box": box,
        "price_min": pmin, "price_max": pmax,
        "n_bars": len(rows), "bars": rows})
