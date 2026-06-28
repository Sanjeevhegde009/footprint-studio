"""FastAPI server for the footprint chart.

Routes
  GET /api/symbols                      -> list of contracts in the data files
  GET /api/dates?symbol=ID              -> trading dates available for a symbol
  GET /api/footprint?symbol&date&interval&box -> footprint bars JSON
  GET /                                 -> static charting frontend
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from nifty_gamma.footprint import llm
from nifty_gamma.footprint.aggregate import (
    available_dates, build_candles, build_footprint, list_symbols,
)
from nifty_gamma.footprint.datasources import default_source_id, list_sources
from nifty_gamma.footprint import strategy_runtime as sr

app = FastAPI(title="NIFTY Footprint Chart")
STATIC = Path(__file__).parent / "static"


@app.middleware("http")
async def no_cache(request, call_next):
    """Never let the browser cache the frontend assets (so edits show up on reload)."""
    resp = await call_next(request)
    if not request.url.path.startswith("/api"):
        resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp


@app.get("/api/sources")
def api_sources():
    try:
        return {"sources": list_sources(), "active": default_source_id()}
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)}, status_code=400)


@app.get("/api/symbols")
def api_symbols(q: str = "", limit: int = 5000, source: str = ""):
    try:
        limit = max(1, min(int(limit), 50000))
        syms = list_symbols(source or None, q, limit)
        return {"count": len(syms), "symbols": syms[:limit]}
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)}, status_code=400)


@app.get("/api/dates")
def api_dates(symbol: str, source: str = ""):
    try:
        return {"symbol": symbol, "dates": available_dates(symbol, source or None)}
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)}, status_code=400)


@app.get("/api/footprint")
def api_footprint(symbol: str, date: str,
                  interval: int = Query(60, description="bar interval in seconds"),
                  box: float = Query(0.0, description="price box size; 0 = auto"),
                  source: str = ""):
    try:
        return JSONResponse(build_footprint(symbol, date, interval_sec=interval, box=box,
                                            source_id=source or None))
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)}, status_code=400)


@app.get("/api/candles")
def api_candles(symbol: str, interval: int = 300, start: str = "", end: str = "",
                source: str = ""):
    try:
        return JSONResponse(build_candles(symbol, interval_sec=interval,
                                          start=start or None, end=end or None,
                                          source_id=source or None))
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)}, status_code=400)


# ----------------------------- strategy / LLM --------------------------------
class GenReq(BaseModel):
    prompt: str
    symbol: str = ""
    context: str = ""
    source: str = ""


class CodeReq(BaseModel):
    symbol: str
    code: str
    interval: int = 300
    date: str = ""          # for chart-overlay signals (single date)
    start: str = ""         # for backtest (date range; empty = all)
    end: str = ""
    cost_bps: float = 2.0
    slippage_bps: float = 2.0
    source: str = ""


@app.get("/api/llm/status")
def api_llm_status():
    return llm.status()


@app.post("/api/llm/strategy")
def api_llm_strategy(req: GenReq):
    try:
        from nifty_gamma.footprint.datasources import get_source
        cap = get_source(req.source or None).capability
        if cap == "tick":
            cols = "open, high, low, close, volume, buy_vol, sell_vol, delta, cum_delta, vwap, oi"
        else:
            cols = ("open, high, low, close, volume, vwap (buy_vol/sell_vol/delta/"
                    "cum_delta are 0 and oi is null — this source has NO order flow, "
                    "use price/volume only)")
        ctx = (req.context + " " if req.context else "") + \
            f"instrument={req.symbol or 'n/a'}; available df columns: {cols}"
        return llm.generate_strategy(req.prompt, ctx)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)}, status_code=400)


@app.get("/api/strategy/example")
def api_strategy_example(id: str):
    ex = llm.EXAMPLES.get(id)
    if not ex:
        return JSONResponse({"error": "unknown example"}, status_code=404)
    return {**ex, "id": id, "provider": "builtin"}


@app.post("/api/strategy/signals")
def api_strategy_signals(req: CodeReq):
    try:
        # footprint -> single day (req.date); candle -> range (req.start..req.end)
        start = req.date or req.start or None
        end = req.date or req.end or None
        return sr.signals_for_view(req.symbol, req.interval, req.code,
                                   start=start, end=end, source_id=req.source or None)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/strategy/backtest")
def api_strategy_backtest(req: CodeReq):
    try:
        return sr.backtest_strategy(
            req.symbol, req.code, req.interval,
            req.start or None, req.end or None, req.cost_bps, req.slippage_bps,
            source_id=req.source or None)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)}, status_code=400)


# static frontend (mounted last so /api/* wins)
app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")
