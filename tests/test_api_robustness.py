"""Backend robustness tests for the footprint-charting API.

Goal: every endpoint and core function degrades to a clean JSON ``{"error": ...}``
on bad input — never a bare HTTP 500 / stack trace, and never NaN/Inf in the
JSON payload (Starlette's JSONResponse uses allow_nan=False, so NaN/Inf -> 500).

Tests drive the FastAPI app through ``fastapi.testclient.TestClient`` (which does
NOT bind a port), plus direct calls into the aggregation / sandbox functions.
"""
from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

from nifty_gamma.footprint.server import app
from nifty_gamma.footprint.aggregate import (
    available_dates, build_candles, build_footprint, clamp_interval, list_symbols,
)
from nifty_gamma.footprint import strategy_runtime as sr

client = TestClient(app)


# ----------------------------------------------------------------- fixtures ---
@pytest.fixture(scope="module")
def sym_date():
    """A real (symbol, date) from the active tick source, or skip if no data."""
    syms = list_symbols(None, "", 1)
    if not syms:
        pytest.skip("no symbols available in the active data source")
    sym = syms[0]["id"]
    dates = available_dates(sym)
    if not dates:
        pytest.skip("no dates available for the first symbol")
    return sym, dates[0]


def _no_nan(obj) -> bool:
    """Recursively assert there is no NaN/Inf float anywhere in a JSON-able obj."""
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(_no_nan(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_no_nan(v) for v in obj)
    return True


# --------------------------------------------------------- helper functions ---
def test_clamp_interval_bounds():
    assert clamp_interval(-5) == 1
    assert clamp_interval(0) == 1
    assert clamp_interval(60) == 60
    assert clamp_interval(604_800) == 604_800      # 1 week is supported (UI offers 1W)
    assert clamp_interval(10 ** 12) == 604_800     # clamped to the 1-week ceiling
    assert clamp_interval("not-an-int") == 60      # falls back to a sane default


# ----------------------------------------------------- build_footprint() ------
def test_footprint_happy_path_no_nan(sym_date):
    sym, date = sym_date
    out = build_footprint(sym, date, interval_sec=60, source_id=None)
    assert out.get("error") is None
    assert out["bars"], "expected at least one bar for a real symbol/date"
    assert _no_nan(out)
    # must round-trip through strict JSON (allow_nan=False) without raising
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("sym", ["", "   ", "NO_SUCH_SYMBOL_XYZ"])
def test_footprint_bad_symbol(sym, sym_date):
    _, date = sym_date
    out = build_footprint(sym, date, source_id=None)
    assert out["bars"] == []
    assert out.get("error")


@pytest.mark.parametrize("date", ["", "not-a-date", "2024-13-99", "12/05/2024"])
def test_footprint_bad_date(date, sym_date):
    sym, _ = sym_date
    out = build_footprint(sym, date, source_id=None)
    assert out["bars"] == [] and out.get("error")


def test_footprint_no_data_for_future_date(sym_date):
    sym, _ = sym_date
    out = build_footprint(sym, "2099-01-01", source_id=None)
    assert out["bars"] == [] and out.get("error")


@pytest.mark.parametrize("interval", [-5, 0, 10 ** 12])
def test_footprint_extreme_interval_no_crash(interval, sym_date):
    sym, date = sym_date
    out = build_footprint(sym, date, interval_sec=interval, source_id=None)
    assert _no_nan(out)
    json.dumps(out, allow_nan=False)


def test_footprint_negative_box(sym_date):
    sym, date = sym_date
    out = build_footprint(sym, date, box=-3.0, source_id=None)
    assert out.get("error") is None and out["box"] >= 0.05


# ------------------------------------------------------- build_candles() ------
def test_candles_happy_path_no_nan(sym_date):
    sym, date = sym_date
    out = build_candles(sym, interval_sec=300, start=date, end=date, source_id=None)
    assert out.get("error") is None
    assert _no_nan(out)
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("interval", [-5, 0, 10 ** 12])
def test_candles_extreme_interval_no_crash(interval, sym_date):
    sym, date = sym_date
    out = build_candles(sym, interval_sec=interval, start=date, end=date, source_id=None)
    assert _no_nan(out)


def test_candles_bad_inputs(sym_date):
    sym, _ = sym_date
    assert build_candles("", source_id=None).get("error")
    assert build_candles(sym, start="garbage", source_id=None).get("error")
    # start after end -> empty, not a crash
    out = build_candles(sym, start="2099-01-01", end="2000-01-01", source_id=None)
    assert out["bars"] == [] and out.get("error")


# ------------------------------------------------------ HTTP endpoints --------
def test_http_sources_ok():
    r = client.get("/api/sources")
    assert r.status_code == 200
    assert "sources" in r.json()


def test_http_symbols_ok_and_bad_source():
    assert client.get("/api/symbols").status_code == 200
    r = client.get("/api/symbols", params={"source": "does_not_exist"})
    assert r.status_code == 400 and "error" in r.json()


def test_http_dates_bad_source():
    r = client.get("/api/dates", params={"symbol": "X", "source": "does_not_exist"})
    assert r.status_code == 400 and "error" in r.json()


def test_http_footprint_unknown_source_is_clean_400(sym_date):
    sym, date = sym_date
    r = client.get("/api/footprint",
                   params={"symbol": sym, "date": date, "source": "does_not_exist"})
    assert r.status_code == 400 and r.json().get("error")


@pytest.mark.parametrize("params", [
    {"symbol": "", "date": "2024-12-05"},
    {"symbol": "X", "date": "garbage"},
    {"symbol": "X", "date": "2024-12-05", "interval": -5},
    {"symbol": "X", "date": "2099-01-01"},
])
def test_http_footprint_bad_inputs_never_500(params):
    r = client.get("/api/footprint", params=params)
    assert r.status_code in (200, 400)        # never a bare 500
    body = r.json()
    if r.status_code == 200:
        assert _no_nan(body)


def test_http_candles_bad_inputs_never_500():
    for params in ({"symbol": ""}, {"symbol": "X", "interval": -5},
                   {"symbol": "X", "start": "garbage"}):
        r = client.get("/api/candles", params=params)
        assert r.status_code in (200, 400)
        if r.status_code == 200:
            assert _no_nan(r.json())


def test_http_footprint_happy_path(sym_date):
    sym, date = sym_date
    r = client.get("/api/footprint", params={"symbol": sym, "date": date})
    assert r.status_code == 200
    assert _no_nan(r.json())


# ------------------------------------------- strategy sandbox (security) ------
GOOD_CODE = (
    "def generate_signals(df):\n"
    "    return (df['close'] > df['vwap']).astype(float).fillna(0).values\n"
)

# each of these must be rejected (AST validate or runtime NameError) — never run
SANDBOX_ATTACKS = [
    "def generate_signals(df):\n    import os\n    return df['close'].values\n",
    "import sys\ndef generate_signals(df):\n    return df['close'].values\n",
    "def generate_signals(df):\n    open('/etc/passwd')\n    return df['close'].values\n",
    "def generate_signals(df):\n    eval('1+1')\n    return df['close'].values\n",
    "def generate_signals(df):\n    exec('x=1')\n    return df['close'].values\n",
    "def generate_signals(df):\n    __import__('os').system('echo hi')\n    return df['close'].values\n",
    "def generate_signals(df):\n    ().__class__.__bases__\n    return df['close'].values\n",
    "def generate_signals(df):\n    getattr(df, '__class__')\n    return df['close'].values\n",
]


@pytest.mark.parametrize("code", SANDBOX_ATTACKS)
def test_sandbox_blocks_escape_vectors(code):
    import pandas as pd
    pdf = pd.DataFrame({"close": [1.0, 2.0, 3.0], "vwap": [1.0, 1.0, 1.0]})
    with pytest.raises(Exception):           # ValueError (validate) or NameError (runtime)
        sr.run_strategy_code(code, pdf, timeout=4.0)


def test_sandbox_requires_generate_signals():
    import pandas as pd
    with pytest.raises(ValueError):
        sr.run_strategy_code("x = 1\n", pd.DataFrame({"close": [1.0]}))


def test_sandbox_allows_safe_math_import():
    import pandas as pd
    code = ("import math\n"
            "def generate_signals(df):\n"
            "    return [math.copysign(1, x) for x in df['close']]\n")
    pdf = pd.DataFrame({"close": [1.0, -2.0, 3.0]})
    pos, _ = sr.run_strategy_code(code, pdf, timeout=4.0)
    assert len(pos) == 3


# ------------------------------------------ signals / backtest robustness -----
def test_signals_and_backtest_happy_path_no_nan(sym_date):
    sym, date = sym_date
    sig = sr.signals_for_view(sym, 60, GOOD_CODE, start=date, end=date, source_id=None)
    assert _no_nan(sig)
    json.dumps(sig, allow_nan=False)
    bt = sr.backtest_strategy(sym, GOOD_CODE, 60, date, date, source_id=None)
    assert _no_nan(bt)
    json.dumps(bt, allow_nan=False)


def test_signals_nan_overlay_is_sanitized(sym_date):
    sym, date = sym_date
    nan_code = (
        "def generate_signals(df):\n"
        "    df['boom'] = df['close'] * float('nan')\n"
        "    return df['close'].values * 0\n"
    )
    sig = sr.signals_for_view(sym, 60, nan_code, start=date, end=date, source_id=None)
    assert _no_nan(sig)
    json.dumps(sig, allow_nan=False)


def test_backtest_not_enough_data():
    out = sr.backtest_strategy("", GOOD_CODE, 60, None, None, source_id=None)
    assert out.get("error")


def test_http_strategy_signals_bad_code_is_clean_400(sym_date):
    sym, date = sym_date
    r = client.post("/api/strategy/signals", json={
        "symbol": sym, "code": "import os\ndef generate_signals(df):\n    return []\n",
        "interval": 60, "date": date})
    assert r.status_code == 400 and r.json().get("error")


def test_http_strategy_backtest_happy_path(sym_date):
    sym, date = sym_date
    r = client.post("/api/strategy/backtest", json={
        "symbol": sym, "code": GOOD_CODE, "interval": 60, "start": date, "end": date})
    assert r.status_code == 200
    assert _no_nan(r.json())


# ---------------------------------------------------------- llm status --------
def test_http_llm_status_ok():
    r = client.get("/api/llm/status")
    assert r.status_code == 200
    body = r.json()
    assert "configured" in body and "examples" in body
