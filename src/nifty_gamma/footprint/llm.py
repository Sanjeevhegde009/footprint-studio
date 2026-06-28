"""Provider-agnostic LLM client for strategy generation.

Reads keys from the environment (loaded from .env by config). Prefers Anthropic
(Claude) if ANTHROPIC_API_KEY is set, otherwise OpenAI. Returns a strategy as
{name, description, code} where `code` defines generate_signals(df). Ships a few
built-in example strategies so the pipeline works even before a key is added.
"""
from __future__ import annotations

import json
import os
import re

import nifty_gamma.config  # noqa: F401  (ensures .env is loaded)

SYSTEM_PROMPT = """You are a quantitative trading strategist for an order-flow \
(footprint) charting app. Generate a trading strategy as Python code.

The user trades ONE instrument (a NIFTY option contract or index) bar by bar. You
are given a pandas DataFrame `df`, one row per time bar (chronological), columns:
  open, high, low, close  - bar OHLC of the traded price
  volume                  - total contracts traded in the bar
  buy_vol, sell_vol       - volume classified buy vs sell by the tick rule
  delta                   - buy_vol - sell_vol for the bar
  cum_delta               - cumulative delta over the series
  vwap                    - volume-weighted average price of the bar
  oi                      - open interest at bar close

Write a function `generate_signals(df)` returning an array-like of TARGET
positions, one value per row: +1 long, 0 flat, -1 short.

Rules:
- Use ONLY current/past bar information (NO lookahead; do not use future rows).
- `np` (numpy) and `pd` (pandas) are PRELOADED — just use them. You may also
  `import math` if needed. Do NOT import anything else (no os, ta, talib, sklearn,
  requests, etc.) and no file/network/eval access.
- Compute indicators yourself with pandas, e.g. EMA = df['close'].ewm(span=n).mean();
  SMA/rolling = series.rolling(n).mean(); RSI = derive from .diff() and rolling means.
  There are no external indicator libraries.
- Vectorize; handle NaN (e.g. .fillna(0)). Return an array/Series of length == len(df).
- To PLOT an indicator on the chart, assign it as a new column on df inside the
  function, e.g. `df['ema5'] = df['close'].ewm(span=5).mean()`. Any new numeric
  column you add is drawn as a price-overlay line. Still return the positions.
- Keep it concise and readable.

Respond with ONLY a JSON object, no prose, no markdown fences:
{"name": "<short name>", "description": "<1-3 sentence plain-English explanation>",
 "code": "<the full generate_signals function as a string>"}"""

EXAMPLES = {
    "cvd_momentum": {
        "name": "CVD Momentum",
        "description": "Go long when cumulative delta (order-flow) is rising over the "
                       "last few bars and price is above VWAP; short the mirror image.",
        "code": (
            "def generate_signals(df):\n"
            "    cd = df['cum_delta']\n"
            "    slope = cd.diff().rolling(3).mean()\n"
            "    above = df['close'] > df['vwap']\n"
            "    long = (slope > 0) & above\n"
            "    short = (slope < 0) & (~above)\n"
            "    pos = long.astype(float) - short.astype(float)\n"
            "    return pos.fillna(0).values\n"
        ),
    },
    "delta_reversal": {
        "name": "Delta Exhaustion Reversal",
        "description": "Fade extreme bar delta: when a bar prints an unusually large "
                       "positive delta (buying climax) go short, and vice versa.",
        "code": (
            "def generate_signals(df):\n"
            "    d = df['delta']\n"
            "    z = (d - d.rolling(20).mean()) / (d.rolling(20).std() + 1e-9)\n"
            "    pos = np.where(z > 1.5, -1.0, np.where(z < -1.5, 1.0, 0.0))\n"
            "    return pd.Series(pos, index=df.index).fillna(0).values\n"
        ),
    },
    "vwap_trend": {
        "name": "VWAP Trend + Delta Confirm",
        "description": "Long while price holds above VWAP with net positive bar delta; "
                       "flat otherwise. A simple trend-follow with order-flow confirmation.",
        "code": (
            "def generate_signals(df):\n"
            "    long = (df['close'] > df['vwap']) & (df['delta'] > 0)\n"
            "    return long.astype(float).fillna(0).values\n"
        ),
    },
}


def list_examples() -> list[dict]:
    return [{"id": k, "name": v["name"], "description": v["description"]} for k, v in EXAMPLES.items()]


def _provider():
    if os.getenv("ANTHROPIC_API_KEY"):
        return ("anthropic", os.getenv("ANTHROPIC_API_KEY"),
                os.getenv("LLM_MODEL", "claude-sonnet-4-6"))
    if os.getenv("OPENAI_API_KEY"):
        return ("openai", os.getenv("OPENAI_API_KEY"),
                os.getenv("OPENAI_MODEL", "gpt-4.1"))
    return (None, None, None)


def status() -> dict:
    prov, _, model = _provider()
    return {"configured": prov is not None, "provider": prov, "model": model,
            "examples": list_examples()}


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def generate_strategy(prompt: str, context: str = "") -> dict:
    prov, key, model = _provider()
    user_msg = (prompt if not context else f"{prompt}\n\nContext: {context}")
    if prov is None:
        raise RuntimeError(
            "No LLM API key configured. Add ANTHROPIC_API_KEY (or OPENAI_API_KEY) "
            "to the .env file, or use a built-in example strategy.")

    if prov == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model=model, max_tokens=1500, system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    else:
        import openai
        client = openai.OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model=model, temperature=0.3,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": user_msg}],
        )
        raw = resp.choices[0].message.content

    data = _extract_json(raw)
    if "code" not in data:
        raise ValueError("LLM response missing 'code'")
    data.setdefault("name", "AI Strategy")
    data.setdefault("description", "")
    data["provider"] = prov
    data["model"] = model
    return data
