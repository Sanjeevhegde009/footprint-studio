"""Stage 5 — event-driven backtester for long 0-DTE option trades.

The engine is deliberately decoupled from the model: it consumes a table of
ENTRY TRIGGERS ``[expiry, ts, strike, right, pred_duration]`` and simulates each
as a long option position. Entry is at the NEXT tradable bar after the trigger
minute (no same-bar look-ahead). One position at a time per expiry-day.

Exit policy is evaluated each minute after entry, in priority order:
  1. forced-flat at/after 15:25 (avoids settlement/exercise),
  2. hard stop (premium down ``stop_frac`` from entry),
  3. take-profit (optional),
  4. trailing stop (give back ``trail_frac`` of peak premium),
  5. predicted-duration timeout / max-hold cap,
  6. CVD-flip (signed volume against us ``cvd_flip_bars`` bars),
  7. OI-unwind (oi_delta<0 ``oi_flip_bars`` bars).

P&L is on actual option fills; the synthetic spot is never used for pricing.
Per-trade return = net P&L / premium deployed (defined-risk long).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import polars as pl

from nifty_gamma.backtest.execution import CostModel
from nifty_gamma.config import Settings, load_settings


@dataclass
class ExitCfg:
    use_pred_duration: bool
    max_hold_min: int
    trail_arm_frac: float
    trail_frac: float
    stop_frac: float
    tp_frac: float
    cvd_flip_bars: int
    oi_flip_bars: int
    force_flat: dt.time

    @classmethod
    def from_settings(cls, s: Settings) -> "ExitCfg":
        e = s.raw["exits"]
        return cls(
            use_pred_duration=e["use_pred_duration"],
            max_hold_min=int(e["max_hold_min"]),
            trail_arm_frac=float(e.get("trail_arm_frac", 0.0)),
            trail_frac=float(e["trail_frac"]),
            stop_frac=float(e["stop_frac"]),
            tp_frac=float(e["tp_frac"]),
            cvd_flip_bars=int(e["cvd_flip_bars"]),
            oi_flip_bars=int(e["oi_flip_bars"]),
            force_flat=s.session_time("force_flat"),
        )


class BarStore:
    """Loads & caches per-contract minute bars as numpy arrays."""

    def __init__(self, min_root):
        self.min_root = min_root

    @lru_cache(maxsize=4096)
    def get(self, expiry: str, right: str, strike: int):
        path = self.min_root / f"expiry={expiry}" / f"right={right}" / f"strike={strike}.parquet"
        if not path.exists():
            return None
        df = pl.read_parquet(path).sort("ts")
        return {
            "ts": df.get_column("ts").to_numpy(),
            "open": df.get_column("open").to_numpy(),
            "high": df.get_column("high").to_numpy(),
            "low": df.get_column("low").to_numpy(),
            "close": df.get_column("close").to_numpy(),
            "signed_vol": df.get_column("signed_vol").to_numpy(),
            "oi_delta": df.get_column("oi_delta").to_numpy(),
            "vol": df.get_column("vol").to_numpy(),
            "was_traded": df.get_column("was_traded").to_numpy(),
        }


def _next_traded(was_traded: np.ndarray, start: int) -> int:
    n = len(was_traded)
    j = start
    while j < n and not was_traded[j]:
        j += 1
    return j if j < n else -1


def run_one_trade(bars: dict, sig_idx: int, right: str, pred_duration,
                  cfg: ExitCfg, cm: CostModel, lots: int, lot_size: int):
    """Simulate one long trade. Returns a dict or None if not fillable."""
    ts = bars["ts"]
    n = len(ts)
    # entry at next tradable bar strictly after the signal minute
    fill_idx = _next_traded(bars["was_traded"], sig_idx + 1)
    if fill_idx < 0:
        return None
    rng = bars["high"][fill_idx] - bars["low"][fill_idx]
    entry_px = cm.buy_fill(bars["open"][fill_idx], rng)
    if entry_px <= 0:
        return None
    qty = lots * lot_size

    peak = entry_px
    neg_cvd = 0
    neg_oi = 0
    exit_idx = n - 1
    reason = "eod"
    ff = cfg.force_flat
    max_hold = cfg.max_hold_min
    pdur = int(pred_duration) if (cfg.use_pred_duration and pred_duration is not None) else max_hold
    pdur = min(pdur, max_hold)

    for j in range(fill_idx + 1, n):
        px = bars["close"][j]
        if px > peak:
            peak = px
        tj = ts[j].astype("datetime64[s]").item().time()

        # 1. forced flat
        if tj >= ff:
            exit_idx, reason = j, "force_flat"
            break
        # 2. hard stop
        if px <= entry_px * (1.0 - cfg.stop_frac):
            exit_idx, reason = j, "hard_stop"
            break
        # 3. take profit
        if cfg.tp_frac > 0 and px >= entry_px * (1.0 + cfg.tp_frac):
            exit_idx, reason = j, "take_profit"
            break
        # 4. trailing stop — only armed once the trade reached +trail_arm_frac
        if peak >= entry_px * (1.0 + cfg.trail_arm_frac) and \
                px <= peak * (1.0 - cfg.trail_frac):
            exit_idx, reason = j, "trail_stop"
            break
        # 5. duration / max-hold
        if (j - fill_idx) >= pdur:
            exit_idx, reason = j, "duration"
            break
        # 6. CVD flip (selling pressure against a long)
        neg_cvd = neg_cvd + 1 if bars["signed_vol"][j] < 0 else 0
        if cfg.cvd_flip_bars > 0 and neg_cvd >= cfg.cvd_flip_bars:
            exit_idx, reason = j, "cvd_flip"
            break
        # 7. OI unwind
        od = bars["oi_delta"][j]
        neg_oi = neg_oi + 1 if (od is not None and od < 0) else 0
        if cfg.oi_flip_bars > 0 and neg_oi >= cfg.oi_flip_bars:
            exit_idx, reason = j, "oi_unwind"
            break

    # realise the exit on a tradable bar
    ex_fill = exit_idx if bars["was_traded"][exit_idx] else _next_traded(bars["was_traded"], exit_idx)
    if ex_fill < 0:
        ex_fill = exit_idx
    ex_rng = bars["high"][ex_fill] - bars["low"][ex_fill]
    exit_px = cm.sell_fill(bars["close"][ex_fill], ex_rng)

    gross = (exit_px - entry_px) * qty
    cost = cm.round_trip_cost(entry_px, exit_px, qty)
    pnl = gross - cost
    deployed = entry_px * qty
    return {
        "entry_ts": ts[fill_idx].astype("datetime64[s]").item(),
        "exit_ts": ts[ex_fill].astype("datetime64[s]").item(),
        "right": right,
        "entry_px": float(entry_px),
        "exit_px": float(exit_px),
        "hold_min": int(ex_fill - fill_idx),
        "gross": float(gross),
        "cost": float(cost),
        "pnl": float(pnl),
        "deployed": float(deployed),
        "ret": float(pnl / deployed),
        "reason": reason,
    }


def simulate(signals: pl.DataFrame, settings: Settings | None = None,
             cfg: ExitCfg | None = None) -> pl.DataFrame:
    """Run the backtest over a trigger table. One position at a time per expiry."""
    settings = settings or load_settings()
    cfg = cfg or ExitCfg.from_settings(settings)
    cm = CostModel.from_settings(settings.costs)
    store = BarStore(settings.lake.bars_min)
    lots = int(settings.raw["position"]["lots"])
    lot_size = int(settings.raw["lot_size"]["default"])
    one_at_a_time = bool(settings.raw["position"]["one_at_a_time"])

    if "pred_duration" not in signals.columns:
        signals = signals.with_columns(pred_duration=pl.lit(None, dtype=pl.Int64))

    trades = []
    for (expiry,), grp in signals.sort("ts").group_by(["expiry"], maintain_order=True):
        grp = grp.sort("ts")
        last_exit = None
        for row in grp.iter_rows(named=True):
            sig_ts = row["ts"]
            if one_at_a_time and last_exit is not None and sig_ts <= last_exit:
                continue
            bars = store.get(str(expiry), row["right"], int(row["strike"]))
            if bars is None:
                continue
            # locate the signal minute index
            idxs = np.nonzero(bars["ts"] == np.datetime64(sig_ts))[0]
            if len(idxs) == 0:
                continue
            tr = run_one_trade(bars, int(idxs[0]), row["right"], row.get("pred_duration"),
                               cfg, cm, lots, lot_size)
            if tr is None:
                continue
            tr["expiry"] = str(expiry)
            tr["strike"] = int(row["strike"])
            trades.append(tr)
            last_exit = tr["exit_ts"]

    if not trades:
        return pl.DataFrame()
    return pl.DataFrame(trades).sort("entry_ts")


if __name__ == "__main__":
    print("engine module — run via scripts or tests")
