"""Stage 5 — performance metrics, with Sortino as the primary objective.

Reports per-trade AND daily-aggregated Sortino (the daily one is what an
investor experiences), plus win rate, profit factor, expectancy, max drawdown,
average hold, exposure and a bootstrap confidence interval on Sortino. With few,
clustered trades a naive annualised Sortino is unstable, so we report the raw
ratio and a CI and gate on a minimum trade count.
"""
from __future__ import annotations

import numpy as np
import polars as pl

TRADING_DAYS = 252


def _sortino(returns: np.ndarray, target: float = 0.0) -> float:
    if len(returns) == 0:
        return float("nan")
    excess = returns - target
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf") if excess.mean() > 0 else 0.0
    dd = np.sqrt(np.mean(downside ** 2))
    if dd == 0:
        return float("nan")
    return float(excess.mean() / dd)


def _sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2 or returns.std(ddof=1) == 0:
        return float("nan")
    return float(returns.mean() / returns.std(ddof=1))


def _max_drawdown(cum_pnl: np.ndarray) -> float:
    if len(cum_pnl) == 0:
        return 0.0
    peak = np.maximum.accumulate(cum_pnl)
    return float((cum_pnl - peak).min())


def _bootstrap_sortino_ci(returns: np.ndarray, n_boot: int = 2000,
                          seed: int = 7) -> tuple[float, float]:
    if len(returns) < 5:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n = len(returns)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        sample = returns[rng.integers(0, n, n)]
        stats[i] = _sortino(sample)
    stats = stats[np.isfinite(stats)]
    if len(stats) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(stats, 5)), float(np.percentile(stats, 95)))


def compute_metrics(trades: pl.DataFrame, min_trades: int = 20) -> dict:
    if trades.height == 0:
        return {"n_trades": 0, "note": "no trades"}

    ret = trades.get_column("ret").to_numpy()
    pnl = trades.get_column("pnl").to_numpy()
    wins = ret[ret > 0]
    losses = ret[ret < 0]
    gross_win = pnl[pnl > 0].sum()
    gross_loss = -pnl[pnl < 0].sum()

    # daily aggregation: net return on premium deployed per expiry-day
    daily = (
        trades.group_by("expiry")
        .agg(pnl=pl.col("pnl").sum(), deployed=pl.col("deployed").sum())
        .with_columns(day_ret=pl.col("pnl") / pl.col("deployed"))
        .sort("expiry")
    )
    day_ret = daily.get_column("day_ret").to_numpy()

    sortino_tr = _sortino(ret)
    lo, hi = _bootstrap_sortino_ci(ret)

    m = {
        "n_trades": int(trades.height),
        "n_days": int(daily.height),
        "win_rate": float(len(wins) / len(ret)),
        "avg_ret": float(ret.mean()),
        "median_ret": float(np.median(ret)),
        "expectancy_inr": float(pnl.mean()),
        "total_pnl_inr": float(pnl.sum()),
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else float("inf"),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "avg_hold_min": float(trades.get_column("hold_min").mean()),
        "sortino_trade": sortino_tr,
        "sortino_trade_ci90": (lo, hi),
        "sharpe_trade": _sharpe(ret),
        "sortino_daily": _sortino(day_ret),
        "sortino_daily_ann": _sortino(day_ret) * np.sqrt(TRADING_DAYS)
        if np.isfinite(_sortino(day_ret)) else float("nan"),
        "max_drawdown_inr": _max_drawdown(np.cumsum(pnl)),
        "enough_trades": bool(trades.height >= min_trades),
    }
    return m


def format_metrics(m: dict) -> str:
    if m.get("n_trades", 0) == 0:
        return "  (no trades)"
    ci = m["sortino_trade_ci90"]
    return (
        f"  trades={m['n_trades']} days={m['n_days']} win={m['win_rate']:.1%} "
        f"PF={m['profit_factor']:.2f}\n"
        f"  avg_ret={m['avg_ret']:.2%} median={m['median_ret']:.2%} "
        f"expectancy=INR {m['expectancy_inr']:.0f} total=INR {m['total_pnl_inr']:,.0f}\n"
        f"  avg_win={m['avg_win']:.2%} avg_loss={m['avg_loss']:.2%} "
        f"hold={m['avg_hold_min']:.1f}min\n"
        f"  SORTINO(trade)={m['sortino_trade']:.3f} "
        f"[90% CI {ci[0]:.2f}..{ci[1]:.2f}]  "
        f"Sharpe={m['sharpe_trade']:.3f}\n"
        f"  Sortino(daily)={m['sortino_daily']:.3f} "
        f"ann={m['sortino_daily_ann']:.2f}  maxDD=INR {m['max_drawdown_inr']:,.0f}"
    )
