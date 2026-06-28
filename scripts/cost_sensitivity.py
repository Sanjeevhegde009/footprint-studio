"""Cost stress-test: how sensitive are oracle/random to slippage assumptions?

Re-prices the oracle ceiling and the random benchmark at 1.0x / 1.5x / 2.0x
slippage. If a (hypothetical) edge only survives at 1.0x it isn't real for live
trading. Also shows the random benchmark drifting clearly negative as costs rise.
"""
from __future__ import annotations

import glob

import polars as pl

from nifty_gamma.backtest.engine import simulate
from nifty_gamma.backtest.metrics import compute_metrics
from nifty_gamma.config import load_settings, load_labeling
from nifty_gamma.models.baseline_gbm import random_benchmark


def oracle_triggers(s, lv):
    files = sorted(glob.glob(str(s.lake.features / f"v{lv}" / "expiry=*.parquet")))
    df = pl.concat([pl.read_parquet(f) for f in files])
    pos = (
        df.filter(pl.col("y_onset") == 1)
        .with_columns(absm=pl.col("moneyness").abs())
        .sort(["expiry", "ts", "absm"])
        .group_by(["expiry", "ts"], maintain_order=True)
        .first()
        .select("expiry", "ts", "strike", "right",
                pl.col("duration").alias("pred_duration"))
    )
    return pos


def main():
    s = load_settings()
    lv = load_labeling()["version"]
    base_tick = s.raw["costs"]["slippage_ticks"]
    base_imp = s.raw["costs"]["half_spread_frac_of_range"]
    otrig = oracle_triggers(s, lv)
    expiries = sorted(otrig.get_column("expiry").unique().to_list())

    print(f"{'factor':>7} | {'oracle avg':>11} {'oracle sortino':>14} | "
          f"{'random avg':>11} {'random sortino':>14}")
    for factor in (1.0, 1.5, 2.0):
        s.raw["costs"]["slippage_ticks"] = base_tick * factor
        s.raw["costs"]["half_spread_frac_of_range"] = base_imp * factor
        om = compute_metrics(simulate(otrig, s))
        rm = random_benchmark(expiries, s)
        print(f"{factor:>7.1f} | {om['avg_ret']:>10.2%} {om['sortino_trade']:>14.3f} | "
              f"{rm['avg_ret']:>10.2%} {rm['sortino_trade']:>14.3f}")
    # restore
    s.raw["costs"]["slippage_ticks"] = base_tick
    s.raw["costs"]["half_spread_frac_of_range"] = base_imp


if __name__ == "__main__":
    main()
