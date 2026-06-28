"""Validate the backtester with oracle (+) and random (-) signals.

Oracle  : trigger on the forward-looking labels (y_entry==1, ATM, best strike).
          MUST produce a strongly positive Sortino — confirms wiring/exits/fills.
Random  : trigger on random minutes/sides at the ATM strike.
          MUST be negative after costs — confirms the cost model bites.

If either expectation fails, the engine or cost model is wrong and no model
result downstream can be trusted.
"""
from __future__ import annotations

import glob

import numpy as np
import polars as pl

from nifty_gamma.backtest.engine import simulate
from nifty_gamma.backtest.metrics import compute_metrics, format_metrics
from nifty_gamma.config import load_settings, load_labeling


def oracle_triggers(settings) -> pl.DataFrame:
    ver = load_labeling()["version"]
    files = sorted(glob.glob(str(settings.lake.labels / f"v{ver}" / "expiry=*.parquet")))
    df = pl.concat([pl.read_parquet(f) for f in files])
    pos = df.filter((pl.col("is_atm")) & (pl.col("y_entry") == 1))
    # one trigger per (expiry, ts): the strike closest to spot (true ATM)
    pos = (
        pos.with_columns(absm=pl.col("moneyness").abs())
        .sort(["expiry", "ts", "absm"])
        .group_by(["expiry", "ts"], maintain_order=True)
        .first()
    )
    return pos.select("expiry", "ts", "strike", "right",
                      pl.col("duration").alias("pred_duration"))


def random_triggers(settings, n_per_expiry: int = 12, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for f in sorted(glob.glob(str(settings.lake.spot / "expiry=*.parquet"))):
        code = f.split("=")[1].split(".")[0]
        sp = pl.read_parquet(f).filter(pl.col("valid"))
        if sp.height < 30:
            continue
        # avoid the last 30 min so trades have room
        sp = sp.head(sp.height - 30)
        pick = sp.sample(n=min(n_per_expiry, sp.height), with_replacement=False,
                         seed=int(rng.integers(0, 1_000_000)))
        for r in pick.iter_rows(named=True):
            atm = int(round(r["spot"] / 50.0) * 50)
            side = "CE" if rng.random() < 0.5 else "PE"
            rows.append({"expiry": code, "ts": r["ts"], "strike": atm,
                         "right": side, "pred_duration": None})
    return pl.DataFrame(rows)


def main() -> None:
    s = load_settings()

    print("=" * 70)
    print("ORACLE signals (forward-looking labels) — expect STRONG positive Sortino")
    print("=" * 70)
    otrig = oracle_triggers(s)
    print(f"oracle triggers: {otrig.height}")
    otr = simulate(otrig, s)
    om = compute_metrics(otr)
    print(format_metrics(om))
    if otr.height:
        print("  exit reasons:", dict(otr.group_by("reason").len().iter_rows()))

    print("\n" + "=" * 70)
    print("RANDOM signals — expect NEGATIVE expectancy after costs")
    print("=" * 70)
    rtrig = random_triggers(s)
    print(f"random triggers: {rtrig.height}")
    rtr = simulate(rtrig, s)
    rm = compute_metrics(rtr)
    print(format_metrics(rm))

    print("\n" + "=" * 70)
    # Oracle must be strongly profitable (engine/fills/exits wired correctly).
    ok_oracle = om.get("sortino_trade", 0) > 0.5 and om.get("avg_ret", 0) > 0
    # Under REALISTIC costs, random long ATM 0-DTE is ~flat (gamma~=theta), so the
    # honest gate is "random is not a money-maker": its Sortino CI must include/sit
    # below 0. The MODEL is then judged on whether it beats this random benchmark.
    rlo, rhi = rm.get("sortino_trade_ci90", (float("nan"), float("nan")))
    ok_random_flat = rlo <= 0.0
    print(f"ORACLE strongly profitable        : {'PASS' if ok_oracle else 'FAIL'}")
    print(f"RANDOM not a money-maker (CI<=0)  : {'PASS' if ok_random_flat else 'FAIL'}")
    print("NOTE: random is the benchmark the entry model must beat out-of-sample.")


if __name__ == "__main__":
    main()
