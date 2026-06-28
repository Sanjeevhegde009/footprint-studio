"""Leakage test: causal features must not depend on the future.

Construct a synthetic two-contract minute series, compute features on the FULL
series and on the series TRUNCATED at t, and assert every feature value at
indices <= t is identical. A forward-looking (leaking) feature would change when
the future tail is removed/altered.
"""
import numpy as np
import polars as pl

from nifty_gamma.features.build_features import _contract_features, FEATURE_COLS


def _synthetic(n: int = 120, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for strike, right in [(25000, "CE"), (25000, "PE")]:
        price = 100.0
        for i in range(n):
            price = max(1.0, price * (1 + rng.normal(0, 0.01)))
            rows.append({
                "min_idx": i,
                "strike": strike, "right": right,
                "close": price,
                "high": price * 1.01, "low": price * 0.99,
                "vol": float(rng.integers(1, 500)),
                "signed_vol": float(rng.normal(0, 100)),
                "cvd_close": float(rng.normal(0, 1000)),
                "oi_delta": float(rng.normal(0, 50)),
                "spot_ret_1": float(rng.normal(0, 0.001)),
            })
    return pl.DataFrame(rows).with_columns(
        ts=pl.datetime(2025, 6, 26, 9, 15, 0) + pl.duration(minutes=pl.col("min_idx"))
    ).drop("min_idx")


def test_contract_features_are_causal():
    df = _synthetic()
    t = 90
    full = _contract_features(df).sort(["strike", "right", "ts"])
    trunc = _contract_features(
        df.filter(pl.col("ts") <= df.get_column("ts").unique().sort()[t])
    ).sort(["strike", "right", "ts"])

    causal_cols = [c for c in FEATURE_COLS
                   if c in full.columns and c in trunc.columns]
    # compare the overlapping prefix per contract
    for (s, r), g_full in full.group_by(["strike", "right"]):
        g_tr = trunc.filter((pl.col("strike") == s) & (pl.col("right") == r))
        m = g_tr.height
        a = g_full.head(m).select(causal_cols).to_numpy()
        b = g_tr.select(causal_cols).to_numpy()
        assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-9), \
            f"non-causal feature detected for {s}{r}"
