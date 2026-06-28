"""Integration tests that require the parquet lake (skip if not built yet)."""
import glob

import polars as pl
import pytest

from nifty_gamma.backtest.engine import simulate
from nifty_gamma.backtest.metrics import compute_metrics
from nifty_gamma.config import load_settings, load_labeling

S = load_settings()
LV = load_labeling()["version"]


def _has(path_glob: str) -> bool:
    return len(glob.glob(path_glob)) > 0


@pytest.mark.skipif(
    not (S.lake.spot / "parity_vs_yahoo.parquet").exists(),
    reason="parity cross-check not generated",
)
def test_parity_matches_yahoo_daily():
    cc = pl.read_parquet(S.lake.spot / "parity_vs_yahoo.parquet")
    # synthetic spot close should match official NIFTY close to within a couple points
    assert cc.get_column("close_err").abs().median() < 2.0


@pytest.mark.skipif(
    not _has(str(S.lake.features / f"v{LV}" / "expiry=*.parquet")),
    reason="feature store not built",
)
def test_oracle_beats_random():
    files = sorted(glob.glob(str(S.lake.features / f"v{LV}" / "expiry=*.parquet")))[:6]
    df = pl.concat([pl.read_parquet(f) for f in files])

    # oracle: forward-looking onsets, best ATM strike per (expiry, ts)
    pos = (
        df.filter(pl.col("y_onset") == 1)
        .with_columns(absm=pl.col("moneyness").abs())
        .sort(["expiry", "ts", "absm"])
        .group_by(["expiry", "ts"], maintain_order=True)
        .first()
        .select("expiry", "ts", "strike", "right",
                pl.col("duration").alias("pred_duration"))
    )
    if pos.height < 10:
        pytest.skip("too few oracle signals in sample")
    om = compute_metrics(simulate(pos, S))

    # random: shuffle entry minutes within the same expiries
    rnd = (
        df.select("expiry", "ts", "strike", "right")
        .sample(fraction=1.0, shuffle=True, seed=1)
        .group_by(["expiry"], maintain_order=True)
        .head(20)
        .with_columns(pred_duration=pl.lit(None, dtype=pl.Int64))
    )
    rm = compute_metrics(simulate(rnd, S))

    assert om["avg_ret"] > rm["avg_ret"], "oracle must beat random entries"
    assert om["avg_ret"] > 0.0, "oracle (perfect foresight) must be profitable"
