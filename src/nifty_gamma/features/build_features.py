"""Stage 7 — causal feature store (the reusable model substrate).

EVERY feature uses information available at or before the decision minute t (the
close of bar t); entry happens at t+1. There is NO forward-looking column here —
that is the whole point of keeping features physically separate from labels.

Feature families (all causal):
  * option price/vol : multi-window returns, momentum, acceleration, EWMA gap,
                       intrabar range, causal realized vol;
  * order flow (CVD) : signed-volume windows & slope, CVD slope, volume burst,
                       underlying-direction-signed flow;
  * open interest    : oi_delta windows, oi acceleration, price-OI divergence;
  * structure/gamma  : moneyness, minutes-to-close, time-of-day, spot momentum/
                       accel/vol, an ATM-closeness gamma proxy;
  * cross-sectional  : ATM CE-minus-PE flow pressure, and the contract's flow
                       rank within the ATM band that minute.

The output is restricted to the ATM-band trainable universe and joined to the
labels (y_entry, duration). Stored at features/v{labelver}/expiry=*.parquet so it
loads as a flat matrix (LightGBM) or as per-contract windows (sequence models).
"""
from __future__ import annotations

import glob

import numpy as np
import polars as pl

from nifty_gamma.config import Settings, load_settings, load_labeling

GRP = ["strike", "right"]

# the model feature columns (kept deliberately compact & robust)
FEATURE_COLS = [
    "ret_1", "ret_3", "ret_5", "mom_10", "accel_3", "rv_10", "range_rel", "ema_gap",
    "sv", "sv_3", "sv_5", "sv_10", "sv_slope", "cvd_slope_5", "vol_burst",
    "usv_5", "oi_d", "oi_d_5", "oi_accel", "price_oi_div",
    "spot_ret_3", "spot_ret_5", "spot_accel", "spot_rv_10",
    "moneyness", "abs_moneyness", "mins_to_close", "min_of_day", "atm_closeness",
    "ce_pe_pressure", "flow_rank",
]

# sub-minute (1-second) microstructure features, computed from the 1s bars of the
# decision minute t (all available at the close of t -> causal). Hypothesis: the
# blast ONSET is preceded by sub-minute flow ACCELERATION that 1-min bars smear.
SUBMINUTE_COLS = [
    "sm_n_active", "sm_accel_frac", "sm_last10_frac", "sm_up_frac",
    "sm_svmax_frac", "sm_intramin_ret", "sm_accel_slope",
]
FEATURE_COLS = FEATURE_COLS + SUBMINUTE_COLS


def _subminute_features(settings: Settings, expiry_code: str) -> pl.DataFrame:
    """Within-minute 1-second flow features per (ts=minute, strike, right).

    Captures whether order flow ACCELERATES into the minute close: second-half
    minus first-half signed volume, last-10s flow, largest 1s burst, share of
    up-seconds, and the intra-minute price drift. All scale-free (÷ minute vol).
    """
    parts = []
    for right in ("CE", "PE"):
        d = settings.lake.bars_sec / f"expiry={expiry_code}" / f"right={right}"
        if d.exists():
            parts.append(pl.read_parquet(d / "*.parquet").select(
                "ts", "strike", "right", "close", "vol", "signed_vol"))
    if not parts:
        return pl.DataFrame()
    sec = pl.concat(parts).with_columns(
        minute=pl.col("ts").dt.truncate("1m"),
        sod=pl.col("ts").dt.second(),
    )
    g = (
        sec.group_by(["strike", "right", "minute"])
        .agg(
            sm_n_active=pl.len(),
            sm_vol=pl.col("vol").sum(),
            sm_first=pl.col("signed_vol").filter(pl.col("sod") < 30).sum(),
            sm_second=pl.col("signed_vol").filter(pl.col("sod") >= 30).sum(),
            sm_last10=pl.col("signed_vol").filter(pl.col("sod") >= 50).sum(),
            sm_svmax=pl.col("signed_vol").max(),
            sm_up_frac=(pl.col("signed_vol") > 0).mean(),
            sm_c_first=pl.col("close").first(),
            sm_c_last=pl.col("close").last(),
        )
        .with_columns(
            sm_accel_frac=((pl.col("sm_second") - pl.col("sm_first")) / (pl.col("sm_vol") + 1)),
            sm_last10_frac=(pl.col("sm_last10") / (pl.col("sm_vol") + 1)),
            sm_svmax_frac=(pl.col("sm_svmax") / (pl.col("sm_vol") + 1)),
            sm_intramin_ret=(pl.col("sm_c_last") / pl.col("sm_c_first") - 1.0),
        )
        .rename({"minute": "ts"})
    )
    return g.select("ts", "strike", "right", "sm_n_active", "sm_accel_frac",
                    "sm_last10_frac", "sm_up_frac", "sm_svmax_frac", "sm_intramin_ret")


def _contract_features(bars: pl.DataFrame) -> pl.DataFrame:
    """Per-contract causal features (bars already has spot joined)."""
    b = bars.sort(GRP + ["ts"])
    o = b.with_columns(
        ret_1=(pl.col("close") / pl.col("close").shift(1).over(GRP) - 1.0),
        ret_3=(pl.col("close") / pl.col("close").shift(3).over(GRP) - 1.0),
        ret_5=(pl.col("close") / pl.col("close").shift(5).over(GRP) - 1.0),
        ema_gap=(pl.col("close") / pl.col("close").ewm_mean(span=10).over(GRP) - 1.0),
        range_rel=((pl.col("high") - pl.col("low")) / pl.col("close")),
        sv=pl.col("signed_vol"),
        oi_d=pl.col("oi_delta"),
    )
    o = o.with_columns(
        mom_10=(pl.col("close") / pl.col("close").shift(10).over(GRP) - 1.0),
        accel_3=(pl.col("ret_3") - pl.col("ret_3").shift(3).over(GRP)),
        rv_10=pl.col("ret_1").rolling_std(window_size=10, min_samples=3).over(GRP),
        sv_3=pl.col("signed_vol").rolling_sum(window_size=3, min_samples=1).over(GRP),
        sv_5=pl.col("signed_vol").rolling_sum(window_size=5, min_samples=1).over(GRP),
        sv_10=pl.col("signed_vol").rolling_sum(window_size=10, min_samples=1).over(GRP),
        cvd_slope_5=(pl.col("cvd_close") - pl.col("cvd_close").shift(5).over(GRP)),
        vol_burst=(
            pl.col("vol")
            / (pl.col("vol").rolling_median(window_size=20, min_samples=5).over(GRP) + 1.0)
        ),
        usv_raw=(pl.col("spot_ret_1").fill_null(0.0).sign() * pl.col("vol")),
        oi_d_5=pl.col("oi_delta").rolling_sum(window_size=5, min_samples=1).over(GRP),
    )
    o = o.with_columns(
        sv_slope=(pl.col("sv_3") - pl.col("sv_3").shift(3).over(GRP)),
        usv_5=pl.col("usv_raw").rolling_sum(window_size=5, min_samples=1).over(GRP),
        oi_accel=(pl.col("oi_d_5") - pl.col("oi_d_5").shift(5).over(GRP)),
        price_oi_div=(pl.col("ret_5").sign() * pl.col("oi_d_5").sign()),
    )
    return o


def build_features_for_expiry(expiry_code: str, settings: Settings, label_ver: int) -> pl.DataFrame:
    lbl_path = settings.lake.labels / f"v{label_ver}" / f"expiry={expiry_code}.parquet"
    if not lbl_path.exists():
        return pl.DataFrame()
    labels = pl.read_parquet(lbl_path)

    # full bar series for ALL contracts of this expiry (need history pre-ATM-window)
    parts = []
    for right in ("CE", "PE"):
        d = settings.lake.bars_min / f"expiry={expiry_code}" / f"right={right}"
        if d.exists():
            parts.append(pl.read_parquet(d / "*.parquet"))
    if not parts:
        return pl.DataFrame()
    bars = pl.concat(parts)

    spot = pl.read_parquet(settings.lake.spot / f"expiry={expiry_code}.parquet").select(
        "ts", "spot", "atm_strike"
    )
    spot = spot.with_columns(
        spot_ret_1=(pl.col("spot") / pl.col("spot").shift(1) - 1.0),
        spot_ret_3=(pl.col("spot") / pl.col("spot").shift(3) - 1.0),
        spot_ret_5=(pl.col("spot") / pl.col("spot").shift(5) - 1.0),
        spot_rv_10=(pl.col("spot") / pl.col("spot").shift(1) - 1.0)
        .rolling_std(window_size=10, min_samples=3),
    ).with_columns(
        spot_accel=(pl.col("spot_ret_3") - pl.col("spot_ret_3").shift(3)),
    )

    bars = bars.join(spot, on="ts", how="left")
    feats = _contract_features(bars)

    # sub-minute (1s) flow features + cross-minute acceleration slope
    sm = _subminute_features(settings, expiry_code)
    if sm.height:
        feats = feats.join(sm, on=["ts", "strike", "right"], how="left")
        feats = feats.sort(GRP + ["ts"]).with_columns(
            sm_accel_slope=(
                pl.col("sm_accel_frac") - pl.col("sm_accel_frac").shift(1).over(GRP)
            )
        )
    else:
        for c in SUBMINUTE_COLS:
            feats = feats.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))

    # structure / gamma proxy
    band_pct = float(settings.universe["atm_band_pct"])
    feats = feats.with_columns(
        moneyness=((pl.col("strike") - pl.col("spot")) / pl.col("spot")),
        min_of_day=(pl.col("ts").dt.hour() * 60 + pl.col("ts").dt.minute() - (9 * 60 + 15)),
    ).with_columns(
        abs_moneyness=pl.col("moneyness").abs(),
        mins_to_close=(375 - 1 - pl.col("min_of_day")),
        atm_closeness=(-(pl.col("moneyness") / band_pct).pow(2) / 2.0).exp(),
    )

    # cross-sectional flow within the ATM band, per minute
    atm_band = feats.filter(pl.col("abs_moneyness") <= band_pct)
    pressure = (
        atm_band.group_by("ts")
        .agg(
            ce_flow=pl.col("signed_vol").filter(pl.col("right") == "CE").sum(),
            pe_flow=pl.col("signed_vol").filter(pl.col("right") == "PE").sum(),
        )
        .with_columns(ce_pe_pressure=(pl.col("ce_flow") - pl.col("pe_flow")))
        .select("ts", "ce_pe_pressure")
    )
    feats = feats.join(pressure, on="ts", how="left").with_columns(
        flow_rank=pl.col("signed_vol").rank().over("ts") / pl.col("signed_vol").count().over("ts")
    )

    # restrict to ATM-band trainable universe and attach labels
    keep_keys = labels.select("ts", "strike", "right", "y_entry", "y_onset", "duration",
                              "is_atm", "blast_dir", "fwd_max_ret")
    out = feats.join(keep_keys, on=["ts", "strike", "right"], how="inner").filter(
        pl.col("is_atm")
    )
    # only keep minutes the contract is genuinely tradable (real entry possible)
    out = out.filter(pl.col("was_traded"))
    out = out.with_columns(expiry=pl.lit(expiry_code))
    sel = ["expiry", "ts", "strike", "right", "y_entry", "y_onset", "duration",
           "blast_dir", "fwd_max_ret", "close"] + FEATURE_COLS
    return out.select(sel)


def build_all_features(settings: Settings | None = None) -> int:
    settings = settings or load_settings()
    label_ver = load_labeling()["version"]
    out_root = settings.lake.features / f"v{label_ver}"
    out_root.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(settings.lake.labels / f"v{label_ver}" / "expiry=*.parquet")))
    n = 0
    tot = 0
    pos = 0
    for f in files:
        code = f.split("=")[1].split(".")[0]
        df = build_features_for_expiry(code, settings, label_ver)
        if df.height == 0:
            continue
        df.write_parquet(out_root / f"expiry={code}.parquet")
        n += 1
        tot += df.height
        pos += int(df.get_column("y_entry").sum())
    print(f"Features v{label_ver}: {n} expiries, {tot:,} ATM-tradable rows, "
          f"{pos:,} positive ({pos/max(tot,1):.2%}) -> {out_root}")
    return n


def load_feature_matrix(settings: Settings, label_ver: int,
                        expiries: list[str] | None = None) -> pl.DataFrame:
    root = settings.lake.features / f"v{label_ver}"
    files = sorted(glob.glob(str(root / "expiry=*.parquet")))
    dfs = []
    for f in files:
        code = f.split("=")[1].split(".")[0]
        if expiries is not None and code not in expiries:
            continue
        dfs.append(pl.read_parquet(f))
    if not dfs:
        return pl.DataFrame()
    return pl.concat(dfs)


if __name__ == "__main__":
    import typer

    def main() -> None:
        build_all_features(load_settings())

    typer.run(main)
