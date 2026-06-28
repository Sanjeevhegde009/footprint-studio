"""Stage 3 — synthetic underlying via put-call parity.

For each expiry-day minute we reconstruct the NIFTY forward/spot from the option
chain itself. At (near-)zero DTE the discount factor is negligible, so:

    F_k = strike_k + C_k - P_k

We:
  1. keep only strikes where BOTH legs traded recently (freshness gate) — a
     stale leg produces a wild F_k and must be excluded;
  2. pick the parity-ATM = strike minimising |C - P| (robust, data-driven, and
     intrinsically near-the-money where parity is well-behaved);
  3. take the MEDIAN of F_k over the few strikes nearest the parity-ATM (rejects
     residual stale/odd prints);
  4. forward-fill across minutes with no fresh pair, tracking a staleness count.

Output (per expiry): spot/expiry=YYYYMMDD.parquet with
    ts, spot, atm_strike, cp_diff_atm, n_near, staleness, valid
The synthetic spot is for FEATURES/LABELS ONLY — never for P&L.
"""
from __future__ import annotations

import polars as pl

from nifty_gamma.config import Settings, load_settings


def _load_leg(min_root, expiry_code: str, right: str, max_staleness: int) -> pl.DataFrame:
    """Load all minute bars for one option type and add bars-since-last-trade."""
    leg_dir = min_root / f"expiry={expiry_code}" / f"right={right}"
    if not leg_dir.exists():
        return pl.DataFrame()
    df = pl.read_parquet(leg_dir / "*.parquet").select(
        "ts", "strike", "close", "was_traded", "n_ticks"
    )
    # bars since last real trade, within each strike (chronological)
    df = (
        df.sort(["strike", "ts"])
        .with_columns(_i=pl.int_range(pl.len()).over("strike"))
        .with_columns(
            _last=pl.when(pl.col("was_traded"))
            .then(pl.col("_i"))
            .otherwise(None)
            .forward_fill()
            .over("strike")
        )
        .with_columns(bars_since=(pl.col("_i") - pl.col("_last")))
        .drop("_i", "_last")
    )
    suffix = right.lower()
    return df.rename(
        {
            "close": f"{suffix}_close",
            "was_traded": f"{suffix}_traded",
            "n_ticks": f"{suffix}_nticks",
            "bars_since": f"{suffix}_bsince",
        }
    )


def build_spot_for_expiry(expiry_code: str, settings: Settings) -> pl.DataFrame:
    min_root = settings.lake.bars_min
    p = settings.parity
    S = int(p["max_staleness_min"])
    n_nearby = int(p["n_nearby_strikes"])
    step = int(settings.raw["bars"]["strike_step"])

    ce = _load_leg(min_root, expiry_code, "CE", S)
    pe = _load_leg(min_root, expiry_code, "PE", S)
    if ce.height == 0 or pe.height == 0:
        return pl.DataFrame()

    m = ce.join(pe, on=["ts", "strike"], how="inner").with_columns(
        cp_diff=(pl.col("ce_close") - pl.col("pe_close")),
        F=(pl.col("strike") + pl.col("ce_close") - pl.col("pe_close")),
        fresh=(
            (pl.col("ce_bsince") <= S)
            & (pl.col("pe_bsince") <= S)
            & (pl.col("ce_close") > 0)
            & (pl.col("pe_close") > 0)
        ),
    )

    full_grid = m.select("ts").unique().sort("ts")

    mf = m.filter(pl.col("fresh") & pl.col("F").is_finite())
    if mf.height == 0:
        return full_grid.with_columns(
            spot=pl.lit(None, dtype=pl.Float64),
            atm_strike=pl.lit(None, dtype=pl.Int32),
            cp_diff_atm=pl.lit(None, dtype=pl.Float64),
            n_near=pl.lit(0),
            staleness=pl.lit(None, dtype=pl.Int64),
            valid=pl.lit(False),
        )

    mf = (
        mf.with_columns(abs_cp=pl.col("cp_diff").abs())
        .with_columns(min_abs=pl.col("abs_cp").min().over("ts"))
        .with_columns(
            atm_cand=pl.when(pl.col("abs_cp") == pl.col("min_abs"))
            .then(pl.col("strike"))
            .otherwise(None)
        )
        .with_columns(atm_strike=pl.col("atm_cand").min().over("ts"))
        .with_columns(
            nearby=((pl.col("strike") - pl.col("atm_strike")).abs() <= n_nearby * step)
        )
        .with_columns(
            F_near=pl.when(pl.col("nearby")).then(pl.col("F")).otherwise(None),
            cp_atm=pl.when(pl.col("strike") == pl.col("atm_strike"))
            .then(pl.col("cp_diff"))
            .otherwise(None),
        )
        .with_columns(
            spot=pl.col("F_near").median().over("ts"),
            n_near=pl.col("nearby").sum().over("ts"),
            cp_diff_atm=pl.col("cp_atm").min().over("ts"),
        )
    )

    spot_ts = (
        mf.group_by("ts")
        .agg(
            pl.col("spot").first(),
            pl.col("atm_strike").first(),
            pl.col("cp_diff_atm").first(),
            pl.col("n_near").first(),
        )
        .sort("ts")
    )

    # reindex onto the full minute grid, forward-fill spot, track staleness
    out = (
        full_grid.join(spot_ts, on="ts", how="left")
        .with_columns(valid=pl.col("spot").is_not_null())
        .with_columns(
            spot=pl.col("spot").forward_fill(),
            atm_strike=pl.col("atm_strike").forward_fill(),
        )
        .with_columns(_i=pl.int_range(pl.len()))
        .with_columns(
            _last_valid=pl.when(pl.col("valid"))
            .then(pl.col("_i"))
            .otherwise(None)
            .forward_fill()
        )
        .with_columns(staleness=(pl.col("_i") - pl.col("_last_valid")))
        .drop("_i", "_last_valid")
        .select(
            "ts", "spot", "atm_strike", "cp_diff_atm", "n_near", "staleness", "valid"
        )
    )
    return out


def build_all_spot(settings: Settings | None = None) -> int:
    settings = settings or load_settings()
    min_root = settings.lake.bars_min
    out_root = settings.lake.spot
    out_root.mkdir(parents=True, exist_ok=True)

    expiry_dirs = sorted(d for d in min_root.glob("expiry=*") if d.is_dir())
    n = 0
    for d in expiry_dirs:
        expiry_code = d.name.split("=")[1]
        df = build_spot_for_expiry(expiry_code, settings)
        if df.height == 0:
            print(f"  {expiry_code}: no spot (missing legs)")
            continue
        valid_frac = df.get_column("valid").mean()
        df.write_parquet(out_root / f"expiry={expiry_code}.parquet")
        print(
            f"  {expiry_code}: {df.height} min, valid={valid_frac:.1%}, "
            f"spot {df['spot'].min():.0f}..{df['spot'].max():.0f}"
        )
        n += 1
    print(f"Spot reconstruction done for {n} expiries -> {out_root}")
    return n


if __name__ == "__main__":
    import typer

    def main(expiry: str = "") -> None:
        s = load_settings()
        if expiry:
            code = expiry.replace("-", "")
            df = build_spot_for_expiry(code, s)
            print(df.filter(pl.col("valid")).head(10))
            print(df.describe())
        else:
            build_all_spot(s)

    typer.run(main)
