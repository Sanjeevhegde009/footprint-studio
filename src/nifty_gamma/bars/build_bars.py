"""Stage 2 — tick -> 1-second & 1-minute bars with tick-rule signed volume.

Signed volume (the user's rule, a.k.a. the tick rule) is computed at TICK level
on the option's own traded price, *before* aggregation, so within-minute
reversals are captured:

    price up   -> +volume
    price down -> -volume
    unchanged  -> carry the previous non-zero sign (first tick assumed buy)

CVD = cumulative signed volume across the expiry-day session.

1-minute bars use a COMPLETE session minute grid (09:15..15:29 = 375 bars).
Empty minutes carry price forward but get ``vol=0``, ``signed_vol=0`` and
``was_traded=False`` — we never invent signed volume on a non-traded bar, and a
forward-filled price is not a fill opportunity (the backtester respects this).

1-second bars are traded-seconds only (no grid fill) — a lean substrate for
later sequence models and for finer parity alignment.
"""
from __future__ import annotations

import datetime as dt
import multiprocessing as mp
import os
from pathlib import Path

import polars as pl

from nifty_gamma.config import Settings, load_settings


def _signed_ticks(df: pl.DataFrame) -> pl.DataFrame:
    """Add per-tick sign, signed_volume and cumulative CVD. Assumes ts order."""
    return (
        df.with_columns(_dsign=pl.col("price").diff().sign())
        .with_columns(
            _sign=pl.when(pl.col("_dsign") == 0)
            .then(None)
            .otherwise(pl.col("_dsign"))
        )
        .with_columns(
            sign=pl.col("_sign").fill_null(strategy="forward").fill_null(1.0)
        )
        .with_columns(signed_volume=(pl.col("sign") * pl.col("volume")))
        .with_columns(cvd=pl.col("signed_volume").cum_sum())
        .drop("_dsign", "_sign")
    )


_BAR_AGGS = [
    pl.col("price").first().alias("open"),
    pl.col("price").max().alias("high"),
    pl.col("price").min().alias("low"),
    pl.col("price").last().alias("close"),
    (pl.col("price") * pl.col("volume")).sum().alias("_pv"),
    pl.col("volume").sum().alias("vol"),
    pl.col("signed_volume").sum().alias("signed_vol"),
    pl.col("cvd").last().alias("cvd_close"),
    pl.col("oi").last().alias("oi_close"),
    pl.len().alias("n_ticks"),
]


def _aggregate(df: pl.DataFrame, every: str, ts_col: str) -> pl.DataFrame:
    out = (
        df.group_by(pl.col("ts").dt.truncate(every).alias(ts_col))
        .agg(_BAR_AGGS)
        .sort(ts_col)
        .with_columns(vwap=(pl.col("_pv") / pl.col("vol")))
        .drop("_pv")
    )
    return out


def build_bars_for_contract(
    tick_path: Path,
    out_min: Path,
    out_sec: Path,
    sess_open: dt.time,
    sess_close: dt.time,
) -> int:
    """Build and persist 1-min (grid-filled) and 1-sec (traded) bars. Returns n_min_bars."""
    df = pl.read_parquet(tick_path)
    if df.height == 0:
        return 0
    # ticks already chronological from ingest; do not re-sort (preserve intra-second order)
    df = _signed_ticks(df)

    strike = int(df.get_column("strike")[0])
    right = str(df.get_column("right")[0])
    day = df.get_column("ts")[0].date()

    # --- 1-second bars: traded seconds only -----------------------------------
    sec = _aggregate(df, "1s", "ts").with_columns(
        strike=pl.lit(strike, dtype=pl.Int32), right=pl.lit(right)
    )
    out_sec.parent.mkdir(parents=True, exist_ok=True)
    sec.write_parquet(out_sec, compression="zstd", compression_level=3)

    # --- 1-minute bars on a complete session grid -----------------------------
    minute = _aggregate(df, "1m", "ts")
    grid_start = dt.datetime.combine(day, sess_open).replace(second=0)
    grid_end = dt.datetime.combine(day, sess_close).replace(second=0)
    grid = pl.DataFrame(
        {"ts": pl.datetime_range(grid_start, grid_end, "1m", eager=True)}
    )
    out = (
        grid.join(minute, on="ts", how="left")
        .with_columns(
            was_traded=pl.col("n_ticks").is_not_null() & (pl.col("n_ticks") > 0)
        )
        .with_columns(
            # carry price/cvd/oi forward across empty minutes; zero the flows
            close=pl.col("close").fill_null(strategy="forward"),
            cvd_close=pl.col("cvd_close").fill_null(strategy="forward"),
            oi_close=pl.col("oi_close").fill_null(strategy="forward"),
            vol=pl.col("vol").fill_null(0),
            signed_vol=pl.col("signed_vol").fill_null(0),
            n_ticks=pl.col("n_ticks").fill_null(0),
        )
        .with_columns(
            # for an empty minute OHLC collapse to the carried close
            open=pl.coalesce("open", "close"),
            high=pl.coalesce("high", "close"),
            low=pl.coalesce("low", "close"),
            vwap=pl.coalesce("vwap", "close"),
        )
        .with_columns(oi_delta=pl.col("oi_close").diff())
        .with_columns(
            strike=pl.lit(strike, dtype=pl.Int32),
            right=pl.lit(right),
        )
        .select(
            "ts", "open", "high", "low", "close", "vwap", "vol", "signed_vol",
            "cvd_close", "oi_close", "oi_delta", "n_ticks", "was_traded",
            "strike", "right",
        )
    )
    out_min.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_min, compression="zstd", compression_level=3)
    return out.height


def _worker(args: tuple) -> tuple[str, int]:
    import polars  # noqa: F401  (ensure single-thread env honoured)

    tick_path, out_min, out_sec, sess_open, sess_close = args
    n = build_bars_for_contract(
        Path(tick_path), Path(out_min), Path(out_sec),
        dt.time.fromisoformat(sess_open), dt.time.fromisoformat(sess_close),
    )
    return (Path(tick_path).name, n)


def _pool_init() -> None:
    os.environ["POLARS_MAX_THREADS"] = "1"


def build_all_bars(settings: Settings | None = None, n_workers: int = 10) -> int:
    settings = settings or load_settings()
    ticks_root = settings.lake.ticks
    min_root = settings.lake.bars_min
    sec_root = settings.lake.bars_sec
    sess_open = settings.session["open"]
    sess_close = "15:29:00"  # last full-minute label

    tasks = []
    for tick_path in ticks_root.rglob("*.parquet"):
        rel = tick_path.relative_to(ticks_root)  # expiry=.../right=.../strike=NNN.parquet
        tasks.append(
            (
                str(tick_path),
                str(min_root / rel),
                str(sec_root / rel),
                sess_open,
                sess_close,
            )
        )

    print(f"Building bars for {len(tasks)} contracts...")
    ctx = mp.get_context("spawn")
    total = 0
    with ctx.Pool(processes=n_workers, initializer=_pool_init) as pool:
        for i, (name, n) in enumerate(pool.imap_unordered(_worker, tasks, chunksize=16), 1):
            total += n
            if i % 1000 == 0:
                print(f"  ...{i}/{len(tasks)} contracts")
    print(f"Bars done: {len(tasks)} contracts, {total:,} minute-bars written.")
    return len(tasks)


if __name__ == "__main__":
    import typer

    def main(workers: int = 10) -> None:
        build_all_bars(load_settings(), n_workers=workers)

    typer.run(main)
