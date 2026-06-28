"""Stage 1 — ingest raw CSVs into the 0-DTE Parquet tick lake.

For each contract file we read the (header-less) CSV, keep ONLY the rows whose
trade date equals the contract's expiry date (0-DTE / expiry-day session),
clean them, and write one ZSTD Parquet per contract to the native-fs lake:

    ticks/expiry=YYYYMMDD/right=CE|PE/strike=NNNNN.parquet

Cleaning rules
--------------
* Keep rows with session time in [open, close]; the 15:30:00 settlement print
  and anything outside the session are dropped.
* Prices are floats (early rows are integer-typed, e.g. "600" — fine for float).
* A ``was_dup`` flag marks fully-identical consecutive rows (same ts/price/
  vol/oi) which can otherwise double-count signed volume downstream. We keep
  the rows but flag them so Stage 2 can decide.

The work is embarrassingly parallel across files. We use a *spawn* process pool
with a single Polars thread per worker (set before Polars is imported in the
child) so 13 GB of reads parallelise without thread oversubscription.
"""
from __future__ import annotations

import datetime as dt
import multiprocessing as mp
import os
from pathlib import Path

import polars as pl

from nifty_gamma.config import Settings, load_settings
from nifty_gamma.io.contracts import build_registry

# Column names for the header-less source CSVs
_RAW_COLS = ["date", "time", "price", "volume", "oi"]


def _ingest_one(args: tuple) -> tuple[str, int]:
    """Worker: ingest a single contract file. Returns (filename, n_rows_written)."""
    # Polars is imported here (in the spawned child) AFTER POLARS_MAX_THREADS
    # is set by the pool initializer, so thread count is honoured.
    import polars as pl  # noqa: PLC0415

    (path, expiry_code, strike, right, out_root, sess_open, sess_close) = args
    out_dir = Path(out_root) / f"expiry={expiry_code}" / f"right={right}"
    out_path = out_dir / f"strike={strike}.parquet"

    lf = pl.scan_csv(
        path,
        has_header=False,
        new_columns=_RAW_COLS,
        schema_overrides={
            "date": pl.Int32,
            "time": pl.Utf8,
            "price": pl.Float64,
            "volume": pl.Int64,
            "oi": pl.Int64,
        },
    )

    expiry_int = int(expiry_code)
    lf = (
        lf.filter(
            (pl.col("date") == expiry_int)
            & (pl.col("time") >= sess_open)
            & (pl.col("time") <= sess_close)
        )
        .with_columns(
            ts=(
                pl.col("date").cast(pl.Utf8) + " " + pl.col("time")
            ).str.to_datetime("%Y%m%d %H:%M:%S"),
            strike=pl.lit(strike, dtype=pl.Int32),
            right=pl.lit(right, dtype=pl.Utf8),
        )
        # flag fully-identical consecutive duplicate prints
        .with_columns(
            was_dup=(
                (pl.col("ts") == pl.col("ts").shift(1))
                & (pl.col("price") == pl.col("price").shift(1))
                & (pl.col("volume") == pl.col("volume").shift(1))
                & (pl.col("oi") == pl.col("oi").shift(1))
            ).fill_null(False)
        )
        .select(["ts", "price", "volume", "oi", "strike", "right", "was_dup"])
    )

    df = lf.collect()
    if df.height == 0:
        return (Path(path).name, 0)

    out_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path, compression="zstd", compression_level=3)
    return (Path(path).name, df.height)


def _pool_init() -> None:
    os.environ["POLARS_MAX_THREADS"] = "1"


def ingest_all(
    settings: Settings | None = None,
    n_workers: int = 8,
    expiries: list[dt.date] | None = None,
    limit: int | None = None,
) -> pl.DataFrame:
    """Ingest the full universe (or a subset of expiries) into the tick lake.

    Returns a summary DataFrame (filename, n_rows) of expiry-day rows written.
    """
    settings = settings or load_settings()
    reg = build_registry(settings.raw_csv_dir)
    if expiries is not None:
        keep = {e for e in expiries}
        reg = reg.filter(pl.col("expiry").is_in(list(keep)))
    if limit is not None:
        reg = reg.head(limit)

    sess_open = settings.session["open"]
    sess_close = settings.session["close"]
    out_root = str(settings.lake.ticks)

    tasks = [
        (
            row["path"],
            row["expiry"].strftime("%Y%m%d"),
            row["strike"],
            row["right"],
            out_root,
            sess_open,
            sess_close,
        )
        for row in reg.iter_rows(named=True)
    ]

    settings.lake.mkdirs()
    results: list[tuple[str, int]] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers, initializer=_pool_init) as pool:
        for i, res in enumerate(pool.imap_unordered(_ingest_one, tasks, chunksize=8), 1):
            results.append(res)
            if i % 500 == 0:
                written = sum(1 for _, n in results if n > 0)
                print(f"  ...{i}/{len(tasks)} files processed, {written} non-empty")

    summary = pl.DataFrame(results, schema=["filename", "n_rows"], orient="row")
    n_nonempty = summary.filter(pl.col("n_rows") > 0).height
    total_rows = summary.get_column("n_rows").sum()
    print(
        f"\nIngest done: {len(tasks)} files -> {n_nonempty} non-empty contracts, "
        f"{total_rows:,} expiry-day rows written to {out_root}"
    )
    return summary


if __name__ == "__main__":
    import typer

    def main(workers: int = 8, limit: int = 0, expiry: str = "") -> None:
        s = load_settings()
        exps = None
        if expiry:
            exps = [dt.date.fromisoformat(expiry)]
        ingest_all(s, n_workers=workers, expiries=exps,
                   limit=(limit or None))

    typer.run(main)
