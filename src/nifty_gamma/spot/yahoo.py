"""Stage 3 (secondary) — Yahoo Finance cross-check for the synthetic spot.

Yahoo (^NSEI) only serves intraday 5m/15m for roughly the last 60 days, so for
Dec-2024..Nov-2025 the intraday pull will usually come back empty — we attempt
it anyway (per the brief) and DOCUMENT what actually returns. Daily OHLC is
available for the full range and is used to bracket-check the parity spot:
each expiry-day's reconstructed [min, max] should contain that day's official
low/high within a few points.
"""
from __future__ import annotations

import datetime as dt

import polars as pl

from nifty_gamma.config import Settings, load_settings

TICKER = "^NSEI"


def fetch_yahoo(interval: str, start: dt.date, end: dt.date) -> pl.DataFrame:
    """Return OHLC from Yahoo for the given interval; empty frame on failure."""
    try:
        import yfinance as yf

        raw = yf.download(
            TICKER,
            start=start.isoformat(),
            end=(end + dt.timedelta(days=1)).isoformat(),
            interval=interval,
            auto_adjust=False,
            progress=False,
        )
        if raw is None or len(raw) == 0:
            return pl.DataFrame()
        raw = raw.reset_index()
        # flatten possible MultiIndex columns
        raw.columns = [
            (c[0] if isinstance(c, tuple) else c) for c in raw.columns
        ]
        tcol = "Datetime" if "Datetime" in raw.columns else "Date"
        out = pl.from_pandas(raw[[tcol, "Open", "High", "Low", "Close"]])
        return out.rename(
            {tcol: "ts", "Open": "open", "High": "high", "Low": "low", "Close": "close"}
        )
    except Exception as e:  # noqa: BLE001
        print(f"  yahoo {interval} fetch failed: {e}")
        return pl.DataFrame()


def fetch_daily(settings: Settings | None = None) -> pl.DataFrame:
    settings = settings or load_settings()
    start = dt.date(2024, 11, 1)
    end = dt.date(2025, 12, 1)
    df = fetch_yahoo("1d", start, end)
    if df.height:
        out = settings.lake.spot / "yahoo_daily.parquet"
        df.write_parquet(out)
        print(f"  yahoo daily: {df.height} rows -> {out}")
    return df


def cross_check(settings: Settings | None = None) -> pl.DataFrame:
    """Compare parity-spot daily envelope to Yahoo daily OHLC per expiry."""
    settings = settings or load_settings()
    daily = fetch_daily(settings)
    if daily.height == 0:
        print("  (no Yahoo daily available — skipping cross-check)")
        return pl.DataFrame()
    daily = daily.with_columns(date=pl.col("ts").dt.date())

    rows = []
    for f in sorted(settings.lake.spot.glob("expiry=*.parquet")):
        code = f.stem.split("=")[1]
        day = dt.datetime.strptime(code, "%Y%m%d").date()
        sp = pl.read_parquet(f).filter(pl.col("valid"))
        if sp.height == 0:
            continue
        yd = daily.filter(pl.col("date") == day)
        if yd.height == 0:
            continue
        rows.append(
            {
                "expiry": code,
                "parity_lo": sp["spot"].min(),
                "parity_hi": sp["spot"].max(),
                "parity_close": sp["spot"][-1],
                "yahoo_lo": float(yd["low"][0]),
                "yahoo_hi": float(yd["high"][0]),
                "yahoo_close": float(yd["close"][0]),
            }
        )
    if not rows:
        return pl.DataFrame()
    cc = pl.DataFrame(rows).with_columns(
        close_err=(pl.col("parity_close") - pl.col("yahoo_close")),
    )
    out = settings.lake.spot / "parity_vs_yahoo.parquet"
    cc.write_parquet(out)
    print(cc.select("expiry", "parity_close", "yahoo_close", "close_err").head(20))
    print(
        f"\nclose error: mean={cc['close_err'].mean():.1f} "
        f"std={cc['close_err'].std():.1f} "
        f"abs-median={cc['close_err'].abs().median():.1f} (points)"
    )
    return cc


if __name__ == "__main__":
    import typer

    def main(intraday: bool = True) -> None:
        s = load_settings()
        if intraday:
            for iv in ("5m", "15m"):
                df = fetch_yahoo(iv, dt.date(2025, 11, 1), dt.date(2025, 11, 26))
                print(f"  yahoo {iv}: {df.height} rows returned for a recent window")
        cross_check(s)

    typer.run(main)
