"""Pluggable data sources — makes the chart/backtest engine data-agnostic.

A DataSource has a `capability`:
  - "tick" : provides individual trade prints (ts, price, volume[, oi]). Enables
             full order-flow footprint (delta, imbalance, CVD, volume profile).
  - "bar"  : provides OHLCV bars only. Enables candlestick charting + backtesting,
             but NOT footprint/order-flow (you can't recover buy/sell from bars).

Adapters:
  - NiftyOptionCSVSource : the original NIFTY option tick CSVs            (tick)
  - OHLCVCsvSource       : any header CSV with datetime + OHLCV columns   (bar)
  - YahooSource          : equities / indices / crypto via yfinance       (bar)

The active source + registry come from config (`data:` in settings.yaml); the
API can also pass a `source` id to switch at request time.
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path

import polars as pl

from nifty_gamma.config import load_settings, resolve_path


# --------------------------------------------------------------- base ---------
class DataSource:
    id: str = ""
    label: str = ""
    capability: str = "bar"     # "tick" | "bar"

    def info(self) -> dict:
        return {"id": self.id, "label": self.label, "capability": self.capability,
                "has_orderflow": self.capability == "tick"}

    def list_symbols(self, q: str = "", limit: int = 200) -> list[dict]:
        raise NotImplementedError

    def available_dates(self, symbol: str) -> list[str]:
        return []

    # tick sources implement this:
    def load_ticks(self, symbol: str, start: str | None = None,
                   end: str | None = None) -> pl.DataFrame:
        raise NotImplementedError("this source has no tick data")

    # bar sources implement this:
    def load_bars(self, symbol: str, interval_sec: int, start: str | None = None,
                  end: str | None = None) -> pl.DataFrame:
        raise NotImplementedError("this source has no bar data")


def _resample_bars(df: pl.DataFrame, interval_sec: int) -> pl.DataFrame:
    """Downsample native OHLCV bars to a coarser interval (no-op if finer)."""
    if df.height == 0:
        return df
    return (
        df.with_columns(bar=pl.col("ts").dt.truncate(f"{interval_sec}s"))
        .group_by("bar").agg(
            open=pl.col("open").first(), high=pl.col("high").max(),
            low=pl.col("low").min(), close=pl.col("close").last(),
            volume=pl.col("volume").sum(),
        ).sort("bar").rename({"bar": "ts"})
    )


# --------------------------------------------- NIFTY option tick CSVs ---------
class NiftyOptionCSVSource(DataSource):
    capability = "tick"
    _COLS = ["date", "time", "price", "volume", "oi"]

    def __init__(self, id: str, directory: str, session: list | None = None):
        self.id = id
        self.label = "NIFTY options (tick)"
        self.dir = resolve_path(directory)
        self.session = session or ["09:15:00", "15:29:59"]

    @lru_cache(maxsize=1)
    def _registry(self):
        from nifty_gamma.io.contracts import build_registry
        return build_registry(self.dir, with_filesize=True)

    def list_symbols(self, q: str = "", limit: int = 5000) -> list[dict]:
        reg = self._registry().sort(["expiry", "right", "strike"])
        out = []
        ql = q.lower()
        for r in reg.iter_rows(named=True):
            sym = r["filename"][:-4]
            label = f"{r['strike']} {r['right']}  (exp {r['expiry'].isoformat()})"
            if ql and ql not in sym.lower() and ql not in label.lower():
                continue
            out.append({"id": sym, "label": label, "meta": {
                "strike": r["strike"], "right": r["right"],
                "expiry": r["expiry"].isoformat(), "size": r["file_size"]}})
            if len(out) >= limit:
                break
        return out

    @lru_cache(maxsize=16)
    def _load(self, symbol: str) -> pl.DataFrame:
        path = self.dir / f"{symbol}.csv"
        if not path.exists():
            return pl.DataFrame()
        lo, hi = self.session
        return (
            pl.scan_csv(path, has_header=False, new_columns=self._COLS,
                        schema_overrides={"date": pl.Int32, "time": pl.Utf8,
                                          "price": pl.Float64, "volume": pl.Int64,
                                          "oi": pl.Int64})
            .with_columns(ts=(pl.col("date").cast(pl.Utf8) + " " + pl.col("time"))
                          .str.to_datetime("%Y%m%d %H:%M:%S"))
            .filter((pl.col("time") >= lo) & (pl.col("time") <= hi))
            .select("ts", "date", "price", "volume", "oi")
            .collect()
        )

    def available_dates(self, symbol: str) -> list[str]:
        df = self._load(symbol)
        if df.height == 0:
            return []
        return [dt.datetime.strptime(str(d), "%Y%m%d").strftime("%Y-%m-%d")
                for d in df.get_column("date").unique().sort().to_list()]

    def load_ticks(self, symbol, start=None, end=None) -> pl.DataFrame:
        df = self._load(symbol)
        if df.height == 0:
            return df
        if start:
            df = df.filter(pl.col("date") >= int(start.replace("-", "")))
        if end:
            df = df.filter(pl.col("date") <= int(end.replace("-", "")))
        return df.select("ts", "price", "volume", "oi")


# --------------------------------------------------- generic OHLCV CSVs --------
class OHLCVCsvSource(DataSource):
    capability = "bar"
    _TS = ["datetime", "timestamp", "date", "time", "ts"]

    def __init__(self, id: str, directory: str):
        self.id = id
        self.label = "OHLCV CSV (bar)"
        self.dir = resolve_path(directory)

    def list_symbols(self, q: str = "", limit: int = 500) -> list[dict]:
        if not self.dir.exists():
            return []
        out = []
        ql = q.lower()
        for p in sorted(self.dir.glob("*.csv")):
            sym = p.stem
            if ql and ql not in sym.lower():
                continue
            out.append({"id": sym, "label": sym, "meta": {"size": p.stat().st_size}})
            if len(out) >= limit:
                break
        return out

    @lru_cache(maxsize=32)
    def _load(self, symbol: str) -> pl.DataFrame:
        if not self.dir.exists():
            return pl.DataFrame()
        path = self.dir / f"{symbol}.csv"
        if not path.exists():
            return pl.DataFrame()
        try:
            df = pl.read_csv(path, try_parse_dates=True)
        except Exception as e:  # noqa: BLE001 - malformed / unreadable CSV
            raise ValueError(f"could not read {symbol}.csv: {e}")
        if df.height == 0 or not df.columns:
            return pl.DataFrame()
        cols = {c.lower(): c for c in df.columns}
        tcol = next((cols[c] for c in self._TS if c in cols), df.columns[0])

        def pick(name):
            return cols.get(name)
        o, h, l, c, v = (pick("open"), pick("high"), pick("low"),
                         pick("close"), pick("volume"))
        if not all([o, h, l, c]):
            raise ValueError(f"{symbol}.csv must have open/high/low/close columns")
        out = df.select(
            ts=pl.col(tcol), open=pl.col(o), high=pl.col(h),
            low=pl.col(l), close=pl.col(c),
            volume=(pl.col(v) if v else pl.lit(0)),
        )
        if out.schema["ts"] != pl.Datetime:
            out = out.with_columns(ts=pl.col("ts").cast(pl.Utf8).str.to_datetime(strict=False))
        return out.drop_nulls("ts").sort("ts").with_columns(
            pl.col("open", "high", "low", "close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
        )

    def available_dates(self, symbol: str) -> list[str]:
        df = self._load(symbol)
        if df.height == 0:
            return []
        return [d.strftime("%Y-%m-%d")
                for d in df.get_column("ts").dt.date().unique().sort().to_list()]

    def load_bars(self, symbol, interval_sec, start=None, end=None) -> pl.DataFrame:
        df = self._load(symbol)
        if df.height == 0:
            return df
        if start:
            df = df.filter(pl.col("ts").dt.date() >= dt.date.fromisoformat(start))
        if end:
            df = df.filter(pl.col("ts").dt.date() <= dt.date.fromisoformat(end))
        return _resample_bars(df, interval_sec)


# ------------------------------------------------------- Yahoo Finance ---------
_YF_INTERVAL = {60: "1m", 120: "2m", 300: "5m", 900: "15m", 1800: "30m",
                3600: "60m", 86400: "1d", 604800: "1wk"}
_YF_EXAMPLES = [("^NSEI", "NIFTY 50 index"), ("^NSEBANK", "Bank Nifty"),
                ("RELIANCE.NS", "Reliance"), ("AAPL", "Apple"),
                ("BTC-USD", "Bitcoin"), ("ETH-USD", "Ethereum"),
                ("^GSPC", "S&P 500"), ("TSLA", "Tesla")]


class YahooSource(DataSource):
    capability = "bar"

    def __init__(self, id: str):
        self.id = id
        self.label = "Yahoo Finance (bar)"

    def list_symbols(self, q: str = "", limit: int = 50) -> list[dict]:
        out = [{"id": t, "label": f"{t} — {name}", "meta": {}} for t, name in _YF_EXAMPLES]
        if q:
            ql = q.lower()
            out = [s for s in out if ql in s["id"].lower() or ql in s["label"].lower()]
            # allow typing any custom ticker
            if not any(s["id"].lower() == ql for s in out):
                out = [{"id": q.upper(), "label": f"{q.upper()} — custom ticker", "meta": {}}] + out
        return out[:limit]

    def available_dates(self, symbol: str) -> list[str]:
        return []   # continuous; the chart loads a range

    def load_bars(self, symbol, interval_sec, start=None, end=None) -> pl.DataFrame:
        try:
            import yfinance as yf
        except Exception as e:  # noqa: BLE001 - yfinance not installed
            raise ValueError(f"Yahoo source unavailable: {e}")
        iv = _YF_INTERVAL.get(interval_sec, "1d")
        kw = {}
        if iv in ("1d", "1wk"):       # daily / weekly: long history
            kw = ({"start": start or "2010-01-01", "end": end} if (start or end)
                  else {"period": "10y" if iv == "1wk" else "5y"})
        else:
            kw = {"period": "60d"}    # Yahoo intraday is limited to ~60 days
        try:
            # never let a network/library failure crash the process — surface a clean error
            raw = yf.download(symbol, interval=iv, auto_adjust=False, progress=False, **kw)
        except Exception as e:  # noqa: BLE001 - offline / bad ticker / API change
            raise ValueError(f"Yahoo fetch failed for '{symbol}': {e}")
        if raw is None or len(raw) == 0:
            return pl.DataFrame()
        try:
            raw = raw.reset_index()
            raw.columns = [(c[0] if isinstance(c, tuple) else c) for c in raw.columns]
            tcol = "Datetime" if "Datetime" in raw.columns else "Date"
            out = pl.from_pandas(raw[[tcol, "Open", "High", "Low", "Close", "Volume"]]).rename(
                {tcol: "ts", "Open": "open", "High": "high", "Low": "low",
                 "Close": "close", "Volume": "volume"})
            return out.with_columns(
                ts=pl.col("ts").cast(pl.Datetime),
                volume=pl.col("volume").cast(pl.Float64)).sort("ts")
        except Exception as e:  # noqa: BLE001 - unexpected Yahoo response shape
            raise ValueError(f"Yahoo returned an unexpected response for '{symbol}': {e}")


# ----------------------------------------------------------- registry ---------
def _data_cfg() -> dict:
    raw = load_settings().raw
    if "data" in raw:
        return raw["data"]
    # back-compat default: the original NIFTY tick source
    return {"active": "nifty_options", "sources": {
        "nifty_options": {"type": "nifty_option_csv",
                          "dir": raw["paths"]["raw_csv_dir"]}}}


def list_sources() -> list[dict]:
    cfg = _data_cfg()
    out = []
    for sid, sc in cfg["sources"].items():
        out.append(get_source(sid).info())
    return out


@lru_cache(maxsize=8)
def get_source(source_id: str | None = None) -> DataSource:
    cfg = _data_cfg()
    sid = source_id or cfg.get("active", "nifty_options")
    sc = cfg["sources"].get(sid)
    if sc is None:
        raise ValueError(f"unknown data source '{sid}'")
    t = sc["type"]
    if t == "nifty_option_csv":
        return NiftyOptionCSVSource(sid, sc["dir"], sc.get("session"))
    if t == "ohlcv_csv":
        return OHLCVCsvSource(sid, sc["dir"])
    if t == "yahoo":
        return YahooSource(sid)
    raise ValueError(f"unknown source type '{t}'")


def default_source_id() -> str:
    return _data_cfg().get("active", "nifty_options")
