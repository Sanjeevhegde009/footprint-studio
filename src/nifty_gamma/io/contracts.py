"""Stage 0 — contract metadata & calendars.

Parses the option-chain filenames ``NIFTY{YYMMDD}{STRIKE}{CE|PE}.csv`` into a
typed registry. ``YYMMDD`` is the EXPIRY date (each file is one contract's full
life). The middle is the strike. We do *not* assume fixed strike width — we
strip the known prefix/suffix and split the first 6 chars as the expiry.

Also classifies each expiry as weekly vs monthly (monthly = last expiry of its
calendar month) and provides session-time helpers.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl

_FILENAME_RE = re.compile(r"^NIFTY(\d{6})(\d+)(CE|PE)\.csv$")


@dataclass(frozen=True)
class Contract:
    expiry: dt.date
    strike: int
    right: str  # "CE" or "PE"
    filename: str

    @property
    def expiry_code(self) -> str:
        return self.expiry.strftime("%Y%m%d")


def parse_contract_filename(name: str) -> Contract | None:
    """Parse a single filename. Returns None if it does not match the pattern."""
    m = _FILENAME_RE.match(name)
    if m is None:
        return None
    yymmdd, strike, right = m.groups()
    year = 2000 + int(yymmdd[0:2])
    month = int(yymmdd[2:4])
    day = int(yymmdd[4:6])
    try:
        expiry = dt.date(year, month, day)
    except ValueError:
        return None
    return Contract(expiry=expiry, strike=int(strike), right=right, filename=name)


def scan_contracts(raw_csv_dir: Path) -> list[Contract]:
    """Parse every CSV filename in the raw directory into a Contract."""
    raw_csv_dir = Path(raw_csv_dir)
    contracts: list[Contract] = []
    for p in raw_csv_dir.iterdir():
        if p.suffix != ".csv":
            continue
        c = parse_contract_filename(p.name)
        if c is not None:
            contracts.append(c)
    return contracts


def classify_expiries(expiries: list[dt.date]) -> dict[dt.date, str]:
    """Monthly = the last expiry within each (year, month); everything else weekly."""
    by_month: dict[tuple[int, int], dt.date] = {}
    for e in expiries:
        key = (e.year, e.month)
        if key not in by_month or e > by_month[key]:
            by_month[key] = e
    monthlies = set(by_month.values())
    return {e: ("monthly" if e in monthlies else "weekly") for e in set(expiries)}


def build_registry(raw_csv_dir: Path, with_filesize: bool = True) -> pl.DataFrame:
    """One row per contract file: expiry, strike, right, kind, path, file size.

    Cheap — reads filenames and (optionally) ``stat`` sizes only, never opens
    the CSVs. The expensive row-count / trade-date scan lives in Stage 1.
    """
    raw_csv_dir = Path(raw_csv_dir)
    contracts = scan_contracts(raw_csv_dir)
    expiries = [c.expiry for c in contracts]
    kind = classify_expiries(expiries)

    rows = []
    for c in contracts:
        path = raw_csv_dir / c.filename
        size = path.stat().st_size if with_filesize else None
        rows.append(
            {
                "filename": c.filename,
                "path": str(path),
                "expiry": c.expiry,
                "strike": c.strike,
                "right": c.right,
                "expiry_kind": kind[c.expiry],
                "file_size": size,
            }
        )
    df = pl.DataFrame(rows).sort(["expiry", "strike", "right"])
    return df


def expiry_list(registry: pl.DataFrame) -> list[dt.date]:
    """Sorted unique expiry dates present in the registry."""
    return sorted(registry.get_column("expiry").unique().to_list())


if __name__ == "__main__":  # quick manual check
    import typer

    from nifty_gamma.config import load_settings

    def main(limit: int = 10) -> None:
        s = load_settings()
        reg = build_registry(s.raw_csv_dir)
        print(reg.head(limit))
        exps = expiry_list(reg)
        print(f"\n{len(reg)} contracts across {len(exps)} expiries")
        print(f"expiries: {exps[0]} .. {exps[-1]}")
        kinds = reg.group_by("expiry_kind").len().sort("expiry_kind")
        print(kinds)

    typer.run(main)
