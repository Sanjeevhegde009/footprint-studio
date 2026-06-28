"""Stage 6 — expiry-level walk-forward splits.

Splits are by whole expiry-DAYS, chronologically — never random. Because every
label horizon (<=25 min) lives entirely within one expiry-day session, a
training day's labels can never overlap a test day, so cross-day purging is
unnecessary; an optional embargo of whole expiries is supported for extra
safety. The final ``n_lockbox`` expiries are held out untouched for the single
end-of-process report.
"""
from __future__ import annotations

import glob

from nifty_gamma.config import Settings


def chronological_expiries(settings: Settings, label_ver: int) -> list[str]:
    root = settings.lake.features / f"v{label_ver}"
    codes = [f.split("=")[1].split(".")[0]
             for f in glob.glob(str(root / "expiry=*.parquet"))]
    return sorted(codes)


def split_lockbox(expiries: list[str], n_lockbox: int) -> tuple[list[str], list[str]]:
    if n_lockbox <= 0:
        return expiries, []
    return expiries[:-n_lockbox], expiries[-n_lockbox:]


def walk_forward(dev_expiries: list[str], min_train: int, test_size: int,
                 embargo: int = 0) -> list[tuple[list[str], list[str]]]:
    """Expanding-window walk-forward over the dev expiries."""
    splits = []
    i = min_train
    n = len(dev_expiries)
    while i < n:
        train_end = i - embargo
        if train_end < min_train:
            train_end = i
        train = dev_expiries[:train_end]
        test = dev_expiries[i:i + test_size]
        if not test:
            break
        splits.append((train, test))
        i += test_size
    return splits
