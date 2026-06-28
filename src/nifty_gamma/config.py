"""Configuration loading.

Loads ``config/settings.yaml`` and ``config/labeling.yaml`` into plain dicts
and exposes resolved ``Path`` objects for every lake sub-directory. Kept
deliberately simple (dict-based) so any stage can read it without ceremony;
pydantic is reserved for places where validation actually buys us something.
"""
from __future__ import annotations

import datetime as dt
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

# Repo root = two levels up from this file (src/nifty_gamma/config.py -> repo)
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def resolve_path(value: str | os.PathLike) -> Path:
    """Resolve a configured path: expand ``${VAR}`` / ``${VAR:-default}`` from the
    environment and ``~``, then make any relative path relative to the repo root.

    This keeps ``settings.yaml`` free of machine-specific absolute paths: defaults
    are repo-relative (so a fresh clone just works) and each can be overridden with
    an env var (e.g. ``NIFTY_RAW_CSV_DIR``) without editing the file.
    """
    s = _ENV_RE.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), str(value))
    p = Path(s).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)

# Load API keys from .env (if present) into the environment once, at import.
try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except Exception:  # pragma: no cover - dotenv optional
    pass


@dataclass(frozen=True)
class LakePaths:
    """Resolved locations of every artifact directory in the parquet lake."""

    root: Path
    ticks: Path
    bars_min: Path
    bars_sec: Path
    spot: Path
    labels: Path
    features: Path
    registry: Path  # contract registry parquet

    @classmethod
    def from_root(cls, root: Path) -> "LakePaths":
        root = Path(root)
        return cls(
            root=root,
            ticks=root / "ticks",
            bars_min=root / "bars" / "min",
            bars_sec=root / "bars" / "sec",
            spot=root / "spot",
            labels=root / "labels",
            features=root / "features",
            registry=root / "registry.parquet",
        )

    def mkdirs(self) -> None:
        for p in (self.ticks, self.bars_min, self.bars_sec, self.spot,
                  self.labels, self.features):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    raw: dict
    lake: LakePaths
    raw_csv_dir: Path
    reports_dir: Path

    # convenience accessors -------------------------------------------------
    @property
    def session(self) -> dict:
        return self.raw["session"]

    @property
    def universe(self) -> dict:
        return self.raw["universe"]

    @property
    def costs(self) -> dict:
        return self.raw["costs"]

    @property
    def parity(self) -> dict:
        return self.raw["parity"]

    @property
    def cv(self) -> dict:
        return self.raw["cv"]

    def session_time(self, key: str) -> dt.time:
        return dt.time.fromisoformat(self.raw["session"][key])


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    raw = yaml.safe_load((CONFIG_DIR / "settings.yaml").read_text())
    lake = LakePaths.from_root(resolve_path(raw["paths"]["lake_dir"]))
    return Settings(
        raw=raw,
        lake=lake,
        raw_csv_dir=resolve_path(raw["paths"]["raw_csv_dir"]),
        reports_dir=resolve_path(raw["paths"]["reports_dir"]),
    )


@lru_cache(maxsize=1)
def load_labeling() -> dict:
    return yaml.safe_load((CONFIG_DIR / "labeling.yaml").read_text())


def labeling_version() -> int:
    return int(load_labeling()["version"])
