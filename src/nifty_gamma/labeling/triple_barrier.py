"""Stage 4 — gamma-blast labeling (the crux).

Two layers, both LOOK-AHEAD by construction (labels may see the future; FEATURES
never do — they live in a physically separate module and are tested for leakage).

Layer A — underlying blast regime (triple barrier on the synthetic spot)
    For each minute t we set symmetric horizontal barriers at ±k·σ_t·√H (a
    k-sigma move at horizon H) and a vertical barrier at t+H. The first barrier
    touched gives the blast DIRECTION and DURATION (minutes-to-touch). A
    max-adverse-excursion (MAE) filter keeps only *clean* explosive runs (the
    path must not retrace more than m·barrier against the eventual direction).

Layer B — tradable option target (what the model predicts)
    For each ATM-band contract and minute t, ``y_entry = 1`` iff a clean,
    favorable Layer-A blast is in force (CE↔up, PE↔down), the option is
    tradable (was_traded, premium ≥ floor) and its own forward premium still has
    ≥ ``option_return_gate`` upside over the horizon. The ``duration`` target =
    minutes to the option's premium peak (the exit-timing signal).

Because the gate requires *remaining* forward upside, a contract is labelled
positive only while the explosive move still pays a buyer — late-in-the-run
minutes (upside exhausted) fall back to 0, which is exactly the entry behaviour
we want.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit

from nifty_gamma.config import Settings, load_settings, load_labeling


@njit(cache=True)
def _triple_barrier(spot: np.ndarray, sigma: np.ndarray, k: float, H: int,
                    m: float, min_run: int):
    """Per-minute first-touch barrier on the spot.

    Returns (direction[-1/0/1], duration[min], clean[0/1]).
    """
    n = spot.shape[0]
    direction = np.zeros(n, dtype=np.int64)
    duration = np.zeros(n, dtype=np.int64)
    clean = np.zeros(n, dtype=np.int64)
    for t in range(n):
        base = spot[t]
        if base <= 0.0 or np.isnan(base) or np.isnan(sigma[t]):
            duration[t] = H
            continue
        barrier = k * sigma[t] * np.sqrt(H)
        if barrier <= 0.0:
            duration[t] = H
            continue
        up = barrier
        dn = -barrier
        run_min = 0.0
        run_max = 0.0
        hit = 0
        hit_s = H
        end = t + H
        if end >= n:
            end = n - 1
        for s in range(t + 1, end + 1):
            r = spot[s] / base - 1.0
            if r < run_min:
                run_min = r
            if r > run_max:
                run_max = r
            if r >= up:
                hit = 1
                hit_s = s - t
                # MAE = worst adverse excursion before the touch
                is_clean = (run_min > -m * barrier) and (hit_s >= min_run)
                clean[t] = 1 if is_clean else 0
                break
            if r <= dn:
                hit = -1
                hit_s = s - t
                is_clean = (run_max < m * barrier) and (hit_s >= min_run)
                clean[t] = 1 if is_clean else 0
                break
        direction[t] = hit
        duration[t] = hit_s
    return direction, duration, clean


@njit(cache=True)
def _fwd_option_stats(close: np.ndarray, H: int):
    """Forward max/min premium return and minutes-to-peak over (t, t+H]."""
    n = close.shape[0]
    fwd_max = np.zeros(n)
    fwd_min = np.zeros(n)
    t_peak = np.zeros(n, dtype=np.int64)
    for t in range(n):
        base = close[t]
        if base <= 0.0 or np.isnan(base):
            continue
        mx = 0.0
        mn = 0.0
        tp = 0
        end = t + H
        if end >= n:
            end = n - 1
        for s in range(t + 1, end + 1):
            r = close[s] / base - 1.0
            if r > mx:
                mx = r
                tp = s - t
            if r < mn:
                mn = r
        fwd_max[t] = mx
        fwd_min[t] = mn
        t_peak[t] = tp
    return fwd_max, fwd_min, t_peak


def _spot_labels(expiry_code: str, settings: Settings, cfg: dict) -> pl.DataFrame:
    """Layer A: triple-barrier blast regime on the synthetic spot."""
    a = cfg["layer_a"]
    sp = pl.read_parquet(settings.lake.spot / f"expiry={expiry_code}.parquet").sort("ts")
    sp = sp.with_columns(
        ret=pl.col("spot").log().diff()
    ).with_columns(
        sigma=pl.col("ret").ewm_std(span=a["vol_ewma_span_min"], min_samples=5)
    ).with_columns(
        sigma=pl.col("sigma").fill_null(a["vol_floor_bps"] / 1e4).clip(
            lower_bound=a["vol_floor_bps"] / 1e4
        )
    )
    spot = sp.get_column("spot").to_numpy().astype(np.float64)
    sigma = sp.get_column("sigma").to_numpy().astype(np.float64)
    direction, duration, clean = _triple_barrier(
        spot, sigma, float(a["barrier_k"]), int(a["horizon_min"]),
        float(a["mae_filter_m"]), int(a["min_run_min"]),
    )
    return sp.select("ts", "spot", "atm_strike", "sigma").with_columns(
        blast_dir=pl.Series(direction),
        blast_dur=pl.Series(duration),
        blast_clean=pl.Series(clean).cast(pl.Boolean),
    )


def build_labels_for_expiry(expiry_code: str, settings: Settings, cfg: dict) -> pl.DataFrame:
    a, b = cfg["layer_a"], cfg["layer_b"]
    H = int(a["horizon_min"])
    band_pct = float(settings.universe["atm_band_pct"])
    gate = float(b["option_return_gate"])
    min_prem = float(b["min_premium"])
    dur_cap = int(b["duration_cap_min"])

    spot_lab = _spot_labels(expiry_code, settings, cfg)
    # blast ONSET: first minute of a clean-blast episode (and the minute after),
    # so a trade can be entered as the move BEGINS rather than mid-run.
    spot_lab = (
        spot_lab.with_columns(
            active=(pl.col("blast_clean") & (pl.col("blast_dir") != 0))
        )
        .with_columns(
            prev_active=pl.col("active").shift(1).fill_null(False),
            prev_dir=pl.col("blast_dir").shift(1).fill_null(0),
        )
        .with_columns(
            onset=(
                pl.col("active")
                & ((~pl.col("prev_active")) | (pl.col("blast_dir") != pl.col("prev_dir")))
            )
        )
        .with_columns(
            onset_win=(pl.col("onset") | pl.col("onset").shift(1).fill_null(False))
        )
        .drop("active", "prev_active", "prev_dir")
    )

    min_root = settings.lake.bars_min
    parts = []
    for right in ("CE", "PE"):
        leg_dir = min_root / f"expiry={expiry_code}" / f"right={right}"
        if not leg_dir.exists():
            continue
        bars = pl.read_parquet(leg_dir / "*.parquet").select(
            "ts", "strike", "right", "close", "was_traded"
        )
        parts.append(bars)
    if not parts:
        return pl.DataFrame()
    bars = pl.concat(parts)

    # forward option stats per contract
    out_rows = []
    for (strike, right), g in bars.sort("ts").group_by(["strike", "right"], maintain_order=True):
        g = g.sort("ts")
        close = g.get_column("close").to_numpy().astype(np.float64)
        fwd_max, fwd_min, t_peak = _fwd_option_stats(close, H)
        out_rows.append(
            g.with_columns(
                fwd_max_ret=pl.Series(fwd_max),
                fwd_min_ret=pl.Series(fwd_min),
                t_peak=pl.Series(t_peak),
            )
        )
    opt = pl.concat(out_rows)

    # join underlying regime and assemble Layer-B target
    df = opt.join(spot_lab, on="ts", how="left").with_columns(
        moneyness=((pl.col("strike") - pl.col("spot")) / pl.col("spot")),
    ).with_columns(
        is_atm=(pl.col("strike") - pl.col("spot")).abs() <= (band_pct * pl.col("spot")),
        favorable=(
            ((pl.col("right") == "CE") & (pl.col("blast_dir") == 1))
            | ((pl.col("right") == "PE") & (pl.col("blast_dir") == -1))
        ),
    ).with_columns(
        y_entry=(
            pl.col("blast_clean")
            & pl.col("favorable")
            & pl.col("is_atm")
            & pl.col("was_traded")
            & (pl.col("close") >= min_prem)
            & (pl.col("fwd_max_ret") >= gate)
        ).cast(pl.Int8),
        y_onset=(
            pl.col("onset_win")
            & pl.col("favorable")
            & pl.col("is_atm")
            & pl.col("was_traded")
            & (pl.col("close") >= min_prem)
            & (pl.col("fwd_max_ret") >= gate)
        ).cast(pl.Int8),
        duration=pl.col("t_peak").clip(upper_bound=dur_cap),
        expiry=pl.lit(expiry_code),
    )
    return df.select(
        "expiry", "ts", "strike", "right", "close", "was_traded", "is_atm",
        "moneyness", "spot", "atm_strike", "blast_dir", "blast_dur", "blast_clean",
        "favorable", "fwd_max_ret", "fwd_min_ret", "t_peak", "duration",
        "y_entry", "y_onset",
    )


def build_all_labels(settings: Settings | None = None) -> int:
    settings = settings or load_settings()
    cfg = load_labeling()
    ver = cfg["version"]
    out_root = settings.lake.labels / f"v{ver}"
    out_root.mkdir(parents=True, exist_ok=True)

    spot_files = sorted(settings.lake.spot.glob("expiry=*.parquet"))
    n = 0
    tot_pos = 0
    tot_atm = 0
    for f in spot_files:
        code = f.stem.split("=")[1]
        df = build_labels_for_expiry(code, settings, cfg)
        if df.height == 0:
            continue
        df.write_parquet(out_root / f"expiry={code}.parquet")
        atm = df.filter(pl.col("is_atm"))
        pos = int(df.get_column("y_entry").sum())
        tot_pos += pos
        tot_atm += atm.height
        n += 1
        print(
            f"  {code}: rows={df.height} atm={atm.height} y=1:{pos} "
            f"({pos / max(atm.height,1):.2%} of atm)"
        )
    print(
        f"\nLabels v{ver}: {n} expiries -> {out_root}\n"
        f"  total ATM option-minutes={tot_atm:,}  positive={tot_pos:,} "
        f"({tot_pos / max(tot_atm,1):.2%})"
    )
    return n


if __name__ == "__main__":
    import typer

    def main(expiry: str = "") -> None:
        s = load_settings()
        cfg = load_labeling()
        if expiry:
            code = expiry.replace("-", "")
            df = build_labels_for_expiry(code, s, cfg)
            atm = df.filter(pl.col("is_atm"))
            print(atm.filter(pl.col("y_entry") == 1).head(8))
            print("blast minutes (spot):",
                  df.select("ts", "blast_dir", "blast_clean").unique().filter(
                      pl.col("blast_clean")).height)
            print(f"ATM rows={atm.height} positives={atm['y_entry'].sum()}")
        else:
            build_all_labels(s)

    typer.run(main)
