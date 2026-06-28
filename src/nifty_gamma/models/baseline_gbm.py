"""Stage 7 — baseline LightGBM: blast classifier + duration regressor.

Pipeline (strictly out-of-sample, decisions made on economics not AUC):
  1. Hold out the last ``n_lockbox`` expiries (untouched until the final report).
  2. Walk-forward over the dev expiries -> pooled OOS probabilities.
  3. Choose the probability threshold that maximises the OOS backtest Sortino
     (subject to a minimum trade count) -- the threshold is an economic choice.
  4. Retrain on ALL dev expiries, predict the lockbox, apply the chosen
     threshold, backtest -> the single honest performance number.

Class imbalance is handled with ``scale_pos_weight`` (no naive oversampling,
which would break temporal structure).
"""
from __future__ import annotations

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier, LGBMRegressor

from nifty_gamma.backtest.engine import simulate
from nifty_gamma.backtest.metrics import compute_metrics, format_metrics
from nifty_gamma.config import Settings, load_settings, load_labeling
from nifty_gamma.cv.walkforward import (
    chronological_expiries, split_lockbox, walk_forward,
)
from nifty_gamma.features.build_features import FEATURE_COLS, load_feature_matrix

CLF_PARAMS = dict(
    n_estimators=300, learning_rate=0.03, num_leaves=31, max_depth=-1,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_child_samples=60, reg_lambda=2.0, reg_alpha=0.0,
    n_jobs=-1, verbosity=-1,
)
REG_PARAMS = dict(
    n_estimators=200, learning_rate=0.05, num_leaves=15, max_depth=-1,
    min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    n_jobs=-1, verbosity=-1,
)


TARGET = "y_onset"  # train to predict the blast ONSET, not "blast in progress"


# ---- feature ablation support -------------------------------------------------
MOMENTUM = {"ret_1", "ret_3", "ret_5", "mom_10", "accel_3", "ema_gap",
            "spot_ret_3", "spot_ret_5", "spot_accel", "sm_intramin_ret",
            "cvd_slope_5"}
ACTIVE_FEATURES = list(FEATURE_COLS)   # set by run() per ablation mode
ROW_FILTER = None                      # optional polars expr applied to matrices


def set_feature_mode(mode: str) -> None:
    global ACTIVE_FEATURES
    if mode == "all":
        ACTIVE_FEATURES = list(FEATURE_COLS)
    elif mode == "noprice":   # drop momentum/price; keep flow, OI, vol, structure
        ACTIVE_FEATURES = [c for c in FEATURE_COLS if c not in MOMENTUM]
    else:
        raise ValueError(mode)


def _xy(df: pl.DataFrame):
    X = df.select([pl.col(c).cast(pl.Float64) for c in ACTIVE_FEATURES]).to_numpy()
    y = df.get_column(TARGET).to_numpy()
    return X, y


def _fit_classifier(train: pl.DataFrame) -> LGBMClassifier:
    X, y = _xy(train)
    pos = max(int(y.sum()), 1)
    neg = len(y) - pos
    clf = LGBMClassifier(scale_pos_weight=neg / pos, **CLF_PARAMS)
    clf.fit(X, y)
    return clf


def _fit_duration(train: pl.DataFrame) -> LGBMRegressor | None:
    pos = train.filter(pl.col(TARGET) == 1)
    if pos.height < 50:
        return None
    Xp = pos.select([pl.col(c).cast(pl.Float64) for c in ACTIVE_FEATURES]).to_numpy()
    yp = pos.get_column("duration").to_numpy()
    reg = LGBMRegressor(**REG_PARAMS)
    reg.fit(Xp, yp)
    return reg


def predictions_to_triggers(pred: pl.DataFrame, thr: float) -> pl.DataFrame:
    """One trigger per (expiry, ts): the highest-proba ATM contract above thr."""
    cand = pred.filter(pl.col("proba") >= thr)
    if cand.height == 0:
        return cand
    cand = (
        cand.sort(["expiry", "ts", "proba"], descending=[False, False, True])
        .group_by(["expiry", "ts"], maintain_order=True)
        .first()
    )
    return cand.select("expiry", "ts", "strike", "right",
                       pl.col("pred_duration").round().cast(pl.Int64))


def random_benchmark(expiries: list[str], settings: Settings,
                     per_expiry: int = 20, seed: int = 0) -> dict:
    """Random long ATM trades on the SAME expiries — the live benchmark to beat."""
    import glob as _glob
    rng = np.random.default_rng(seed)
    rows = []
    for code in expiries:
        f = settings.lake.spot / f"expiry={code}.parquet"
        if not f.exists():
            continue
        sp = pl.read_parquet(f).filter(pl.col("valid"))
        if sp.height < 40:
            continue
        sp = sp.head(sp.height - 30)
        pick = sp.sample(n=min(per_expiry, sp.height), seed=int(rng.integers(0, 1_000_000)))
        for r in pick.iter_rows(named=True):
            atm = int(round(r["spot"] / 50.0) * 50)
            rows.append({"expiry": code, "ts": r["ts"], "strike": atm,
                         "right": "CE" if rng.random() < 0.5 else "PE",
                         "pred_duration": None})
    trig = pl.DataFrame(rows)
    trades = simulate(trig, settings)
    return compute_metrics(trades)


def _load(settings: Settings, label_ver: int, expiries: list[str]) -> pl.DataFrame:
    df = load_feature_matrix(settings, label_ver, expiries)
    if df.height and ROW_FILTER is not None:
        df = df.filter(ROW_FILTER)
    return df


def walk_forward_oos(dev: list[str], settings: Settings, label_ver: int) -> pl.DataFrame:
    cvc = settings.cv
    splits = walk_forward(dev, int(cvc["min_train_expiries"]),
                          int(cvc["test_expiries_per_fold"]),
                          int(cvc["embargo_days"]))
    out = []
    for k, (train_e, test_e) in enumerate(splits, 1):
        train = _load(settings, label_ver, train_e)
        test = _load(settings, label_ver, test_e)
        if train.height == 0 or test.height == 0:
            continue
        clf = _fit_classifier(train)
        reg = _fit_duration(train)
        Xt, _ = _xy(test)
        proba = clf.predict_proba(Xt)[:, 1]
        pdur = reg.predict(Xt) if reg is not None else np.full(len(proba), 12.0)
        out.append(
            test.select("expiry", "ts", "strike", "right", pl.col(TARGET).alias("y")).with_columns(
                proba=pl.Series(proba), pred_duration=pl.Series(pdur)
            )
        )
    return pl.concat(out) if out else pl.DataFrame()


def choose_threshold(oos: pl.DataFrame, settings: Settings,
                     min_trades: int = 20) -> tuple[float, dict]:
    best = (None, None, -1e9)
    grid = np.round(np.arange(0.30, 0.951, 0.05), 2)
    rows = []
    for thr in grid:
        trig = predictions_to_triggers(oos, float(thr))
        if trig.height == 0:
            continue
        trades = simulate(trig, settings)
        m = compute_metrics(trades)
        if m.get("n_trades", 0) == 0:
            continue
        score = m["sortino_trade"] if m["n_trades"] >= min_trades else -1e9
        rows.append((float(thr), m["n_trades"], m["avg_ret"], m["sortino_trade"],
                     m["sortino_daily"]))
        if np.isfinite(score) and score > best[2]:
            best = (float(thr), m, score)
    print("  thr   trades  avg_ret  sortino_tr  sortino_day")
    for r in rows:
        print(f"  {r[0]:.2f}  {r[1]:5d}  {r[2]:7.2%}  {r[3]:9.3f}  {r[4]:9.3f}")
    return best[0], best[1]


def run(settings: Settings | None = None, feature_mode: str = "all",
        afternoon_from: int | None = None) -> dict:
    global ROW_FILTER
    settings = settings or load_settings()
    set_feature_mode(feature_mode)
    ROW_FILTER = (pl.col("min_of_day") >= afternoon_from) if afternoon_from else None
    label_ver = load_labeling()["version"]
    expiries = chronological_expiries(settings, label_ver)
    dev, lockbox = split_lockbox(expiries, int(settings.cv["n_lockbox_expiries"]))
    print(f"ABLATION: feature_mode={feature_mode} ({len(ACTIVE_FEATURES)} feats) "
          f"afternoon_from={afternoon_from}")
    print(f"dev expiries: {len(dev)}  lockbox: {len(lockbox)} ({lockbox[0]}..{lockbox[-1]})")

    print("\n[1] Walk-forward OOS on dev ...")
    oos = walk_forward_oos(dev, settings, label_ver)
    print(f"  pooled OOS rows: {oos.height}, positives ({TARGET}): {int(oos['y'].sum())}")

    print("\n[2] Threshold selection on dev OOS (maximise Sortino) ...")
    thr, dev_m = choose_threshold(oos, settings)
    if thr is None:
        print("  no threshold produced enough trades — model has no edge at these settings.")
        return {}
    print(f"\n  chosen threshold = {thr}")
    print("  dev OOS performance at chosen threshold:")
    print(format_metrics(dev_m))

    print("\n[3] Retrain on all dev, evaluate LOCKBOX ...")
    train_all = _load(settings, label_ver, dev)
    lb = _load(settings, label_ver, lockbox)
    clf = _fit_classifier(train_all)
    reg = _fit_duration(train_all)
    Xlb, _ = _xy(lb)
    proba = clf.predict_proba(Xlb)[:, 1]
    pdur = reg.predict(Xlb) if reg is not None else np.full(len(proba), 12.0)
    lb_pred = lb.select("expiry", "ts", "strike", "right", pl.col(TARGET).alias("y")).with_columns(
        proba=pl.Series(proba), pred_duration=pl.Series(pdur)
    )
    lb_trig = predictions_to_triggers(lb_pred, thr)
    lb_trades = simulate(lb_trig, settings)
    lb_m = compute_metrics(lb_trades)
    print(f"  lockbox triggers: {lb_trig.height}")
    print("  LOCKBOX (true out-of-sample) performance:")
    print(format_metrics(lb_m))
    if lb_trades.height:
        print("  exit reasons:", dict(lb_trades.group_by("reason").len().iter_rows()))
        per_exp = lb_trades.group_by("expiry").agg(
            n=pl.len(), pnl=pl.col("pnl").sum(), ret=pl.col("ret").mean()
        ).sort("expiry")
        print("  per-expiry:", per_exp.to_dicts())

    print("\n[4] RANDOM benchmark on the SAME lockbox expiries (must be beaten):")
    rm = random_benchmark(lockbox, settings)
    print(format_metrics(rm))
    print(
        f"\n  >>> MODEL vs RANDOM (lockbox): "
        f"Sortino_trade {lb_m.get('sortino_trade', float('nan')):.3f} "
        f"vs {rm.get('sortino_trade', float('nan')):.3f} | "
        f"avg_ret {lb_m.get('avg_ret', float('nan')):.2%} "
        f"vs {rm.get('avg_ret', float('nan')):.2%}"
    )

    # feature importance (final model)
    imp = sorted(zip(ACTIVE_FEATURES, clf.feature_importances_), key=lambda x: -x[1])
    print("\n  top features:", [f"{n}:{v}" for n, v in imp[:12]])
    return {"threshold": thr, "dev": dev_m, "lockbox": lb_m, "random_lockbox": rm}


if __name__ == "__main__":
    import typer

    def main(feature_mode: str = "all", afternoon_from: int = 0) -> None:
        run(load_settings(), feature_mode=feature_mode,
            afternoon_from=(afternoon_from or None))

    typer.run(main)
