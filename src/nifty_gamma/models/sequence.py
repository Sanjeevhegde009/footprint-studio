"""Stage 8 — causal sequence model (GRU) over multi-minute feature windows.

Tests whether the TEMPORAL SHAPE of the run-up (last K minutes of the causal
feature vector) carries onset signal that the point-in-time LightGBM misses.
Strictly causal (unidirectional GRU, window ends at the decision minute t; entry
at t+1). Honest protocol: train on dev-train, select threshold on dev-val
(backtest Sortino), evaluate the untouched lockbox vs the random benchmark.

If this beats random OOS it justifies escalating to raw 1-second sequences;
if not, it is strong additional evidence the signal is not recoverable here.
"""
from __future__ import annotations

import glob

import numpy as np
import polars as pl
import torch
import torch.nn as nn

from nifty_gamma.backtest.engine import simulate
from nifty_gamma.backtest.metrics import compute_metrics, format_metrics
from nifty_gamma.config import load_settings, load_labeling
from nifty_gamma.cv.walkforward import chronological_expiries, split_lockbox
from nifty_gamma.features.build_features import FEATURE_COLS
from nifty_gamma.models.baseline_gbm import predictions_to_triggers, random_benchmark

GRP = ["strike", "right"]
K = 10            # window length (minutes)
TARGET = "y_onset"
torch.manual_seed(7)
np.random.seed(7)


def _expiry_sequences(df: pl.DataFrame):
    """Build [N,K,F] windows ending at each row, per contract. Returns X, meta."""
    df = df.sort(GRP + ["ts"])
    feats = df.select(FEATURE_COLS).fill_nan(None).to_numpy().astype(np.float32)
    feats = np.nan_to_num(feats, nan=0.0)
    n = df.height
    # contiguous contract segments
    cid = (
        df.select((pl.col("strike").cast(pl.Utf8) + pl.col("right")).alias("c"))
        .get_column("c").to_numpy()
    )
    Xs, idx = [], []
    start = 0
    for i in range(1, n + 1):
        if i == n or cid[i] != cid[start]:
            seg = slice(start, i)
            seg_feats = feats[seg]
            m = seg_feats.shape[0]
            for j in range(m):
                if j < K - 1:
                    continue  # need full history (no padding leakage)
                Xs.append(seg_feats[j - K + 1: j + 1])
                idx.append(start + j)
            start = i
    if not Xs:
        return np.zeros((0, K, len(FEATURE_COLS)), np.float32), np.array([], int)
    return np.stack(Xs), np.array(idx, int)


def _load_xyz(settings, label_ver, expiries):
    """Concatenate per-expiry sequences + aligned key/label frame."""
    Xs, metas = [], []
    root = settings.lake.features / f"v{label_ver}"
    for f in sorted(glob.glob(str(root / "expiry=*.parquet"))):
        code = f.split("=")[1].split(".")[0]
        if code not in expiries:
            continue
        df = pl.read_parquet(f)
        X, idx = _expiry_sequences(df)
        if len(idx) == 0:
            continue
        Xs.append(X)
        metas.append(df[idx].select("expiry", "ts", "strike", "right",
                                     "moneyness", "duration", TARGET))
    if not Xs:
        return np.zeros((0, K, len(FEATURE_COLS)), np.float32), pl.DataFrame()
    return np.concatenate(Xs), pl.concat(metas)


class GRUNet(nn.Module):
    def __init__(self, f, hidden=48):
        super().__init__()
        self.gru = nn.GRU(f, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _standardize(train_X):
    mu = train_X.reshape(-1, train_X.shape[-1]).mean(0)
    sd = train_X.reshape(-1, train_X.shape[-1]).std(0) + 1e-6
    return mu, sd


def _apply(X, mu, sd):
    return np.clip((X - mu) / sd, -8, 8).astype(np.float32)


def _train(Xtr, ytr, epochs=18):
    dev = "cpu"
    net = GRUNet(Xtr.shape[-1]).to(dev)
    pos = max(ytr.sum(), 1)
    pw = torch.tensor([(len(ytr) - pos) / pos], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt = torch.tensor(Xtr)
    yt = torch.tensor(ytr.astype(np.float32))
    bs = 1024
    n = len(yt)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for b in range(0, n, bs):
            sl = perm[b:b + bs]
            opt.zero_grad()
            loss = lossf(net(Xt[sl]), yt[sl])
            loss.backward()
            opt.step()
    return net


@torch.no_grad()
def _proba(net, X):
    net.eval()
    out = []
    Xt = torch.tensor(X)
    for b in range(0, len(Xt), 4096):
        out.append(torch.sigmoid(net(Xt[b:b + 4096])).numpy())
    return np.concatenate(out) if out else np.array([])


def run():
    s = load_settings()
    lv = load_labeling()["version"]
    expiries = chronological_expiries(s, lv)
    dev, lockbox = split_lockbox(expiries, int(s.cv["n_lockbox_expiries"]))
    tr_e, val_e = dev[:-9], dev[-9:]
    print(f"GRU seq K={K}: train={len(tr_e)} val={len(val_e)} lockbox={len(lockbox)}")

    Xtr, mtr = _load_xyz(s, lv, tr_e)
    Xval, mval = _load_xyz(s, lv, val_e)
    Xlb, mlb = _load_xyz(s, lv, lockbox)
    ytr = mtr.get_column(TARGET).to_numpy()
    print(f"  seqs: train={len(ytr)} (pos {int(ytr.sum())}) val={mval.height} lb={mlb.height}")

    mu, sd = _standardize(Xtr)
    Xtr, Xval, Xlb = _apply(Xtr, mu, sd), _apply(Xval, mu, sd), _apply(Xlb, mu, sd)

    net = _train(Xtr, ytr)

    def pred_frame(meta, X):
        p = _proba(net, X)
        return meta.select("expiry", "ts", "strike", "right").with_columns(
            proba=pl.Series(p),
            pred_duration=pl.Series(meta.get_column("duration").to_numpy().astype(float)),
        )

    val_pred = pred_frame(mval, Xval)
    lb_pred = pred_frame(mlb, Xlb)

    # threshold on val (backtest), then evaluate lockbox
    print("\n[val] threshold sweep (Sortino):")
    best = (None, -1e9)
    for thr in np.round(np.arange(0.30, 0.951, 0.05), 2):
        trig = predictions_to_triggers(val_pred, float(thr))
        if trig.height == 0:
            continue
        m = compute_metrics(simulate(trig, s))
        if m.get("n_trades", 0) >= 15:
            print(f"  thr={thr:.2f} trades={m['n_trades']} avg={m['avg_ret']:.2%} "
                  f"sortino={m['sortino_trade']:.3f}")
            if m["sortino_trade"] > best[1]:
                best = (float(thr), m["sortino_trade"])
    thr = best[0] if best[0] is not None else 0.6
    print(f"  chosen threshold = {thr}")

    lb_trig = predictions_to_triggers(lb_pred, thr)
    lb_m = compute_metrics(simulate(lb_trig, s))
    print("\nLOCKBOX (GRU, true OOS):")
    print(format_metrics(lb_m))
    rm = random_benchmark(lockbox, s)
    print("\nRANDOM benchmark (same expiries):")
    print(format_metrics(rm))
    print(f"\n>>> GRU vs RANDOM (lockbox): "
          f"Sortino {lb_m.get('sortino_trade', float('nan')):.3f} "
          f"vs {rm.get('sortino_trade', float('nan')):.3f} | "
          f"avg_ret {lb_m.get('avg_ret', float('nan')):.2%} vs {rm.get('avg_ret', float('nan')):.2%}")


if __name__ == "__main__":
    run()
