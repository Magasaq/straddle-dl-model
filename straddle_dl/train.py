"""Expanding-window training with random hyperparameter search (paper Sec. 4)."""
from __future__ import annotations

import copy
import math
import random
import time

import numpy as np
import pandas as pd
import torch

from .models import MODELS, sharpe_loss

SIGMA_TGT = 0.15
GRID = {  # paper Sec. 4 search space
    "batch": [32, 64, 128, 256],
    "dropout": [0.1, 0.2, 0.3, 0.4, 0.5],
    "hidden": [5, 10, 20, 40, 80, 160],
    "lr": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
    "max_grad_norm": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
}
L1_WEIGHT = 1e-4  # linear model only; value not given in the paper


class Panel:
    """Flat feature/target arrays with per-ticker contiguity, so windows can be gathered by index."""

    def __init__(self, df: pd.DataFrame, feats: list[str]):
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
        self.df = df
        self.F = torch.tensor(df[feats].fillna(0.0).to_numpy(np.float32))
        feat_ok = df[feats].notna().all(axis=1).to_numpy()
        sig = df["sigma"].clip(lower=0.05)  # floor ex-ante vol to avoid blow-ups
        y = (SIGMA_TGT / sig * df["ret"]).to_numpy(np.float32)
        self.y_ok = np.isfinite(y)
        self.y = torch.tensor(np.nan_to_num(y))
        self.M = torch.tensor(self.y_ok)
        self.dates = df["date"].to_numpy()
        tick = df["ticker"].to_numpy()
        same = np.r_[False, tick[1:] == tick[:-1]]
        # run[i] = number of consecutive rows ending at i with valid features in the same ticker
        run = np.zeros(len(df), dtype=np.int64)
        for i in range(len(df)):
            run[i] = (run[i - 1] + 1 if (i > 0 and same[i]) else 1) if feat_ok[i] else 0
        self.run = run

    def window_ends(self, tau, start, end, stride=1, need_y=True):
        ok = (self.run >= tau) & (self.dates >= np.datetime64(start)) & (self.dates < np.datetime64(end))
        if need_y:
            ok &= self.y_ok
        idx = np.flatnonzero(ok)
        if stride > 1:
            idx = idx[::stride]
        return torch.tensor(idx)

    def gather(self, ends, tau):
        offs = torch.arange(-tau + 1, 1)
        ii = ends[:, None] + offs[None, :]
        return self.F[ii], self.y[ii], self.M[ii]


def _loss(model, X, Y, M, l1=0.0):
    out = model(X)
    if model.seq:
        loss = sharpe_loss(out, Y, M)
    else:
        loss = sharpe_loss(out[:, 0], Y[:, -1])
    if l1 and hasattr(model, "penalty"):
        loss = loss + l1 * model.penalty()
    return loss


def fit_one(name, hp, P: Panel, tr_ends, va_ends, max_epochs=100, patience=25, seed=0, verbose=False):
    cls, tau = MODELS[name]
    torch.manual_seed(seed)
    model = cls(P.F.shape[1], tau, **hp)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    Xv, Yv, Mv = P.gather(va_ends, tau)
    best, best_state, bad = math.inf, None, 0
    l1 = L1_WEIGHT if name == "linear" else 0.0
    for ep in range(max_epochs):
        model.train()
        perm = tr_ends[torch.randperm(len(tr_ends))]
        for b in range(0, len(perm), hp["batch"]):
            X, Y, M = P.gather(perm[b:b + hp["batch"]], tau)
            if len(X) < 2:
                continue
            opt.zero_grad()
            loss = _loss(model, X, Y, M, l1)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["max_grad_norm"])
            opt.step()
        model.eval()
        with torch.no_grad():
            v = _loss(model, Xv, Yv, Mv).item()
        if verbose:
            print(f"    epoch {ep:3d} val {v:.4f}")
        if v < best - 1e-6:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


def predict(model, name, P: Panel, start, end):
    _, tau = MODELS[name]
    ends = P.window_ends(tau, start, end, need_y=False)
    model.eval()
    sig = []
    with torch.no_grad():
        for b in range(0, len(ends), 4096):
            X, _, _ = P.gather(ends[b:b + 4096], tau)
            out = model(X)
            sig.append(out[:, -1] if model.seq else out[:, 0])
    sig = torch.cat(sig).numpy() if sig else np.array([])
    rows = P.df.iloc[ends.numpy()]
    return pd.DataFrame({"date": rows["date"].to_numpy(), "ticker": rows["ticker"].to_numpy(), "X": sig})


def expanding_window(name, df, feats, data_start, test_starts, test_end, n_search=100,
                     max_epochs=100, patience=25, seed=0, log=print):
    P = Panel(df, feats)
    _, tau = MODELS[name]
    stride = tau if MODELS[name][0].seq else 1
    preds, chosen = [], []
    bounds = list(test_starts) + [test_end]
    for ts, te in zip(bounds[:-1], bounds[1:]):
        ins = np.unique(P.dates[(P.dates >= np.datetime64(data_start)) & (P.dates < np.datetime64(ts))])
        split = ins[int(len(ins) * 0.9)]
        tr = P.window_ends(tau, data_start, split, stride)
        va = P.window_ends(tau, split, ts, stride)
        log(f"[{name}] window test {pd.Timestamp(ts).date()}..{pd.Timestamp(te).date()}: "
            f"train {len(tr)} / val {len(va)} samples, {n_search} configs")
        rng = random.Random(seed + int(pd.Timestamp(ts).year))
        best = (math.inf, None, None)
        t0 = time.time()
        for it in range(n_search):
            hp = {k: rng.choice(v) for k, v in GRID.items()}
            model, v = fit_one(name, hp, P, tr, va, max_epochs, patience, seed + it)
            if v < best[0]:
                best = (v, hp, model)
            log(f"  cfg {it + 1}/{n_search} val_loss {v:.3f} best {best[0]:.3f}  ({time.time() - t0:.0f}s)")
        p = predict(best[2], name, P, ts, te)
        preds.append(p)
        chosen.append({"model": name, "test_start": ts, "val_loss": best[0], **best[1]})
    return pd.concat(preds, ignore_index=True), pd.DataFrame(chosen)
