"""Synthetic option-chain generator, used only to test the pipeline end to end.

Stocks follow a Heston-type stochastic-variance process. Options are priced with Black-Scholes at an
implied vol equal to sqrt(v) plus a slowly mean-reverting volatility risk premium, so straddle returns
contain a weak, learnable mean-reverting component. Output uses the standard schema of data.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import monthly_expiries


def _bs(S, K, T, sig, cp):
    T = np.maximum(T, 1e-6)
    d1 = (np.log(S / K) + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    if cp == "C":
        return S * norm.cdf(d1) - K * norm.cdf(d2), norm.cdf(d1)
    return K * norm.cdf(-d2) - S * norm.cdf(-d1), norm.cdf(d1) - 1


def generate(n_tickers=20, start="2005-01-01", end="2023-12-31", seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    n, dt = len(days), 1 / 252
    exps = monthly_expiries(start, pd.Timestamp(end) + pd.Timedelta(days=40))
    opts, prices = [], []
    for j in range(n_tickers):
        tkr = f"SYN{j:02d}"
        theta, kappa, xi = rng.uniform(0.04, 0.12), 3.0, 0.4
        v = np.empty(n); v[0] = theta
        prem = np.empty(n); prem[0] = 0.0
        S = np.empty(n); S[0] = 100.0
        z1, z2, z3 = rng.standard_normal((3, n))
        for t in range(1, n):
            v[t] = abs(v[t - 1] + kappa * (theta - v[t - 1]) * dt + xi * np.sqrt(v[t - 1] * dt) * z1[t])
            prem[t] = 0.97 * prem[t - 1] + 0.01 * z3[t]  # IV-RV premium, AR(1)
            zs = -0.7 * z1[t] + np.sqrt(1 - 0.49) * z2[t]
            S[t] = S[t - 1] * np.exp(-0.5 * v[t - 1] * dt + np.sqrt(v[t - 1] * dt) * zs)
        iv = np.sqrt(v) * 1.05 + prem
        iv = np.clip(iv, 0.05, 2.0)
        prices.append(pd.DataFrame({"date": days, "ticker": tkr, "close": S}))
        pos = {d: i for i, d in enumerate(days)}
        for e0, e1 in zip(exps[:-1], exps[1:]):
            f = days[days <= e0]
            if len(f) == 0:
                continue
            i0 = pos[f[-1]]
            i1 = int(np.searchsorted(days, e1, side="right"))
            step = 2.5 if S[i0] < 200 else 5.0
            k0 = round(S[i0] / step) * step
            strikes = k0 + step * np.arange(-2, 3)
            idx = np.arange(i0, i1)
            T = (e1 - days[idx]).days.to_numpy() / 365
            for K in strikes:
                for cp in "CP":
                    px, delta = _bs(S[idx], K, T, iv[idx], cp)
                    px = np.maximum(px, 0.01)
                    half = np.maximum(0.025 * px, 0.025)
                    opts.append(pd.DataFrame({
                        "date": days[idx], "exdate": e1, "ticker": tkr, "cp_flag": cp, "strike": K,
                        "bid": np.round(px - half, 2).clip(min=0), "ask": np.round(px + half, 2),
                        "delta": delta, "open_interest": rng.integers(10, 5000, len(idx))}))
    return pd.concat(opts, ignore_index=True), pd.concat(prices, ignore_index=True)
