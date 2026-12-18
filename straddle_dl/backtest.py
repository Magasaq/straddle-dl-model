"""Portfolio construction, benchmarks (paper Sec. 4.1), metrics and transaction costs (Eq. 13)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import macd_signal
from .train import SIGMA_TGT

ANN = 252


def benchmark_signals(df: pd.DataFrame, monthly: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Signals X in [-1, 1] per (date, ticker) for each benchmark."""
    base = df[["date", "ticker"]].copy()
    out = {}
    out["Long Only"] = base.assign(X=1.0)
    r20 = df["nret_20"]
    out["TSMOM"] = base.assign(X=np.sign(r20))
    out["TSMR"] = base.assign(X=-np.sign(r20))
    m = macd_signal(df)
    out["MACD"] = base.assign(X=m)
    out["MACDMR"] = base.assign(X=-m)

    # Heston et al. (2023) option momentum: decided at formation, held to expiry.
    form = df[["date", "ticker", "straddle_id"]].copy()
    for n in (1, 3, 6, 12):
        col = f"omom_{n}"
        at_form = df.loc[df["is_formation"], ["straddle_id", "date", "ticker", col]]
        ts = at_form.set_index("straddle_id")[col]
        x = np.sign(form["straddle_id"].map(ts))
        out[f"TSHestonMOM{n}"] = base.assign(X=x)
        out[f"TSHestonMR{n}"] = base.assign(X=-x)
        # Cross-sectional: long top decile, short bottom decile, ranked at each formation date.
        def deciles(g):
            q = g[col].rank(pct=True)
            return pd.Series(np.where(q >= 0.9, 1.0, np.where(q <= 0.1, -1.0, 0.0)), index=g["straddle_id"])
        cs = at_form.dropna(subset=[col]).groupby("date", group_keys=False).apply(deciles)
        xcs = form["straddle_id"].map(cs)
        out[f"CSHestonMOM{n}"] = base.assign(X=xcs)
        out[f"CSHestonMR{n}"] = base.assign(X=-xcs)
    return out


def portfolio_returns(signals: pd.DataFrame, df: pd.DataFrame, cost_bps: float = 0.0,
                      hold_sigma_to_expiry=False) -> pd.Series:
    """Eq. 1 (and Eq. 13 if cost_bps > 0): equal-weight average of vol-scaled straddle returns."""
    d = df[["date", "ticker", "straddle_id", "ret", "sigma", "is_formation"]].merge(signals, on=["date", "ticker"], how="inner")
    d = d.dropna(subset=["X", "ret", "sigma"]).sort_values(["ticker", "date"])
    d["sigma"] = d["sigma"].clip(lower=0.05)
    if hold_sigma_to_expiry:
        d["sigma"] = d.groupby("straddle_id")["sigma"].transform("first")
    d["pos"] = d["X"] / d["sigma"]
    d["R"] = SIGMA_TGT * d["pos"] * d["ret"]
    if cost_bps:
        prev = d.groupby("ticker")["pos"].shift(1).fillna(0.0)
        d["R"] -= cost_bps * 1e-4 * SIGMA_TGT * (d["pos"] - prev).abs()
    return d.groupby("date")["R"].mean()


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    mu, vol = r.mean() * ANN, r.std() * np.sqrt(ANN)
    dd_dev = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(ANN)
    cum = (1 + r).cumprod()
    mdd = (1 - cum / cum.cummax()).max()
    pos, neg = r[r > 0], r[r < 0]
    return {"E[Return]": mu, "Vol.": vol, "Downside Dev.": dd_dev, "MDD": mdd,
            "Sharpe": mu / vol if vol else np.nan, "Sortino": mu / dd_dev if dd_dev else np.nan,
            "Calmar": mu / mdd if mdd else np.nan, "% +ve Ret.": len(pos) / len(r),
            "Ave. P / Ave. L": pos.mean() / abs(neg.mean()) if len(neg) else np.nan}


def rescale(r: pd.Series, target=SIGMA_TGT) -> pd.Series:
    """Ex-post rescale to the target vol, as in the paper's Table 2."""
    return r * target / (r.std() * np.sqrt(ANN))


def table(strats: dict[str, pd.Series], rescaled=False) -> pd.DataFrame:
    rows = {k: metrics(rescale(v) if rescaled else v) for k, v in strats.items()}
    return pd.DataFrame(rows).T
