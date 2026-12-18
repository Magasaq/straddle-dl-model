"""Point-in-time features (paper Sec. 3.2). All features at date t use information up to the close of t."""
from __future__ import annotations

import numpy as np
import pandas as pd

RET_LAGS = (1, 5, 10, 15, 20)
MACD_PAIRS = ((2, 8), (4, 16), (8, 32))
MOM_MONTHS = (1, 3, 6, 12)
VOL_SPAN = 20
# Normalisation windows for MACD. The paper's extracted text is ambiguous here; these follow
# Lim, Zohren & Roberts (2019), which the paper builds on. Override via build_features(..).
MACD_PRICE_STD_WIN = 63
MACD_SIGNAL_STD_WIN = 252


def _halflife(s):
    return np.log(0.5) / np.log(1 - 1 / s)


def build_features(panel: pd.DataFrame, monthly: pd.DataFrame,
                   price_std_win=MACD_PRICE_STD_WIN, signal_std_win=MACD_SIGNAL_STD_WIN):
    """Adds feature columns, sigma (annualised ex-ante vol) and the list of feature names."""
    out = []
    for tkr, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        back = g["ret"].shift(1)  # return realised from t-1 to t (known at t)
        # back-return over a straddle roll mixes contracts; the paper chains them the same way.
        idx = (1 + back.fillna(0)).cumprod()
        daily_sd = back.ewm(span=VOL_SPAN, min_periods=VOL_SPAN).std()
        g["sigma"] = daily_sd * np.sqrt(252)
        for k in RET_LAGS:
            rk = idx / idx.shift(k) - 1
            g[f"nret_{k}"] = rk / (daily_sd * np.sqrt(k))
        for S, L in MACD_PAIRS:
            macd = idx.ewm(halflife=_halflife(S)).mean() - idx.ewm(halflife=_halflife(L)).mean()
            q = macd / idx.rolling(price_std_win).std()
            g[f"macd_{S}_{L}"] = q / q.rolling(signal_std_win).std()
        out.append(g)
    df = pd.concat(out, ignore_index=True)

    # Option momentum: mean formation-to-expiry return of the last n completed straddles.
    m = monthly.sort_values(["ticker", "expiry"]).copy()
    for n in MOM_MONTHS:
        m[f"omom_{n}"] = m.groupby("ticker")["month_ret"].transform(lambda x: x.rolling(n, min_periods=n).mean())
    mom_cols = [f"omom_{n}" for n in MOM_MONTHS]
    known = m[["ticker", "expiry"] + mom_cols].rename(columns={"expiry": "known_from"})
    df["date"] = df["date"].astype("datetime64[ns]")
    known["known_from"] = known["known_from"].astype("datetime64[ns]")
    df = df.sort_values("date")
    df = pd.merge_asof(df, known.sort_values("known_from"), left_on="date", right_on="known_from",
                       by="ticker", direction="backward", allow_exact_matches=True).drop(columns="known_from")
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    feats = ([f"nret_{k}" for k in RET_LAGS] + [f"macd_{S}_{L}" for S, L in MACD_PAIRS]
             + mom_cols + ["lm_call", "lm_put", "dte"])
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).clip(-20, 20)
    return df, feats


def macd_signal(df: pd.DataFrame) -> pd.Series:
    """Baseline MACD trend signal: average of phi(Y) over the scale pairs (Baz et al. 2015)."""
    phi = lambda y: y * np.exp(-y ** 2 / 4) / 0.89
    return sum(phi(df[f"macd_{S}_{L}"]) for S, L in MACD_PAIRS) / len(MACD_PAIRS)
