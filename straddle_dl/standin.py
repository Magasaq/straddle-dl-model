"""Free stand-in for OptionMetrics: real daily stock prices (Yahoo Finance) + modelled option quotes.

For each stock, the 1-month ATM implied vol is modelled as
    IV_i,t = RV_i,t * (VIX_t / RV_SPX,t)
where RV is a blend of 21- and 63-day realised vols. The ratio VIX/RV_SPX carries the market's
variance risk premium through time; stock-specific option-market effects (earnings premia, skew,
supply/demand) are NOT captured. Options are priced with Black-Scholes (no dividends, r = 13-week
T-bill), with a flat smile and a synthetic 5% bid/ask spread. Treat results as a sketch only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import monthly_expiries

# S&P 100 constituents (current list; using today's members over 2005-2023 adds survivorship bias).
SP100 = """AAPL ABBV ABT ACN ADBE AIG AMD AMGN AMT AMZN AVGO AXP BA BAC BK BKNG BLK BMY BRK-B C CAT CHTR CL
CMCSA COF COP COST CRM CSCO CVS CVX DE DHR DIS DUK EMR F FDX GD GE GILD GM GOOG GOOGL GS HD HON IBM INTC
INTU ISRG JNJ JPM KHC KO LIN LLY LMT LOW MA MCD MDLZ MDT MET META MMM MO MRK MS MSFT NEE NFLX NKE NOW NVDA
ORCL PEP PFE PG PM PYPL QCOM RTX SBUX SCHW SO SPG T TGT TMO TMUS TSLA TXN UBER UNH UNP UPS USB V VZ WFC
WMT XOM""".split()


def download(tickers=SP100, start="2003-06-01", end="2024-01-31"):
    import yfinance as yf
    raw = yf.download(list(tickers) + ["^VIX", "^GSPC", "^IRX"], start=start, end=end,
                      auto_adjust=False, progress=False, group_by="column", threads=True)
    close = raw["Close"]  # split-adjusted, not dividend-adjusted
    return close


def _rv(close: pd.DataFrame) -> pd.DataFrame:
    r = np.log(close).diff()
    return 0.5 * r.rolling(21).std() * np.sqrt(252) + 0.5 * r.rolling(63).std() * np.sqrt(252)


def _strike_step(S):
    return np.select([S < 25, S < 200, S < 1000], [1.0, 2.5, 5.0], 10.0)


def model_chains(close: pd.DataFrame, n_strikes=5, spread=0.05, start="2004-01-01"):
    vix = close["^VIX"] / 100
    rate = (close["^IRX"] / 100).ffill().fillna(0.0)
    rv = _rv(close)
    ratio = (vix / rv["^GSPC"]).clip(0.5, 3.0)
    stocks = [c for c in close.columns if not c.startswith("^")]
    days = close.index[close.index >= start]
    exps = monthly_expiries(days[0], days[-1] + pd.Timedelta(days=40))
    opts, prices = [], []
    for tkr in stocks:
        S_all = close[tkr]
        iv_all = (rv[tkr] * ratio).clip(0.05, 3.0)
        s = S_all.loc[days].dropna()
        if len(s) < 300:
            continue
        prices.append(pd.DataFrame({"date": s.index, "ticker": tkr, "close": s.to_numpy()}))
        cal = s.index
        for e0, e1 in zip(exps[:-1], exps[1:]):
            f = cal[cal <= e0]
            if len(f) == 0 or (e0 - f[-1]).days > 4:
                continue
            seg = cal[(cal >= f[-1]) & (cal <= e1)]
            if len(seg) < 5:
                continue
            S0 = s.loc[f[-1]]
            step = float(_strike_step(S0))
            strikes = round(S0 / step) * step + step * (np.arange(n_strikes) - n_strikes // 2)
            strikes = strikes[strikes > 0]
            S = s.loc[seg].to_numpy()
            sig = iv_all.reindex(seg).ffill().to_numpy()
            r = rate.reindex(seg).ffill().to_numpy()
            T = np.maximum((e1 - seg).days.to_numpy() / 365, 1e-6)
            if np.isnan(sig).any():
                continue
            for K in strikes:
                d1 = (np.log(S / K) + (r + 0.5 * sig ** 2) * T) / (sig * np.sqrt(T))
                d2 = d1 - sig * np.sqrt(T)
                disc = np.exp(-r * T)
                call = S * norm.cdf(d1) - K * disc * norm.cdf(d2)
                put = K * disc * norm.cdf(-d2) - S * norm.cdf(-d1)
                for cp, px, delta in (("C", call, norm.cdf(d1)), ("P", put, norm.cdf(d1) - 1)):
                    # American lower bound for puts: at least intrinsic value
                    px = np.maximum(px, np.maximum(S - K, 0) if cp == "C" else np.maximum(K - S, 0))
                    px = np.maximum(px, 0.01)
                    half = np.maximum(spread / 2 * px, 0.025)
                    opts.append(pd.DataFrame({
                        "date": seg, "exdate": e1, "ticker": tkr, "cp_flag": cp, "strike": K,
                        "bid": np.maximum(px - half, 0.0), "ask": px + half, "delta": delta,
                        "open_interest": 100}))
    return pd.concat(opts, ignore_index=True), pd.concat(prices, ignore_index=True)
