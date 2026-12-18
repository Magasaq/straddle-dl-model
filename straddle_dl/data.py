"""Build daily delta-neutral ATM straddle return panels (Tan, Roberts & Zohren 2024, Sec. 3).

Standard input schema (one row per option per day):
    date, exdate, ticker, cp_flag ('C'/'P'), strike, bid, ask, delta, open_interest
Underlying prices (one row per stock per day):
    date, ticker, close

Output panel (one row per stock per trading day the stock holds a straddle):
    date, ticker, straddle_id, expiry, strike, p (straddle price), ret (forward
    return t -> t+1), S, dte (years), lm_call, lm_put, w_call, w_put, is_formation
plus a monthly table with each straddle's formation-to-expiry return (for option
momentum and the Heston et al. benchmarks).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONEYNESS_RANGE = (0.95, 1.05)


def monthly_expiries(start, end) -> pd.DatetimeIndex:
    """Third Friday of each month."""
    months = pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS")
    out = []
    for m in months:
        first_fri = m + pd.Timedelta(days=(4 - m.weekday()) % 7)
        out.append(first_fri + pd.Timedelta(days=14))
    return pd.DatetimeIndex(out)


def _normalize_exdate(ex: pd.Series) -> pd.Series:
    """OptionMetrics lists pre-2015 monthly expiries on the Saturday; map to Friday."""
    ex = pd.to_datetime(ex)
    first = ex.dt.to_period("M").dt.to_timestamp()
    third_fri = first + pd.to_timedelta((4 - first.dt.weekday) % 7 + 14, unit="D")
    # Saturday listings and holiday-shifted (Thursday) expiries both map to the third Friday.
    return ex.where((ex - third_fri).abs() > pd.Timedelta(days=2), third_fri)


def _last_trading_day_on_or_before(cal: pd.DatetimeIndex, d) -> pd.Timestamp | None:
    i = cal.searchsorted(d, side="right") - 1
    return cal[i] if i >= 0 else None


def build_straddles(options: pd.DataFrame, prices: pd.DataFrame,
                    moneyness=MONEYNESS_RANGE, verbose=True):
    opt = options.copy()
    opt["date"] = pd.to_datetime(opt["date"])
    opt["exdate"] = _normalize_exdate(opt["exdate"])
    opt["cp_flag"] = opt["cp_flag"].str.upper().str[0]
    opt["mid"] = (opt["bid"] + opt["ask"]) / 2
    px = prices.copy()
    px["date"] = pd.to_datetime(px["date"])
    px = px.set_index(["ticker", "date"])["close"].sort_index()

    expiries = monthly_expiries(opt["date"].min() - pd.Timedelta(days=40), opt["date"].max() + pd.Timedelta(days=40))
    daily_rows, monthly_rows = [], []
    n_formed = n_dropped = 0

    for tkr, g in opt.groupby("ticker", sort=False):
        if tkr not in px.index.get_level_values(0):
            continue
        s = px.loc[tkr]
        cal = s.index
        g = g[g["exdate"].isin(expiries)]
        by_key = g.set_index(["exdate", "strike", "cp_flag", "date"]).sort_index()
        for e_prev, e_next in zip(expiries[:-1], expiries[1:]):
            f = _last_trading_day_on_or_before(cal, e_prev)
            end = _last_trading_day_on_or_before(cal, e_next)
            if f is None or end is None or f < cal[0] or e_prev < cal[0] or end <= f:
                continue
            if (e_prev - f).days > 4:  # no price near formation (stock not trading)
                continue
            S0 = s.loc[f]
            chain = g[(g["date"] == f) & (g["exdate"] == e_next)]
            if chain.empty:
                continue
            ok = (chain["bid"] > 0) & (chain["ask"] > chain["bid"]) & (chain["open_interest"] > 0) & chain["delta"].notna()
            intrinsic = np.where(chain["cp_flag"] == "C", S0 - chain["strike"], chain["strike"] - S0).clip(min=0)
            ok &= chain["mid"].to_numpy() >= intrinsic  # American lower bound
            ok &= chain["mid"].to_numpy() < np.where(chain["cp_flag"] == "C", S0, chain["strike"])  # upper bound
            chain = chain[ok]
            mny = chain["strike"] / S0
            chain = chain[(mny >= moneyness[0]) & (mny <= moneyness[1])]
            pairs = chain.pivot_table(index="strike", columns="cp_flag", values="mid", aggfunc="first").dropna()
            if pairs.empty or not {"C", "P"} <= set(pairs.columns):
                continue
            K = pairs.index[np.argmin(np.abs(pairs.index / S0 - 1))]
            n_formed += 1
            days = cal[(cal >= f) & (cal <= end)]
            try:
                c = by_key.loc[(e_next, K, "C")].reindex(days)
                p = by_key.loc[(e_next, K, "P")].reindex(days)
            except KeyError:
                n_dropped += 1
                continue
            # Price series from formation to the last trading day before expiry must be complete.
            hold = days[:-1] if days[-1] == end and len(days) > 1 else days
            if c.loc[hold, "mid"].isna().any() or p.loc[hold, "mid"].isna().any() or (c.loc[hold, "mid"] <= 0).any() or (p.loc[hold, "mid"] <= 0).any():
                n_dropped += 1
                continue
            dc, dp = c.loc[f, "delta"], p.loc[f, "delta"]
            if not (dc > 0 and dp < 0):
                n_dropped += 1
                continue
            w_c, w_p = -dp / (dc - dp), dc / (dc - dp)  # w_c*dc + w_p*dp = 0, w_c + w_p = 1
            # Value at expiry: use quotes if present, else intrinsic value.
            S_path = s.reindex(days)
            c_mid = c["mid"].copy()
            p_mid = p["mid"].copy()
            if pd.isna(c_mid.iloc[-1]) or pd.isna(p_mid.iloc[-1]):
                S_end = S_path.iloc[-1]
                c_mid.iloc[-1] = max(S_end - K, 0.0) if pd.isna(c_mid.iloc[-1]) else c_mid.iloc[-1]
                p_mid.iloc[-1] = max(K - S_end, 0.0) if pd.isna(p_mid.iloc[-1]) else p_mid.iloc[-1]
            price = w_c * c_mid + w_p * p_mid
            ret = price.shift(-1) / price - 1
            sid = f"{tkr}_{e_next:%Y%m%d}"
            d = pd.DataFrame({
                "date": days, "ticker": tkr, "straddle_id": sid, "expiry": e_next, "strike": K,
                "p": price.to_numpy(), "ret": ret.to_numpy(), "S": S_path.to_numpy(),
                "dte": (e_next - days).days / 365.0,
                "w_call": w_c, "w_put": w_p,
            })
            d["lm_call"] = np.log(d["S"] / K)
            d["lm_put"] = np.log(K / d["S"])
            d["is_formation"] = d["date"] == f
            d = d.iloc[:-1] if len(d) > 1 else d  # expiry day belongs to the next straddle
            daily_rows.append(d)
            monthly_rows.append({"ticker": tkr, "straddle_id": sid, "formation": f, "expiry": e_next,
                                 "month_ret": price.iloc[-1] / price.iloc[0] - 1})
    if verbose:
        print(f"straddles formed: {n_formed}, dropped by filters: {n_dropped}, kept: {len(monthly_rows)}")
    panel = pd.concat(daily_rows, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    monthly = pd.DataFrame(monthly_rows).sort_values(["ticker", "formation"]).reset_index(drop=True)
    return panel, monthly


# ---------------------------------------------------------------- loaders
def load_optionmetrics(opprcd_path: str, secprd_path: str, secid_to_ticker: dict | None = None):
    """Map WRDS OptionMetrics exports (opprcdYYYY + secprdYYYY) to the standard schema."""
    o = pd.read_csv(opprcd_path) if opprcd_path.endswith(".csv") else pd.read_parquet(opprcd_path)
    o.columns = o.columns.str.lower()
    if "ss_flag" in o:
        o = o[o["ss_flag"].astype(str).isin(["0", "0.0"])]
    o = o.rename(columns={"best_bid": "bid", "best_offer": "ask"})
    o["strike"] = o["strike_price"] / 1000.0
    key = "secid"
    o["ticker"] = o[key].map(secid_to_ticker) if secid_to_ticker else o[key].astype(str)
    p = pd.read_csv(secprd_path) if secprd_path.endswith(".csv") else pd.read_parquet(secprd_path)
    p.columns = p.columns.str.lower()
    p["ticker"] = p[key].map(secid_to_ticker) if secid_to_ticker else p[key].astype(str)
    p["close"] = p["close"].abs()
    cols = ["date", "exdate", "ticker", "cp_flag", "strike", "bid", "ask", "delta", "open_interest"]
    return o[cols], p[["date", "ticker", "close"]]
