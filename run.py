"""End-to-end runner.

    python run.py --source synthetic --out out_syn --n-search 3 --max-epochs 10
    python run.py --source standin   --out out_standin
    python run.py --source optionmetrics --opprcd opprcd.parquet --secprd secprd.parquet --out out_om
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from straddle_dl import backtest, data, features, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "standin", "optionmetrics"], required=True)
    ap.add_argument("--opprcd"); ap.add_argument("--secprd")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="linear,mlp,cnn,lstm")
    ap.add_argument("--data-start", default="2005-01-01")
    ap.add_argument("--test-starts", default="2010-01-01,2015-01-01,2020-01-01")
    ap.add_argument("--test-end", default="2024-01-01")
    ap.add_argument("--n-search", type=int, default=100)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    panel_path = os.path.join(a.out, "panel.parquet")
    if os.path.exists(panel_path):
        df = pd.read_parquet(panel_path); feats = json.load(open(os.path.join(a.out, "feats.json")))
        monthly = pd.read_parquet(os.path.join(a.out, "monthly.parquet"))
        log(f"loaded cached panel {df.shape}")
    else:
        if a.source == "synthetic":
            from straddle_dl import synthetic
            opts, px = synthetic.generate(n_tickers=20, start="2004-01-01")
        elif a.source == "standin":
            from straddle_dl import standin
            close = standin.download()
            close.to_parquet(os.path.join(a.out, "close.parquet"))
            opts, px = standin.model_chains(close)
        else:
            opts, px = data.load_optionmetrics(a.opprcd, a.secprd)
        log(f"option rows {len(opts):,}, tickers {opts['ticker'].nunique()}")
        panel, monthly = data.build_straddles(opts, px)
        del opts
        df, feats = features.build_features(panel, monthly)
        df.to_parquet(panel_path); monthly.to_parquet(os.path.join(a.out, "monthly.parquet"))
        json.dump(feats, open(os.path.join(a.out, "feats.json"), "w"))
        log(f"panel {df.shape}, straddles {len(monthly):,}, daily obs {df['ret'].notna().sum():,}")

    test_starts = a.test_starts.split(",")
    test_mask = (df["date"] >= test_starts[0]) & (df["date"] < a.test_end)
    strats = {}
    for name, sig in backtest.benchmark_signals(df, monthly).items():
        sig = sig[test_mask.to_numpy()]
        hold = name.startswith(("TSHeston", "CSHeston"))
        strats[name] = backtest.portfolio_returns(sig, df, hold_sigma_to_expiry=hold)

    preds = {}
    for name in a.models.split(","):
        pp = os.path.join(a.out, f"signals_{name}.parquet")
        if os.path.exists(pp):
            preds[name] = pd.read_parquet(pp); log(f"loaded cached {name} signals")
        else:
            p, hp = train.expanding_window(name, df, feats, a.data_start, test_starts, a.test_end,
                                           a.n_search, a.max_epochs, a.patience, a.seed, log)
            p.to_parquet(pp); hp.to_csv(os.path.join(a.out, f"hparams_{name}.csv"), index=False)
            preds[name] = p
        strats[name.upper() if name != "linear" else "Linear"] = backtest.portfolio_returns(preds[name], df)

    pd.DataFrame(strats).to_csv(os.path.join(a.out, "daily_returns.csv"))
    t1, t2 = backtest.table(strats), backtest.table(strats, rescaled=True)
    t1.to_csv(os.path.join(a.out, "table1_raw.csv")); t2.to_csv(os.path.join(a.out, "table2_rescaled.csv"))
    tc = {}
    best_bench = t2.drop(index=[k for k in t2.index if k in ("Linear", "MLP", "CNN", "LSTM")])["Sharpe"].idxmax()
    for c in (0, 1, 5, 10, 20, 50):
        row = {}
        for name in list(preds) + [best_bench]:
            key = name if name == best_bench else (name.upper() if name != "linear" else "Linear")
            sig = preds[name] if name in preds else backtest.benchmark_signals(df, monthly)[name][test_mask.to_numpy()]
            hold = key.startswith(("TSHeston", "CSHeston"))
            r = backtest.portfolio_returns(sig, df, cost_bps=c, hold_sigma_to_expiry=hold)
            row[key] = backtest.metrics(backtest.rescale(r))["Sharpe"]
        tc[c] = row
    t3 = pd.DataFrame(tc).T; t3.index.name = "cost_bps"
    t3.to_csv(os.path.join(a.out, "table3_costs_sharpe.csv"))
    pd.set_option("display.width", 200)
    log("\nTable 1 (raw):\n" + t1.round(3).to_string())
    log("\nTable 2 (rescaled to 15% vol):\n" + t2.round(3).to_string())
    log("\nTable 3 (Sharpe vs cost, rescaled):\n" + t3.round(3).to_string())


if __name__ == "__main__":
    main()
