# Recreation of "Deep Learning for Options Trading: An End-To-End Approach"

Tan, Roberts & Zohren (2024), arXiv:2407.21791.

## What the paper does
- Each month on the standard expiry date, for each S&P 100 stock, buy the straddle (call + put, same
  strike) closest to at-the-money (moneyness 0.95–1.05) expiring next month. Call/put weights are set
  from the initial deltas so the position starts delta neutral.
- Every day a model outputs a signal X in [-1, 1] per straddle (long/short), scaled to a 15% vol
  target with a 20-day EWMA vol estimate. The portfolio is the equal-weight average.
- Models (Linear, MLP, CNN, LSTM) are trained end to end to maximise the Sharpe ratio, using
  vol-normalised past returns (1/5/10/15/20 days), MACD signals, option momentum (1/3/6/12 months),
  log-moneyness and time to expiry.
- Expanding window, retrained every 5 years; 90/10 train/validation; 100-iteration random search;
  early stopping (patience 25). Out of sample 2010–2023.
- Benchmarks: Long only, TSMOM/TSMR, MACD/MACDMR, Heston et al. time-series and cross-sectional
  option momentum/reversal. Transaction costs via Eq. 13.

## Historical equity options backtest

[Results, methods and dashboard](results/optionmetrics/README.md) for 35 U.S. stocks tested from January 2015 through August 2023. All four models lost money after estimated spreads. The LSTM returned +7.49% before spreads and −4.98% after them.

## Stand-in results and their limits
The original results below come from stand-in data, not real option quotes, so they are not a replication
of the paper's numbers. See [RESULTS_standin.md](RESULTS_standin.md) for the tables.

- **Modelled option prices.** Stock prices are real (Yahoo Finance), but straddles are priced with
  Black-Scholes at a modelled implied vol. This creates artificial trends that the models can learn, so
  Sharpe ratios above the paper's (e.g. LSTM 2.16 vs 1.33) say nothing about real option markets.
- **Survivorship bias.** The universe is the current S&P 100 list applied to the whole 2005-2023 period,
  not the index members at each date.

## Code
| file | what |
|---|---|
| `straddle_dl/data.py` | straddle construction + filters from option quotes; OptionMetrics loader |
| `straddle_dl/features.py` | point-in-time features |
| `straddle_dl/models.py` | Linear / MLP / CNN / LSTM + Sharpe loss |
| `straddle_dl/train.py` | expanding window, random search, early stopping |
| `straddle_dl/backtest.py` | benchmarks, vol targeting, costs, metrics |
| `straddle_dl/standin.py` | free stand-in data: Yahoo prices + modelled option quotes |
| `straddle_dl/synthetic.py` | fully synthetic chains, for testing only |
| `run.py` | end-to-end runner |

```
pip install -r requirements.txt
python run.py --source standin --out out_standin --n-search 10 --max-epochs 40 --patience 8
python run.py --source optionmetrics --opprcd opprcd.parquet --secprd secprd.parquet --out out_om
```

## Running on real OptionMetrics data (WRDS)
Export from `optionm.opprcdYYYY` for 2004–2023, the S&P 100 secids, with a filter to keep the file
small: standard monthly expiries only, `strike_price/1000` between 0.85 and 1.15 of the stock close,
and columns `secid, date, exdate, cp_flag, strike_price, best_bid, best_offer, delta,
open_interest, ss_flag`. Export `optionm.secprd` (`secid, date, close`) for the same secids.
Pass `secid_to_ticker` if you want tickers instead of secids.

## Choices where the paper is unclear
- MACD normalisation windows use 63/252 days (Lim, Zohren & Roberts 2019) — the extracted text
  of the paper is ambiguous.
- Deep-learning positions are rebalanced daily (Eq. 1); Heston benchmarks hold the signal and the
  vol scale fixed until expiry.
- CNN kernel 3, pooling 2 (not given in the paper). Linear L1 weight 1e-4 (not given).
- Training data starts 2005; first test window 2010–2014, then 2015–2019, 2020–2023.
- Table 2 rescaling uses the full-sample realised vol (ex post), as in the paper.
