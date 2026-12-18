# Stand-in results (free data), out of sample 2010-2023

Data: real daily prices for 102 current S&P 100 stocks (Yahoo Finance), straddles priced with
Black-Scholes at a modelled implied vol (stock realised vol x VIX / S&P 500 realised vol).
22,619 monthly straddles, 473k daily returns. Search budget reduced from the paper's
(Linear/MLP 12 configs, CNN 8, LSTM 40; max 30 epochs, patience 6) to fit in about an hour on 4 CPUs.

Sharpe ratio, rescaled to 15% vol, no costs:

| Strategy | Stand-in | Paper (Table 2) |
|---|---|---|
| LSTM | 2.16 | 1.33 |
| Linear | 2.08 | 1.29 |
| MLP | 1.68 | 0.90 |
| CNN | 1.57 | 0.55 |
| Best benchmark | TSMOM 1.68 | TSMR 0.76 |
| Long only | -1.93 | positive |

With 50 bps costs: LSTM 1.66, Linear 1.91, TSMOM 1.34.

Caveat: the benchmarks flip sign versus the paper (momentum wins, long-only loses) because the
modelled implied vol is a smoothed function of past realised vol plus the market's VIX premium.
That creates artificial trends and a built-in cost to owning straddles. The deep-learning numbers
measure how well the models learn those modelled dynamics, not real option-market behaviour.
Full tables: results/ (table1_raw.csv, table2_rescaled.csv, table3_costs_sharpe.csv, hparams_*.csv).
