# Historical equity options backtest

**January 2, 2015 through August 18, 2023** · 35 stocks · 3,553 straddles · 2,172 market sessions

Download [the interactive dashboard](report.html) and open it locally to compare two strategies at midpoint prices, half the estimated cost, or full estimated spreads.

| Strategy | Gross return | Net return | Net annualized | Net max drawdown | Final value of $10,000 |
|---|---:|---:|---:|---:|---:|
| Linear | +21.27% | −30.99% | −4.21% | −36.63% | $6,901 |
| MLP | +11.88% | −30.15% | −4.08% | −30.75% | $6,985 |
| CNN | +3.09% | −34.51% | −4.79% | −38.43% | $6,549 |
| LSTM | +7.49% | −4.98% | −0.59% | −8.51% | $9,502 |
| Always long | +44.70% | −1.86% | −0.22% | −24.47% | $9,814 |

All four models lost money after estimated execution costs. The LSTM made smaller daily signal changes and took smaller positions on average. Its annualized net volatility was 2.00% versus 7.30% for always buying straddles. Lower exposure helps explain its smaller drawdown. With half the estimated spread charge, the LSTM gained 1.06% over the entire test.

## Method and limitations

The historical run used [Kaggle OptionMetrics equity quotes](https://www.kaggle.com/datasets/meliodaz/optionmetrics-10to24-sc1-ec123) from January 2010 through August 2023 and Yahoo Finance closes with splits reversed. May 2015 was missing, so both affected rolls were skipped. The retrospective stock selection and exclusions for splits and incomplete price histories introduce selection bias.

The models sized monthly near-the-money straddles with initially delta-neutral weights. Training maximized gross Sharpe with expanding windows starting the tests in 2015 and 2020, five configurations per model and up to 25 epochs. Signals executed one session later within each contract. Missing quotes froze positions on about 7.9% of stock days. Missing legs used the previous mark floored at intrinsic value. Expiration settled at intrinsic value.

Costs estimate half the quoted spread on each traded leg when entering or resizing. Results omit commissions, financing and margin constraints. The historical run used custom data handling and execution assumptions described in the dashboard. The repository's default runner uses different assumptions.

## Data files

- [Performance summary](summary.csv), [calendar returns](years.csv) and [selected model parameters](parameters.csv)
- [Gross daily returns](gross.csv), [estimated daily spread charges](spread.csv) and [net daily returns](net.csv) in decimal units

Run `python3 verify.py` from this directory to reconcile the tables from the daily series. The published files contain portfolio results only.
