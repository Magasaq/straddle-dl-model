# Kaggle paper-feature backtest

This is a paper-inspired run of the straddle model using Kaggle's
OptionMetrics 2010–2023 equity-options files. It retains the existing selected
40-ticker input universe; split and price-history exclusions leave 35 tickers.
The out-of-sample period is January 2015 through August 2023.

The models use the paper's 15 features: five normalized-return windows, three
MACD signals, four option-momentum windows, call/put log-moneyness, and days to
expiry. The Kaggle source has implied-volatility and Greek columns, but the
filtered monthly shards used here retain implied volatility only; gamma, theta,
and vega are absent. The paper excludes implied volatility and Greeks, so none
were included in the baseline inputs. MACD normalization uses 5-session price
and 20-session signal standard deviations.

Training is not gross-Sharpe-only: the Sharpe loss applies a fixed 50-bps
turnover penalty. Evaluation instead charges the observed half bid-ask spread,
so the training penalty is only an approximation and is not calibrated to the
realized contract-level costs.

| Model | Gross return | Half-cost return | Net return | Ending value from $10,000 |
|---|---:|---:|---:|---:|
| Linear | +25.22% | +5.92% | -10.41% | $8,959 |
| MLP | +28.11% | +5.80% | -12.63% | $8,737 |
| CNN | +15.09% | -0.66% | -14.26% | $8,574 |
| LSTM | +11.55% | +5.66% | +0.08% | $10,008 |
| Always long | +46.24% | +20.44% | -0.81% | $9,919 |

This is not an exact replication of the paper. The universe is not a
point-in-time S&P 100; May 2015 is absent; the search uses five configurations
per model rather than 100, with patience 5 rather than 25; and the historical
marking, execution-cost, and portfolio procedures are adapted. The LSTM's
slight positive net return is effectively breakeven, not evidence of robust
profitability. See [the interactive report](report.html) for the full methods
and limitations.

The CSVs contain portfolio-level outputs only. No raw Kaggle data or full
model panel is included.
