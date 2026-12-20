# Kaggle multi-seed experiment results

This bundle contains the three prioritized follow-up experiments, each run with
seeds 0, 1, and 2:

- Paper features with the fixed 50-bps training turnover penalty.
- Paper features with a training-sample median half-spread penalty.
- The fixed 50-bps penalty with added realized-volatility and IV features.

The out-of-sample period is January 2015 through August 2023, covering 35
tickers, 2,127 active realized dates, and 2,172 sessions. The paper-feature
runs contain 3,550 straddles; the volatility-feature runs contain 3,518.

## Results

Mean cumulative net returns across the three paper-feature/fixed-cost seeds:

| Model | Mean return | 95% bootstrap interval |
|---|---:|---:|
| Linear | -13.2% | -27.7% to +8.2% |
| MLP | -15.6% | -29.3% to +4.3% |
| CNN | -8.7% | -20.6% to +2.7% |
| LSTM | -5.2% | -18.2% to +6.3% |

All four return intervals include zero. The seed-0 LSTM result is not robust
across seeds.

The paired training-cost comparison showed an MLP return difference of +8.1
percentage points (95% interval +1.0 to +14.2) and Sharpe difference of +0.33
(+0.05 to +0.72) for the median-spread objective versus fixed 50 bps. This is
exploratory: there are only three seeds and the multiple model comparisons are
not adjusted.

Adding the volatility and IV features did not produce a distinguishable
paired return or Sharpe change for any of the four models. The skew feature is
a proxy based on nearest available same-day call/put quotes with absolute
deltas between 0.10 and 0.40, not an interpolated exact 25-delta measure.
Gamma, theta, and vega are absent from the filtered monthly shards.

## Method and limitations

The baseline already trains with a fixed 50-bps turnover penalty; it is not a
gross-Sharpe-only objective. The median-spread runs estimate training costs
from non-stale training observations only (127.45 bps in the first window and
144.66 bps in the second). All runs are evaluated using observed half-spreads.
The bootstrap uses 5,000 replicates, 20-session circular blocks, and seed
271828, resampling both training seeds and dates.

The search used five configurations per model rather than the paper's 100, and
patience 5 rather than 25. These results are not an exact paper replication;
the intervals are uncertain with only three seeds.

`report.html` is the seed-0 paper-feature baseline dashboard, not a
multi-seed report. Use the CSVs below for the aggregated results. `runs.csv`
contains paths relative to the original experiment workspace; neither raw
Kaggle data nor the model panel is included.

- [Bootstrap summary](./bootstrap_summary.csv)
- [Paired variant comparisons](./paired_variant_differences.csv)
- [Per-seed metrics](./metrics_by_seed.csv)
- [Paired Sharpe comparisons](./paired_sharpe_differences.csv)
- [Run metadata](./runs.csv)
- [Seed-0 baseline report](./report.html)
