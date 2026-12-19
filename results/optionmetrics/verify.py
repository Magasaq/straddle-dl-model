"""Reconcile the published portfolio returns without the raw market data."""
import numpy as np
import pandas as pd


def read(name):
    return pd.read_csv(name + ".csv", index_col=0)


gross, spread, net = map(read, ["gross", "spread", "net"])
summary = read("summary")
assert net.index.is_unique and net.index.is_monotonic_increasing
assert (spread >= 0).all().all()
pd.testing.assert_frame_equal(gross - spread, net, atol=1e-12)
annual = (1 + net).groupby(pd.to_datetime(net.index).year.astype("int64")).prod() - 1
pd.testing.assert_frame_equal(annual, read("years"), check_names=False, atol=1e-12)
for column, returns in [("Gross total", gross), ("Half cost", gross - spread / 2),
                        ("Total return", net)]:
    np.testing.assert_allclose((1 + returns).prod() - 1, summary.loc[returns.columns, column], atol=1e-12)
wealth = (1 + net).cumprod()
np.testing.assert_allclose(wealth.iloc[-1] * 10000, summary.loc[net.columns, "Ending $"])
drawdown = wealth / wealth.cummax().clip(lower=1) - 1
np.testing.assert_allclose(drawdown.min(), summary.loc[net.columns, "Max drawdown"])
print(f"Verified {len(net.columns)} strategies across {len(net)} sessions.")
