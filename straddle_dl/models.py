"""Signal networks (paper Sec. 3.3). Every model maps a (batch, tau, d) window to signals in [-1, 1].

Sequence models return one signal per time step (batch, tau); window models return (batch, 1),
the signal for the last step. The loss is the negative annualised Sharpe of X * sigma_tgt/sigma * r.
"""
from __future__ import annotations

import torch
from torch import nn


class LinearModel(nn.Module):
    seq = False

    def __init__(self, d, tau, **_):
        super().__init__()
        self.fc = nn.Linear(d * tau, 1)

    def forward(self, x):
        return torch.tanh(self.fc(x.flatten(1)))

    def penalty(self):
        return self.fc.weight.abs().sum()  # L1, applied to the linear model only


class MLPModel(nn.Module):
    seq = False

    def __init__(self, d, tau, hidden=20, dropout=0.1, **_):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d * tau, hidden), nn.Tanh(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1), nn.Tanh())

    def forward(self, x):
        return self.net(x)


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k):
        super().__init__()
        self.pad = k - 1
        self.conv = nn.Conv1d(cin, cout, k, bias=True)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class CNNModel(nn.Module):
    """Two causal conv layers (tanh) -> average pooling (P) -> fully connected head (tanh)."""
    seq = False

    def __init__(self, d, tau, hidden=20, dropout=0.1, kernel=3, pool=2, **_):
        super().__init__()
        self.c1, self.c2 = CausalConv(d, hidden, kernel), CausalConv(hidden, hidden, kernel)
        self.pool = nn.AvgPool1d(pool, ceil_mode=True)
        n = (tau + pool - 1) // pool
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden * n, hidden), nn.Tanh(), nn.Linear(hidden, 1), nn.Tanh())

    def forward(self, x):
        h = x.transpose(1, 2)
        h = torch.tanh(self.c2(torch.tanh(self.c1(h))))
        h = self.drop(self.pool(h)).flatten(1)
        return self.head(h)


class LSTMModel(nn.Module):
    seq = True

    def __init__(self, d, tau, hidden=20, dropout=0.1, **_):
        super().__init__()
        self.lstm = nn.LSTM(d, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return torch.tanh(self.fc(self.drop(h))).squeeze(-1)


MODELS = {"linear": (LinearModel, 5), "mlp": (MLPModel, 5), "cnn": (CNNModel, 5), "lstm": (LSTMModel, 20)}


def sharpe_loss(signal, scaled_ret, mask=None):
    r = signal * scaled_ret
    if mask is not None:
        r = r[mask]
    return -(r.mean() / (r.std() + 1e-9)) * (252 ** 0.5)
