"""LSTM quantile forecaster for conformalized quantile regression."""
import numpy as np
import torch
import torch.nn as nn


class _LSTMQuantile(nn.Module):
    def __init__(self, hidden=32, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x):                  # x: (batch, L) -> (batch, 2)
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.head(out[:, -1])


class LSTMQuantileForecaster:
    """One-step-ahead LSTM predicting lower and upper quantiles via pinball loss."""

    def __init__(
        self,
        hidden=32,
        layers=1,
        epochs=15,
        lr=1e-3,
        batch=128,
        seed=0,
        quantiles=(0.05, 0.95),
    ):
        self.hidden, self.layers, self.epochs = hidden, layers, epochs
        self.lr, self.batch, self.seed = lr, batch, seed
        self.quantiles = tuple(quantiles)

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        # scaler fit on TRAINING data only (no leakage)
        self.mu, self.sd = float(y.mean()), float(y.std() + 1e-8)
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor((y - self.mu) / self.sd, dtype=torch.float32)
        taus = torch.tensor(self.quantiles, dtype=torch.float32)

        self.net = _LSTMQuantile(self.hidden, self.layers)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.batch):
                idx = perm[i:i + self.batch]
                opt.zero_grad()
                err = yt[idx].unsqueeze(-1) - self.net(Xt[idx])
                loss = torch.maximum(taus * err, (taus - 1.0) * err).sum(dim=-1).mean()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict_interval(self, X):
        self.net.eval()
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        out = self.net(Xt).numpy() * self.sd + self.mu
        out = np.sort(out, axis=-1)
        return out[:, 0], out[:, 1]

    def predict(self, X):
        q_lo, q_hi = self.predict_interval(X)
        return (q_lo + q_hi) / 2
