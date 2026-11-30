"""Fixed-window MLP one-step-ahead forecaster."""
import torch
import torch.nn as nn


class _MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):                  # x: (batch, L)
        return self.net(x).squeeze(-1)


class MLPForecaster:
    """One-step-ahead fixed-window MLP forecaster with train-only scaling."""

    def __init__(self, epochs=15, lr=1e-3, batch=128, seed=0):
        self.epochs, self.lr, self.batch, self.seed = epochs, lr, batch, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        # scaler fit on TRAINING data only (no leakage)
        self.mu, self.sd = float(y.mean()), float(y.std() + 1e-8)
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        yt = torch.tensor((y - self.mu) / self.sd, dtype=torch.float32)
        self.net = _MLP(X.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.batch):
                idx = perm[i:i + self.batch]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict(self, X):
        self.net.eval()
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        return self.net(Xt).numpy() * self.sd + self.mu
