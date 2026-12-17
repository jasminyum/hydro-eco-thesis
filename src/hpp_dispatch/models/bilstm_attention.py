"""One-step inflow model: BiLSTM encoder and temporal attention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class AttnBiLSTM(nn.Module):
    """Qin-style temporal attention over a bidirectional LSTM encoding."""

    def __init__(self, n_features: int, hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attn = nn.Linear(2 * hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.lstm(x)
        weights = torch.softmax(self.attn(encoded), dim=1)
        context = (encoded * weights).sum(dim=1)
        return self.head(self.drop(context)).squeeze(-1)


@dataclass
class InflowModel:
    network: AttnBiLSTM
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: float
    y_scale: float

    def predict_windows(self, windows: np.ndarray) -> np.ndarray:
        scaled = (windows - self.x_mean) / self.x_scale
        self.network.eval()
        with torch.no_grad():
            pred = self.network(torch.from_numpy(scaled.astype(np.float32))).numpy()
        return pred * self.y_scale + self.y_mean


def fit_inflow_model(
    windows: np.ndarray,
    target: np.ndarray,
    epochs: int = 8,
    batch_size: int = 32,
    hidden: int = 32,
    patience: int = 3,
    seed: int = 42,
) -> InflowModel:
    """Fit on the leading 85 percent of `windows` and early-stop on the rest."""
    if len(windows) < 32:
        raise ValueError("Need at least 32 windows to fit the inflow network")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    split = max(16, int(len(windows) * 0.85))
    x_mean = windows[:split].mean(axis=(0, 1))
    x_scale = windows[:split].std(axis=(0, 1))
    x_scale = np.where(x_scale > 1e-6, x_scale, 1.0)
    y_mean = float(target[:split].mean())
    y_scale = float(target[:split].std() + 1e-6)

    def pack(x, y):
        xs = ((x - x_mean) / x_scale).astype(np.float32)
        ys = ((y - y_mean) / y_scale).astype(np.float32)
        return torch.from_numpy(xs), torch.from_numpy(ys)

    x_train, y_train = pack(windows[:split], target[:split])
    x_val, y_val = pack(windows[split:], target[split:])
    model = AttnBiLSTM(windows.shape[-1], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best_state = None
    best_val = np.inf
    stale = 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(x_val), y_val))
        if val < best_val - 1e-5:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return InflowModel(model, x_mean, x_scale, y_mean, y_scale)
