"""The two deep models: an LSTM forecaster and a 1D-CNN autoencoder.

Both take a batch of windows shaped (batch, W, F): W = 250 rows, F = column 0 (the
sensor) plus the command flags that channel_feature_mask keeps. Both give, for each
window, a prediction of the sensor at the window's scored row t, so both are scored the
same way: score of row t = |prediction - sensor[t]|.

- LSTM forecaster (forecast windows, rows t-W..t-1): predicts sensor[t] from the W rows
  before it. Dropout is active only in train() mode.
- 1D-CNN autoencoder (reconstruct windows, rows t-W+1..t): reconstructs the sensor for
  all W rows of the window. Its prediction for row t is the last position.

Conv1d expects (batch, channels, time), so the CNN transposes its input. A reshape would
give the right shape but put values from different rows and columns into the same
"time step", silently, so it is never used.

Shape of the CNN with W = 250 (kernel 7 / stride 5 / padding 3 down, kernel 5 / stride 5 up):
    (F, 250) -> Conv1d + ReLU -> (32, 50) -> Conv1d -> (8, 10), the 80-number bottleneck
    -> ConvTranspose1d + ReLU -> (32, 50) -> ConvTranspose1d + ReLU -> (16, 250)
    -> Conv1d(kernel 7, padding 3) -> (1, 250)
A down layer with kernel 7, stride 5 and padding 3 covers input positions 5i-3..5i+3 for
output i, so the last input position of each down layer is not read: position 249 of a
250-row window and position 49 of the 50-step layer. As a result the last output position
depends only on window positions 207..243 (rows t-42..t-6). It still compares that output
with sensor[t], so the CNN's score is in effect a forecast error from earlier rows.
"""

from __future__ import annotations

import torch
from torch import nn

MODELS = ("lstm", "cnn")
WINDOW_MODE = {"lstm": "forecast", "cnn": "reconstruct"}

CNN_KERNEL = 7  # down layers and the last layer
CNN_STRIDE = 5  # down and up layers; the up kernel equals the stride, so up layers never overlap
CNN_PADDING = 3


class LSTMForecaster(nn.Module):
    """nn.LSTM(F, hidden, layers, dropout) -> dropout on the last time step -> Linear(hidden, 1).

    forward(x) takes (batch, W, F) and returns (batch,): the predicted sensor value for
    the row right after the window.
    """

    window_mode = "forecast"

    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        _check_positive_int(n_features, "n_features")
        _check_positive_int(hidden, "hidden")
        _check_positive_int(layers, "layers")
        if not 0 <= dropout < 1:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.n_features = n_features
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_input(x, self.n_features)
        h, _ = self.lstm(x)  # (batch, W, hidden)
        return self.out(self.dropout(h[:, -1, :])).squeeze(-1)

    def predict_row(self, x: torch.Tensor) -> torch.Tensor:
        """Prediction for the scored row t, which comes right after the window: (batch,)."""
        return self(x)


class CNNAutoencoder(nn.Module):
    """1D convolutional autoencoder that reconstructs column 0 over the whole window.

    forward(x) takes (batch, W, F) and returns (batch, W). W must be a multiple of 25,
    because the two down layers each divide the length by 5 and the two up layers each
    multiply it by 5.
    """

    window_mode = "reconstruct"

    def __init__(self, n_features: int, encoder_channels: list[int], decoder_channels: list[int]) -> None:
        super().__init__()
        _check_positive_int(n_features, "n_features")
        if len(encoder_channels) != 2 or len(decoder_channels) != 2:
            raise ValueError("the CNN has exactly two down layers and two up layers")
        for c in (*encoder_channels, *decoder_channels):
            _check_positive_int(c, "a channel count")
        e1, e2 = encoder_channels
        d1, d2 = decoder_channels
        self.n_features = n_features
        self.net = nn.Sequential(
            nn.Conv1d(n_features, e1, CNN_KERNEL, stride=CNN_STRIDE, padding=CNN_PADDING),
            nn.ReLU(),
            nn.Conv1d(e1, e2, CNN_KERNEL, stride=CNN_STRIDE, padding=CNN_PADDING),  # bottleneck, no ReLU
            nn.ConvTranspose1d(e2, d1, CNN_STRIDE, stride=CNN_STRIDE),
            nn.ReLU(),
            nn.ConvTranspose1d(d1, d2, CNN_STRIDE, stride=CNN_STRIDE),
            nn.ReLU(),
            nn.Conv1d(d2, 1, CNN_KERNEL, padding=CNN_PADDING),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_input(x, self.n_features)
        # (batch, W, F) -> (batch, F, W): each window row becomes one time step of F channels.
        out = self.net(x.transpose(1, 2)).squeeze(1)
        if out.shape[1] != x.shape[1]:
            raise ValueError(
                f"the CNN turned a window of {x.shape[1]} rows into {out.shape[1]}; "
                "the window must be a multiple of 25"
            )
        return out

    def predict_row(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruction of the window's last row, which is the scored row t: (batch,)."""
        return self(x)[:, -1]


def _check_positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")


def _check_input(x: torch.Tensor, n_features: int) -> None:
    if x.ndim != 3 or x.shape[2] != n_features:
        raise ValueError(f"expected input (batch, W, {n_features}), got {tuple(x.shape)}")


def build_model(cfg: dict, name: str, n_features: int) -> LSTMForecaster | CNNAutoencoder:
    """Build an untrained model from the config. Call set_seed first for repeatable weights."""
    deep = cfg["deep"]
    if name == "lstm":
        p = deep["lstm"]
        return LSTMForecaster(n_features, p["hidden"], p["layers"], p["dropout"])
    if name == "cnn":
        p = deep["cnn"]
        return CNNAutoencoder(n_features, list(p["encoder_channels"]), list(p["decoder_channels"]))
    raise ValueError(f"model must be one of {MODELS}, got {name!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
