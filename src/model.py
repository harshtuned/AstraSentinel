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

Shape of the CNN with W = 250 (every down and up layer has kernel 5 and stride 5):
    (F, 250) -> Conv1d + ReLU -> (32, 50) -> Conv1d + ReLU -> (16, 10)
    -> flatten, Linear -> 32 numbers, the bottleneck -> Linear + ReLU, unflatten -> (16, 10)
    -> ConvTranspose1d + ReLU -> (32, 50) -> ConvTranspose1d + ReLU -> (16, 250)
    -> Conv1d(kernel 1) -> (1, 250)
- Kernel = stride, so the steps tile the window: each row is read exactly once and none is
  skipped. The dense bottleneck then mixes all of them, so every output position, including
  the scored last one, depends on every row of the window, row t included.
- No layer pads. The scored row is at the edge of the window, exactly where padding would
  mix made-up zeros into its value.
- 32 numbers for a whole window are too few to copy it, so the model has to learn what
  normal windows look like.
"""

from __future__ import annotations

import torch
from torch import nn

MODELS = ("lstm", "cnn")
WINDOW_MODE = {"lstm": "forecast", "cnn": "reconstruct"}

CNN_STEP = 5  # kernel and stride of every down and up layer, so steps neither overlap nor skip a row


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

    forward(x) takes (batch, W, F) and returns (batch, W). W is fixed when the model is built,
    because the dense bottleneck needs a fixed length. It must be a multiple of 25: the two
    down layers each divide the length by 5 and the two up layers each multiply it by 5.
    """

    window_mode = "reconstruct"

    def __init__(self, n_features: int, window: int, encoder_channels: list[int], bottleneck: int,
                 decoder_channels: list[int]) -> None:
        super().__init__()
        _check_positive_int(n_features, "n_features")
        _check_positive_int(window, "window")
        _check_positive_int(bottleneck, "bottleneck")
        if window % CNN_STEP**2:
            raise ValueError(f"the CNN needs a window that is a multiple of {CNN_STEP**2}, got {window}")
        if len(encoder_channels) != 2 or len(decoder_channels) != 2:
            raise ValueError("the CNN has exactly two down layers and two up layers")
        for c in (*encoder_channels, *decoder_channels):
            _check_positive_int(c, "a channel count")
        e1, e2 = encoder_channels
        d1, d2 = decoder_channels
        steps = window // CNN_STEP**2  # 10 for W = 250
        self.n_features = n_features
        self.window = window
        self.net = nn.Sequential(
            nn.Conv1d(n_features, e1, CNN_STEP, stride=CNN_STEP),
            nn.ReLU(),
            nn.Conv1d(e1, e2, CNN_STEP, stride=CNN_STEP),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(e2 * steps, bottleneck),
            nn.Linear(bottleneck, e2 * steps),
            nn.ReLU(),
            nn.Unflatten(1, (e2, steps)),
            nn.ConvTranspose1d(e2, d1, CNN_STEP, stride=CNN_STEP),
            nn.ReLU(),
            nn.ConvTranspose1d(d1, d2, CNN_STEP, stride=CNN_STEP),
            nn.ReLU(),
            nn.Conv1d(d2, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_input(x, self.n_features)
        if x.shape[1] != self.window:
            raise ValueError(f"this CNN was built for windows of {self.window} rows, got {x.shape[1]}")
        # (batch, W, F) -> (batch, F, W): each window row becomes one time step of F channels.
        return self.net(x.transpose(1, 2)).squeeze(1)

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
        return CNNAutoencoder(n_features, cfg["data"]["window"], list(p["encoder_channels"]),
                              p["bottleneck"], list(p["decoder_channels"]))
    raise ValueError(f"model must be one of {MODELS}, got {name!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
