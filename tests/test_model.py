"""Tests for src/model.py: the LSTM forecaster and the 1D-CNN autoencoder.

Parameter counts use the real feature masks of A-4 and T-1 (data folder from config.yaml).
Everything else uses random inputs, so no training is needed.
"""

import copy

import pytest
import torch

from src.dataset import channel_feature_mask
from src.model import CNNAutoencoder, LSTMForecaster, build_model, count_parameters
from src.utils import load_config, set_seed

W = 250


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def window_rows_read_by(model, out_position: int, n_features: int, window: int = W) -> list[int]:
    """Window positions whose values change model(x)[:, out_position] (non-zero gradient)."""
    set_seed(0)
    x = torch.randn(8, window, n_features, requires_grad=True)
    model(x)[:, out_position].sum().backward()
    return torch.nonzero(x.grad.abs().sum(dim=(0, 2))).flatten().tolist()


class ReshapeCNN(CNNAutoencoder):
    """The CNN with its transpose replaced by a reshape: same shapes, rows and columns mixed."""

    def forward(self, x):
        return self.net(x.reshape(x.shape[0], x.shape[2], x.shape[1])).squeeze(1)


# ---------------------------------------------------------------- parameter counts


@pytest.mark.parametrize(
    "chan, n_features, lstm_params, cnn_params",
    [("A-4", 18, 83921, 21105), ("T-1", 3, 79121, 18705)],
)
def test_parameter_counts(cfg, chan, n_features, lstm_params, cnn_params):
    f = int(channel_feature_mask(cfg, chan).sum())  # column 0 plus the kept flags
    assert f == n_features
    assert count_parameters(build_model(cfg, "lstm", f)) == lstm_params
    assert count_parameters(build_model(cfg, "cnn", f)) == cnn_params


def test_lstm_layers_match_the_design(cfg):
    model = build_model(cfg, "lstm", 18)
    lstm = model.lstm
    assert (lstm.input_size, lstm.hidden_size, lstm.num_layers) == (18, 80, 2)
    assert lstm.batch_first and lstm.dropout == pytest.approx(0.3)
    assert model.dropout.p == pytest.approx(0.3)
    assert (model.out.in_features, model.out.out_features) == (80, 1)


# ---------------------------------------------------------------- shapes


def test_output_shapes(cfg):
    x = torch.randn(5, W, 18)
    assert build_model(cfg, "lstm", 18)(x).shape == (5,)
    cnn = build_model(cfg, "cnn", 18)
    assert cnn(x).shape == (5, W)
    assert cnn.predict_row(x).shape == (5,)
    assert torch.equal(cnn.predict_row(x), cnn(x)[:, -1])


def test_cnn_layer_shapes(cfg):
    cnn = build_model(cfg, "cnn", 18)
    shapes = []
    hooks = [m.register_forward_hook(lambda m, i, o: shapes.append(tuple(o.shape[1:])))
             for m in cnn.net if not isinstance(m, (torch.nn.ReLU, torch.nn.Flatten))]
    cnn(torch.randn(2, W, 18))
    for h in hooks:
        h.remove()
    # Conv1d, Conv1d, bottleneck, dense back up, unflatten, two ConvTranspose1d, Conv1d(kernel 1)
    assert shapes == [(32, 50), (16, 10), (32,), (160,), (16, 10), (32, 50), (16, 250), (1, 250)]


def test_cnn_window_length_is_checked():
    cnn = CNNAutoencoder(3, 50, [32, 16], 32, [32, 16])
    assert cnn(torch.randn(2, 50, 3)).shape == (2, 50)
    with pytest.raises(ValueError, match="built for windows of 50 rows"):
        cnn(torch.randn(2, 75, 3))
    with pytest.raises(ValueError, match="multiple of 25"):
        CNNAutoencoder(3, 240, [32, 16], 32, [32, 16])


@pytest.mark.parametrize("name", ["lstm", "cnn"])
def test_wrong_input_shape_raises(cfg, name):
    model = build_model(cfg, name, 18)
    with pytest.raises(ValueError, match="expected input"):
        model(torch.randn(2, W, 17))
    with pytest.raises(ValueError, match="expected input"):
        model(torch.randn(W, 18))


def test_bad_settings_raise(cfg):
    with pytest.raises(ValueError):
        LSTMForecaster(0, 80, 2, 0.3)
    with pytest.raises(ValueError):
        LSTMForecaster(3, 80, 2, 1.0)
    with pytest.raises(ValueError):
        CNNAutoencoder(3, W, [32], 32, [32, 16])
    with pytest.raises(ValueError):
        CNNAutoencoder(3, W, [32, 16], 0, [32, 16])
    with pytest.raises(ValueError, match="model must be one of"):
        build_model(cfg, "gru", 3)


# ---------------------------------------------------------------- each model sees the most recent row


class EarlierCNN(torch.nn.Module):
    """The two earlier CNN layouts, kept only to show that the checks below reject them.

    Version 1: down layers with kernel 7, stride 5, padding 3. Output step i reads input
    positions 5i-3..5i+3, so the last position of each down layer's input is never read.
    Version 2: down layers with kernel 5, stride 5, no padding, so row t is read. But without
    a dense layer each output position only sees its own 25-row block.
    Both end in a kernel-7 layer with padding 3, which mixes zeros into the scored position.
    """

    def __init__(self, version, n_features):
        super().__init__()
        kernel, pad = {1: (7, 3), 2: (5, 0)}[version]
        self.net = torch.nn.Sequential(
            torch.nn.Conv1d(n_features, 32, kernel, stride=5, padding=pad),
            torch.nn.ReLU(),
            torch.nn.Conv1d(32, 8, kernel, stride=5, padding=pad),
            torch.nn.ConvTranspose1d(8, 32, 5, stride=5),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose1d(32, 16, 5, stride=5),
            torch.nn.ReLU(),
            torch.nn.Conv1d(16, 1, 7, padding=3),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2)).squeeze(1)

    def predict_row(self, x):
        return self(x)[:, -1]


def windows_changed_by_row(model, row, n_features=18, n_windows=8):
    """Change one input row in each of 8 random windows. In how many does the prediction for
    the scored row t change?"""
    set_seed(0)
    x = torch.randn(n_windows, W, n_features)
    moved = x.clone()
    moved[:, row] += 1.0
    model.eval()
    with torch.no_grad():
        return int((model.predict_row(moved) != model.predict_row(x)).sum())


def test_lstm_prediction_for_row_t_uses_row_t_minus_1(cfg):
    set_seed(0)
    lstm = build_model(cfg, "lstm", 18)
    assert windows_changed_by_row(lstm, W - 1) == 8  # the window ends at row t-1


@pytest.mark.parametrize("row", [0, 125, 249])
def test_cnn_last_position_uses_the_first_middle_and_last_row(cfg, row):
    set_seed(0)
    cnn = build_model(cfg, "cnn", 18)
    assert windows_changed_by_row(cnn, row) == 8  # row 249 of the window is row t


@pytest.mark.parametrize("version, changed", [(1, [0, 0, 0]), (2, [0, 0, 8])])
def test_both_earlier_cnn_layouts_fail_that_check(version, changed):
    set_seed(0)
    old = EarlierCNN(version, 18)
    assert [windows_changed_by_row(old, row) for row in (0, 125, 249)] == changed


def test_cnn_last_position_depends_on_every_row_of_the_window(cfg):
    set_seed(0)
    assert window_rows_read_by(build_model(cfg, "cnn", 18), W - 1, 18) == list(range(W))
    # What the last position could see before: rows t-42..t-6, then only the last 25 rows.
    assert window_rows_read_by(EarlierCNN(1, 18), W - 1, 18) == list(range(207, 244))
    assert window_rows_read_by(EarlierCNN(2, 18), W - 1, 18) == list(range(225, 250))


def test_no_cnn_layer_pads(cfg):
    convs = [m for m in build_model(cfg, "cnn", 18).modules()
             if isinstance(m, (torch.nn.Conv1d, torch.nn.ConvTranspose1d))]
    assert len(convs) == 5
    assert all(m.padding == (0,) for m in convs)
    assert convs[-1].kernel_size == (1,)


# ---------------------------------------------------------------- transpose, not reshape


def first_layer_input(model, x):
    """What the first Conv1d is given, shape (batch, F, W)."""
    seen = []
    hook = model.net[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].detach()))
    model(x)
    hook.remove()
    return seen[0]


def rows_read_by_first_layer_step(model, step, n_features):
    """Window rows that change output step `step` of the first Conv1d (non-zero gradient)."""
    seen = []
    hook = model.net[0].register_forward_hook(lambda module, args, out: seen.append(out))
    set_seed(0)
    x = torch.randn(8, W, n_features, requires_grad=True)
    model(x)
    hook.remove()
    seen[0][:, :, step].sum().backward()
    return torch.nonzero(x.grad.abs().sum(dim=(0, 2))).flatten().tolist()


def test_cnn_reads_each_row_as_one_time_step(cfg):
    """The dense bottleneck mixes all rows, so the output can't show whether rows and columns
    were swapped correctly. The first layer can: its step i must read rows 5i..5i+4 only."""
    cnn = build_model(cfg, "cnn", 18)
    x = torch.randn(2, W, 18)
    given = first_layer_input(cnn, x)
    for t in (0, 125, 249):
        assert torch.equal(given[:, :, t], x[:, t, :])
    assert rows_read_by_first_layer_step(cnn, 7, 18) == [35, 36, 37, 38, 39]
    assert rows_read_by_first_layer_step(cnn, 49, 18) == [245, 246, 247, 248, 249]


def test_a_reshape_instead_of_the_transpose_mixes_rows(cfg):
    """A reshape raises no error and gives the same output shape, but fails the check above."""
    p = cfg["deep"]["cnn"]
    set_seed(0)
    wrong = ReshapeCNN(18, W, p["encoder_channels"], p["bottleneck"], p["decoder_channels"])
    x = torch.randn(2, W, 18)
    assert wrong(x).shape == (2, W)
    assert not torch.equal(first_layer_input(wrong, x)[:, :, 125], x[:, 125, :])
    assert rows_read_by_first_layer_step(wrong, 7, 18) != [35, 36, 37, 38, 39]


# ---------------------------------------------------------------- dropout


def test_lstm_dropout_is_active_only_in_train_mode(cfg):
    model = build_model(cfg, "lstm", 3)
    x = torch.randn(16, 60, 3)
    model.train()
    assert not torch.equal(model(x), model(x))
    model.eval()
    assert torch.equal(model(x), model(x))


def test_build_model_does_not_change_the_config(cfg):
    before = copy.deepcopy(cfg["deep"])
    build_model(cfg, "lstm", 3)
    build_model(cfg, "cnn", 3)
    assert cfg["deep"] == before
