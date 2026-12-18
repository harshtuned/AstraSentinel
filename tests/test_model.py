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
    [("A-4", 18, 83921, 9865), ("T-1", 3, 79121, 6505)],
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
             for m in cnn.net if not isinstance(m, torch.nn.ReLU)]
    cnn(torch.randn(2, W, 18))
    for h in hooks:
        h.remove()
    assert shapes == [(32, 50), (8, 10), (32, 50), (16, 250), (1, 250)]  # bottleneck: 8 x 10 = 80


def test_cnn_needs_a_window_that_is_a_multiple_of_25(cfg):
    cnn = build_model(cfg, "cnn", 3)
    assert cnn(torch.randn(2, 50, 3)).shape == (2, 50)
    with pytest.raises(ValueError, match="multiple of 25"):
        cnn(torch.randn(2, 240, 3))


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
        CNNAutoencoder(3, [32], [32, 16])
    with pytest.raises(ValueError, match="model must be one of"):
        build_model(cfg, "gru", 3)


# ---------------------------------------------------------------- transpose, not reshape


def test_cnn_last_position_reads_window_rows_207_to_243(cfg):
    """The score of row t uses the reconstruction at the window's last position (row t).
    Kernel 7, stride 5, padding 3 never reads the last input position of a down layer, so
    that output depends on window positions 207..243 only: rows t-42 to t-6."""
    cnn = build_model(cfg, "cnn", 18)
    assert window_rows_read_by(cnn, W - 1, 18) == list(range(207, 244))


def test_cnn_middle_position_reads_nearby_rows_only(cfg):
    cnn = build_model(cfg, "cnn", 18)
    assert window_rows_read_by(cnn, 100, 18) == list(range(57, 119))


def test_a_reshape_instead_of_the_transpose_mixes_rows(cfg):
    """A reshape gives the same shapes, so only the rows it reads give it away. The two
    tests above fail for this version of the model."""
    p = cfg["deep"]["cnn"]
    set_seed(0)
    wrong = ReshapeCNN(18, list(p["encoder_channels"]), list(p["decoder_channels"]))
    assert wrong(torch.randn(2, W, 18)).shape == (2, W)  # no error
    assert window_rows_read_by(wrong, W - 1, 18) != list(range(207, 244))
    assert window_rows_read_by(wrong, 100, 18) != list(range(57, 119))


def test_cnn_treats_every_window_row_alike(cfg):
    """Shifting a window by 25 rows (one bottleneck step) shifts the reconstruction by 25 rows,
    away from the edges. With a reshape, columns would be read as time and this breaks."""
    cnn = build_model(cfg, "cnn", 5)
    set_seed(1)
    x = torch.randn(1, W + 25, 5)
    a = cnn(x[:, :W])
    b = cnn(x[:, 25:])
    torch.testing.assert_close(a[:, 75:200], b[:, 50:175])
    p = cfg["deep"]["cnn"]
    wrong = ReshapeCNN(5, list(p["encoder_channels"]), list(p["decoder_channels"]))
    wrong.load_state_dict(cnn.state_dict())
    assert not torch.allclose(wrong(x[:, :W])[:, 75:200], wrong(x[:, 25:])[:, 50:175])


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
