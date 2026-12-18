"""Tests for src/train.py: early stopping, scoring alignment, no leaks, repeatability, resume.

Training tests use small made-up channels written to tmp_path, with a window of 50 rows
(the CNN needs a multiple of 25) and a few epochs, so they run in seconds. Every output
folder is in tmp_path too. Real-data tests read the data folder named in config.yaml.
"""

import contextlib
import copy
import csv
import importlib
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.baselines import last_value_scores
from src.dataset import WindowDataset, channel_feature_mask, load_channel, time_split
from src.model import MODELS, WINDOW_MODE, build_model
from src.train import (
    EarlyStopping,
    fit,
    load_channel_data,
    load_checkpoint,
    make_datasets,
    output_paths,
    predict,
    require_finished,
    score_dataset,
    train_all,
    train_channel,
)
from src.utils import load_config, set_seed

SMALL_W = 50
N_FEATURES = 4  # sensor + 3 flags in the made-up channels


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def quiet(*_args, **_kwargs):
    pass


def made_up_channel(seed, n_rows, sensor=None):
    """A slow sine-like sensor plus three 0/1 flags that change, shape (n_rows, 4)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_rows)
    if sensor is None:
        sensor = 0.6 * np.sin(2 * np.pi * t / 37) + 0.05 * rng.standard_normal(n_rows)
    flags = (rng.random((n_rows, N_FEATURES - 1)) < 0.2).astype(np.float32)
    return np.c_[sensor, flags].astype(np.float32)


def small_cfg(tmp_path, channels, *, max_epochs=3, patience=2, seed=42):
    """A config for made-up channels: {name: (train array, test array)} saved under tmp_path."""
    cfg = copy.deepcopy(load_config())
    data_dir = tmp_path / "data"
    for split in ("train", "test"):
        (data_dir / split).mkdir(parents=True, exist_ok=True)
    lines = ["chan_id,spacecraft,anomaly_sequences,class,num_values"]
    for chan, (train, test) in channels.items():
        np.save(data_dir / "train" / f"{chan}.npy", train)
        np.save(data_dir / "test" / f"{chan}.npy", test)
        lines.append(f'{chan},SMAP,"[[{len(test) - 40}, {len(test) - 20}]]",[point],{len(test)}')
    labels = tmp_path / "labels.csv"
    labels.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg["paths"]["data_dir"] = data_dir
    cfg["paths"]["labels_csv"] = labels
    out = tmp_path / "out"
    cfg["outputs"] = {k: out / k for k in ("results_dir", "scores_dir", "checkpoints_dir",
                                            "loss_history_dir", "figures_dir")}
    cfg["seed"] = seed
    cfg["data"]["window"] = SMALL_W
    cfg["data"]["n_features"] = {"SMAP": N_FEATURES, "MSL": N_FEATURES}
    cfg["deep"].update(batch_size=16, max_epochs=max_epochs, patience=patience, score_batch_size=64)
    return cfg


def with_outputs(cfg, folder):
    """The same config, writing to another folder."""
    cfg = copy.deepcopy(cfg)
    cfg["outputs"] = {k: folder / k for k in cfg["outputs"]}
    return cfg


def load_scores(cfg, name, chan):
    with np.load(output_paths(cfg, name, chan)["scores"]) as z:
        return {k: z[k] for k in z.files}


def assert_same_weights(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


# ---------------------------------------------------------------- early stopping rules


def test_early_stopping_stops_after_patience_epochs_without_a_real_improvement():
    stopper = EarlyStopping(patience=3, min_delta=0.01)
    for loss in [1.0, 0.5, 0.6, 0.7]:
        stopper.update(loss)
        assert not stopper.stop
    stopper.update(0.8)
    assert stopper.stop and stopper.lowest_epoch == 2


def test_early_stopping_restores_the_lowest_epoch_even_after_a_small_improvement():
    # Epochs 3 to 5 improve by less than min_delta: they don't reset the patience counter,
    # but epoch 5 still has the lowest loss of all, so its weights are the ones restored.
    stopper = EarlyStopping(patience=3, min_delta=0.01)
    lowest_flags = [stopper.update(loss) for loss in [1.0, 0.5, 0.499, 0.498, 0.497]]
    assert lowest_flags == [True, True, True, True, True]
    assert stopper.stop
    assert (stopper.lowest_epoch, stopper.lowest) == (5, 0.497)


def test_early_stopping_counts_an_improvement_of_at_least_min_delta():
    stopper = EarlyStopping(patience=1, min_delta=0.25)
    stopper.update(1.0)
    stopper.update(0.5)  # 0.5 below the reference: a real improvement
    assert not stopper.stop
    stopper.update(0.375)  # 0.125 below: not enough
    assert stopper.stop and stopper.lowest_epoch == 3


def test_early_stopping_keeps_the_earlier_epoch_on_a_tie_and_rejects_nan():
    stopper = EarlyStopping(patience=5, min_delta=0.0)
    stopper.update(0.5)
    assert not stopper.update(0.5)
    assert stopper.lowest_epoch == 1
    with pytest.raises(ValueError, match="validation loss"):
        stopper.update(math.nan)
    with pytest.raises(ValueError):
        EarlyStopping(patience=0, min_delta=0.0)


# ---------------------------------------------------------------- alignment and no future data


class LastValueForecaster(torch.nn.Module):
    """Predicts that row t equals row t-1: the last sensor value of a forecast window."""

    window_mode = "forecast"

    def predict_row(self, x):
        return x[:, -1, 0]


class ZeroReconstructor(torch.nn.Module):
    """Reconstructs every row as 0, so the score of row t is |sensor[t]|."""

    window_mode = "reconstruct"

    def predict_row(self, x):
        return torch.zeros(x.shape[0])


def test_forecast_scores_belong_to_row_w_plus_i(cfg):
    window = cfg["data"]["window"]
    data = load_channel_data(cfg, "A-4")
    test_ds = WindowDataset(data.test, window, mode="forecast")
    scores = score_dataset(LastValueForecaster(), test_ds, 512, torch.device("cpu"))
    _, expected = last_value_scores(data.train[:, 0], data.test[:, 0], data.val_targets.start, window)
    assert len(scores) == 8080 - 250 == len(expected)
    np.testing.assert_array_equal(scores, expected)


def test_reconstruct_scores_belong_to_row_w_plus_i(cfg):
    window = cfg["data"]["window"]
    data = load_channel_data(cfg, "A-4")
    test_ds = WindowDataset(data.test, window, mode="reconstruct")
    scores = score_dataset(ZeroReconstructor(), test_ds, 512, torch.device("cpu"))
    np.testing.assert_array_equal(scores, np.abs(data.test[window:, 0].astype(np.float64)))


@pytest.mark.parametrize("name", MODELS)
def test_changing_row_t_never_changes_an_earlier_score(cfg, name):
    window = cfg["data"]["window"]
    data = load_channel_data(cfg, "A-4")
    arr = data.test[:800].copy()  # the first 800 test rows keep this test fast
    set_seed(0)
    model = build_model(cfg, name, data.n_features)
    t = 500
    before = score_dataset(model, WindowDataset(arr, window, mode=WINDOW_MODE[name]), 512, torch.device("cpu"))
    arr[t, 0] += 0.5
    arr[t, 1:] = 1 - arr[t, 1:]  # flip every kept flag too
    after = score_dataset(model, WindowDataset(arr, window, mode=WINDOW_MODE[name]), 512, torch.device("cpu"))
    i = t - window  # score i belongs to raw row W + i
    np.testing.assert_array_equal(after[:i], before[:i])
    assert after[i] != before[i]  # the score of row t itself compares with sensor[t]
    assert np.flatnonzero(after != before).min() == i


def test_cnn_prediction_is_the_last_window_position(tmp_path):
    cfg = small_cfg(tmp_path, {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300))})
    data = load_channel_data(cfg, "X-1")
    _, val_ds, _ = make_datasets(data, SMALL_W, "reconstruct")
    set_seed(0)
    model = build_model(cfg, "cnn", data.n_features).eval()
    pred, actual = predict(model, val_ds, 64, torch.device("cpu"))
    x = torch.stack([val_ds[i][0] for i in range(len(val_ds))])
    with torch.no_grad():
        recon = model(x)
    # predict() runs batches of 64 and this runs all 70 at once: same values up to float rounding.
    np.testing.assert_allclose(pred, recon[:, -1].numpy(), rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(actual, x[:, -1, 0].numpy())


def test_cnn_validation_loss_is_the_last_position_only(tmp_path, monkeypatch):
    # Runs fit() itself. Each time fit() hands a loss to the early stopping, the same loss is
    # worked out here from the model as it is at that moment, over the last position and over
    # the whole window.
    cfg = small_cfg(tmp_path, {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300))}, max_epochs=4, patience=4)
    data = load_channel_data(cfg, "X-1")
    train_ds, val_ds, _ = make_datasets(data, SMALL_W, "reconstruct")
    x = torch.stack([val_ds[i][0] for i in range(len(val_ds))])
    set_seed(0)
    model = build_model(cfg, "cnn", data.n_features)
    used, last_position, whole_window = [], [], []

    class RecordingStopper(EarlyStopping):
        def update(self, loss):
            with torch.no_grad():
                squared = (model(x) - x[:, :, 0]).double() ** 2
            used.append(loss)
            last_position.append(float(squared[:, -1].mean()))
            whole_window.append(float(squared.mean()))
            return super().update(loss)

    monkeypatch.setattr("src.train.EarlyStopping", RecordingStopper)
    result = fit(cfg, model, train_ds, val_ds, torch.device("cpu"), log=quiet)
    assert len(used) == 4
    assert used == pytest.approx(last_position, rel=1e-5)
    # The two losses differ by at least 100 times that tolerance, so the check can tell them apart.
    assert all(abs(a - b) > 1e-3 * b for a, b in zip(last_position, whole_window))
    assert result.best_val_loss == min(used)
    assert [e.val_loss for e in result.history] == used


def test_predict_rejects_the_wrong_window_mode(cfg):
    data = load_channel_data(cfg, "A-4")
    ds = WindowDataset(data.test[:400], 250, mode="reconstruct")
    with pytest.raises(ValueError, match="forecast windows"):
        predict(build_model(cfg, "lstm", data.n_features), ds, 64, torch.device("cpu"))


# ---------------------------------------------------------------- real data: rows and mask


def test_a4_channel_data_uses_the_training_mask_and_the_time_split(cfg):
    data = load_channel_data(cfg, "A-4")
    mask = channel_feature_mask(cfg, "A-4")
    raw = load_channel("A-4", "test", cfg["paths"]["data_dir"], 25)
    np.testing.assert_array_equal(data.mask, mask)
    np.testing.assert_array_equal(data.test, raw[:, mask])
    assert data.n_features == 18
    assert (data.train_targets, data.val_targets) == (range(250, 2202), range(2202, 2690))


@pytest.mark.parametrize("name", MODELS)
def test_d12_trains_with_its_49_windows_in_one_small_batch(cfg, tmp_path, name):
    cfg = with_outputs(cfg, tmp_path)
    cfg["deep"]["max_epochs"] = 1
    run = train_channel(cfg, name, "D-12", torch.device("cpu"), log=quiet)
    scores = load_scores(cfg, name, "D-12")
    assert run.checkpoint["epochs_run"] == 1
    assert scores["val_first_row"] == 250 + 49 and len(scores["val_scores"]) == 13
    assert scores["test_first_row"] == 250
    assert run.checkpoint["n_features"] == 1  # every column is constant in training: the sensor only
    assert len(scores["test_scores"]) == len(load_channel("D-12", "test", cfg["paths"]["data_dir"], 25)) - 250


# ---------------------------------------------------------------- training: no leaks, repeatable


@pytest.mark.parametrize("name", MODELS)
def test_test_rows_change_neither_the_weights_nor_the_validation_scores(tmp_path, name):
    train = made_up_channel(1, 400)
    test_a = made_up_channel(2, 300)
    test_b = test_a.copy()
    test_b[:, 0] = -test_b[:, 0] + 0.3  # a different sensor
    test_b[:, 1:] = 1 - test_b[:, 1:]  # and different flags
    cfg_a = small_cfg(tmp_path / "a", {"X-1": (train, test_a)})
    cfg_b = small_cfg(tmp_path / "b", {"X-1": (train, test_b)})
    run_a = train_channel(cfg_a, name, "X-1", torch.device("cpu"), log=quiet)
    run_b = train_channel(cfg_b, name, "X-1", torch.device("cpu"), log=quiet)
    assert_same_weights(run_a.checkpoint["state_dict"], run_b.checkpoint["state_dict"])
    a, b = load_scores(cfg_a, name, "X-1"), load_scores(cfg_b, name, "X-1")
    np.testing.assert_array_equal(a["val_scores"], b["val_scores"])
    losses = [[h[:3] for h in run.checkpoint["history"]] for run in (run_a, run_b)]  # not the timings
    assert losses[0] == losses[1]
    assert not np.array_equal(a["test_scores"], b["test_scores"])


@pytest.mark.parametrize("name", MODELS)
def test_same_seed_gives_identical_scores_and_another_seed_does_not(tmp_path, name):
    channels = {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300))}
    cfg = small_cfg(tmp_path, channels)
    first = train_channel(cfg, name, "X-1", torch.device("cpu"), log=quiet)
    again = train_channel(with_outputs(cfg, tmp_path / "again"), name, "X-1", torch.device("cpu"), log=quiet)
    assert again.status == "trained"
    assert_same_weights(first.checkpoint["state_dict"], again.checkpoint["state_dict"])
    s1, s2 = load_scores(cfg, name, "X-1"), load_scores(with_outputs(cfg, tmp_path / "again"), name, "X-1")
    for key in ("val_scores", "test_scores"):
        np.testing.assert_array_equal(s1[key], s2[key])
    other = small_cfg(tmp_path / "other", channels, seed=7)
    other_run = train_channel(other, name, "X-1", torch.device("cpu"), log=quiet)
    a, b = first.checkpoint["state_dict"], other_run.checkpoint["state_dict"]
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_scoring_twice_gives_identical_scores_so_dropout_is_off(cfg):
    data = load_channel_data(cfg, "A-4")
    ds = WindowDataset(data.test[:600], 250, mode="forecast")
    set_seed(0)
    model = build_model(cfg, "lstm", data.n_features)
    model.train()  # predict() must switch dropout off by itself
    first = score_dataset(model, ds, 512, torch.device("cpu"))
    model.train()
    second = score_dataset(model, ds, 512, torch.device("cpu"))
    np.testing.assert_array_equal(first, second)
    # With dropout on, two passes would differ, so the check above can fail.
    x = torch.stack([ds[i][0] for i in range(64)])
    model.train()
    with torch.no_grad():
        assert not torch.equal(model(x), model(x))


@pytest.mark.parametrize("name", MODELS)
def test_seeds_are_reset_before_each_channel(tmp_path, name):
    channels = {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300)),
                "X-2": (made_up_channel(3, 450), made_up_channel(4, 320))}
    cfg = small_cfg(tmp_path, channels)
    other = with_outputs(cfg, tmp_path / "reversed")
    train_all(cfg, [name], ["X-1", "X-2"], torch.device("cpu"), log=quiet)
    train_all(other, [name], ["X-2", "X-1"], torch.device("cpu"), log=quiet)
    for chan in ("X-1", "X-2"):
        a, b = load_scores(cfg, name, chan), load_scores(other, name, chan)
        np.testing.assert_array_equal(a["test_scores"], b["test_scores"])


@pytest.mark.parametrize("name", MODELS)
def test_restored_weights_are_from_the_best_epoch_not_the_last(tmp_path, name):
    # Training rows sit near +0.5 and validation rows near -0.5, so the better the model
    # fits the training rows, the worse its validation loss gets after the first epoch.
    n_rows = 400
    cut = time_split(n_rows, SMALL_W, 0.2)[0].stop  # first validation row
    rng = np.random.default_rng(0)
    sensor = np.where(np.arange(n_rows) < cut, 0.5, -0.5) + 0.01 * rng.standard_normal(n_rows)
    train = made_up_channel(1, n_rows, sensor=sensor)
    cfg = small_cfg(tmp_path, {"X-1": (train, made_up_channel(2, 300))}, max_epochs=8, patience=3)
    run = train_channel(cfg, name, "X-1", torch.device("cpu"), log=quiet)
    history = run.checkpoint["history"]
    val_losses = [h[2] for h in history]
    best = run.checkpoint["best_epoch"]
    assert best < len(history)  # the last epoch is not the best one
    assert val_losses[best - 1] == min(val_losses)
    assert val_losses[-1] > val_losses[best - 1]
    # The saved scores and weights give the best epoch's validation loss, not the last one's.
    scores = load_scores(cfg, name, "X-1")
    assert float(np.mean(scores["val_scores"] ** 2)) == pytest.approx(val_losses[best - 1], rel=1e-6)
    data = load_channel_data(cfg, "X-1")
    _, val_ds, _ = make_datasets(data, SMALL_W, WINDOW_MODE[name])
    model = build_model(cfg, name, data.n_features)
    model.load_state_dict(load_checkpoint(output_paths(cfg, name, "X-1")["checkpoint"])["state_dict"])
    restored = float(np.mean(score_dataset(model, val_ds, 64, torch.device("cpu")) ** 2))
    assert restored == pytest.approx(val_losses[best - 1], rel=1e-6)
    assert restored != pytest.approx(val_losses[-1], rel=1e-3)


def test_fit_shuffles_training_batches_but_keeps_validation_in_time_order(tmp_path):
    cfg = small_cfg(tmp_path, {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300))}, max_epochs=1)
    data = load_channel_data(cfg, "X-1")
    train_ds, val_ds, _ = make_datasets(data, SMALL_W, "forecast")
    seen = []

    class Recorder(WindowDataset):
        def __getitem__(self, k):
            seen.append(self.target_rows[k])
            return super().__getitem__(k)

    rec_train = Recorder(data.train, SMALL_W, mode="forecast", targets=data.train_targets)
    rec_val = Recorder(data.train, SMALL_W, mode="forecast", targets=data.val_targets)
    set_seed(cfg["seed"])
    fit(cfg, build_model(cfg, "lstm", data.n_features), rec_train, rec_val, torch.device("cpu"), log=quiet)
    train_seen, val_seen = seen[: len(train_ds)], seen[len(train_ds):]
    assert sorted(train_seen) == list(data.train_targets) and train_seen != list(data.train_targets)
    assert val_seen == list(data.val_targets)
    assert max(train_seen) < min(val_seen)


# ---------------------------------------------------------------- saved files and resume


@pytest.mark.parametrize("name", MODELS)
def test_saved_scores_have_the_baseline_format(tmp_path, name):
    cfg = small_cfg(tmp_path, {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300))}, max_epochs=1)
    train_channel(cfg, name, "X-1", torch.device("cpu"), log=quiet)
    s = load_scores(cfg, name, "X-1")
    assert set(s) == {"val_scores", "val_first_row", "test_scores", "test_first_row", "mask"}
    train_targets, val_targets = time_split(400, SMALL_W, 0.2)
    assert s["val_first_row"] == val_targets.start == train_targets.stop
    assert len(s["val_scores"]) == len(val_targets)
    assert s["test_first_row"] == SMALL_W and len(s["test_scores"]) == 300 - SMALL_W
    assert s["mask"].dtype == bool and s["mask"].all()
    with output_paths(cfg, name, "X-1")["history"].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == [1]


def test_resume_skips_finished_channels_and_retrains_when_something_changed(tmp_path):
    channels = {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300)),
                "X-2": (made_up_channel(3, 450), made_up_channel(4, 320))}
    cfg = small_cfg(tmp_path, channels, max_epochs=2)
    runs = train_all(cfg, ["cnn"], ["X-1", "X-2"], torch.device("cpu"), log=quiet)
    assert [r.status for r in runs] == ["trained", "trained"]
    ckpt = output_paths(cfg, "cnn", "X-1")["checkpoint"]
    stamp = ckpt.stat().st_mtime_ns

    runs = train_all(cfg, ["cnn"], ["X-1", "X-2"], torch.device("cpu"), log=quiet)
    assert [r.status for r in runs] == ["skipped", "skipped"]
    assert ckpt.stat().st_mtime_ns == stamp

    output_paths(cfg, "cnn", "X-2")["scores"].unlink()  # e.g. a run stopped after training
    runs = train_all(cfg, ["cnn"], ["X-1", "X-2"], torch.device("cpu"), log=quiet)
    assert [r.status for r in runs] == ["skipped", "trained"]

    changed = copy.deepcopy(cfg)
    changed["deep"]["max_epochs"] = 3
    runs = train_all(changed, ["cnn"], ["X-1", "X-2"], torch.device("cpu"), log=quiet)
    assert [r.status for r in runs] == ["trained", "trained"]


def test_report_refuses_results_from_other_settings_or_layers(tmp_path, monkeypatch):
    cfg = small_cfg(tmp_path, {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300))}, max_epochs=1)
    data = load_channel_data(cfg, "X-1")
    with pytest.raises(ValueError, match="not trained with the current settings"):
        require_finished(cfg, "cnn", data)  # nothing trained yet
    train_channel(cfg, "cnn", "X-1", torch.device("cpu"), log=quiet)
    assert require_finished(cfg, "cnn", data)["epochs_run"] == 1

    changed = copy.deepcopy(cfg)
    changed["deep"]["max_epochs"] = 2
    with pytest.raises(ValueError, match="not trained with the current settings"):
        require_finished(changed, "cnn", data)

    # A change in the model code alone: same config, same shapes, one activation swapped.
    def build_with_other_layers(cfg, name, n_features):
        model = build_model(cfg, name, n_features)
        model.net[1] = torch.nn.Tanh()
        return model

    monkeypatch.setattr("src.train.build_model", build_with_other_layers)
    with pytest.raises(ValueError, match="not trained with the current settings"):
        require_finished(cfg, "cnn", data)


@contextlib.contextmanager
def train_module_from_copy(folder, file="train.py", old=None, new=None, newline="\n"):
    """src.train imported from a temporary copy of src/, with one piece of text replaced.

    The copy is imported as the package `src`, and the real one is put back afterwards.
    """
    src = Path(sys.modules["src.train"].__file__).parent
    shutil.copytree(src, folder / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for path in (folder / "src").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if old is not None and path.name == file:
            assert text.count(old) == 1, f"{old!r} must appear once in {file}"
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8", newline=newline)
    real = {k: m for k, m in sys.modules.items() if k == "src" or k.startswith("src.")}
    for k in real:
        del sys.modules[k]
    sys.path.insert(0, str(folder))
    try:
        importlib.invalidate_caches()
        module = importlib.import_module("src.train")
        assert Path(module.__file__).parent == folder / "src"
        yield module
    finally:
        sys.path.remove(str(folder))
        for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            del sys.modules[k]
        sys.modules.update(real)


def trained_channel_for_report(tmp_path, name):
    """A config whose only starter channel X-1 is already trained by the real code, plus the two
    tables that build_report reads before it checks the checkpoints."""
    cfg = small_cfg(tmp_path, {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300))}, max_epochs=1)
    cfg["starter_channels"] = ["X-1"]
    for model in MODELS:
        assert train_channel(cfg, model, "X-1", torch.device("cpu"), log=quiet).status == "trained"
    cfg["outputs"]["results_dir"].mkdir(parents=True, exist_ok=True)
    for table in ("phase4_starters_summary.csv", "phase4_starters_per_channel.csv"):
        (cfg["outputs"]["results_dir"] / table).write_text("method\n", encoding="utf-8")
    return cfg


CODE_THAT_CHANGES_RESULTS = {
    "lstm forward": ("lstm", "model.py", "h[:, -1, :]", "h[:, -2, :]"),
    "lstm predict_row": ("lstm", "model.py", "return self(x)\n", "return self(x) + 0.01\n"),
    "cnn forward": ("cnn", "model.py", "self.net(x.transpose(1, 2)).squeeze(1)",
                    "self.net(x.reshape(x.shape[0], x.shape[2], x.shape[1])).squeeze(1)"),
    "cnn predict_row": ("cnn", "model.py", "return self(x)[:, -1]", "return self(x)[:, -2]"),
    "windows": ("lstm", "dataset.py", "self._data[t - self.window : t], self._data[t, 0]",
                "self._data[t - self.window : t], self._data[t - 1, 0]"),
    "row_scores": ("lstm", "train.py", "scores = np.abs(pred.astype(np.float64) - actual.astype(np.float64))",
                   "scores = (pred.astype(np.float64) - actual.astype(np.float64)) ** 2"),
    "fit": ("cnn", "train.py", "min_delta\"])\n    best_state = None", "min_delta\"])\n    optimizer.param_groups[0][\"lr\"] *= 2\n    best_state = None"),
    "set_seed": ("cnn", "utils.py", "torch.manual_seed(seed)", "torch.manual_seed(seed + 1)"),
}


@pytest.mark.parametrize("edit", CODE_THAT_CHANGES_RESULTS)
def test_changed_training_code_retrains_and_the_report_refuses_the_old_checkpoint(tmp_path, edit):
    name, file, old, new = CODE_THAT_CHANGES_RESULTS[edit]
    cfg = trained_channel_for_report(tmp_path, name)
    before = load_checkpoint(output_paths(cfg, name, "X-1")["checkpoint"])
    with train_module_from_copy(tmp_path / "copy", file, old, new) as changed:
        with pytest.raises(ValueError, match="not trained with the current settings and code"):
            changed.build_report(cfg)
        run = changed.train_channel(cfg, name, "X-1", torch.device("cpu"), log=quiet)
        assert run.status == "trained"
        assert run.checkpoint["scores_sha256"] != before["scores_sha256"]  # the edit does matter
        assert changed.train_channel(cfg, name, "X-1", torch.device("cpu"), log=quiet).status == "skipped"


CODE_THAT_DOES_NOT = {
    "nothing": {},
    "windows line endings": {"newline": "\r\n"},
    "report": {"old": '"""Score every method on the starter channels', "new": '"""Reworded: every method on the starter channels'},
    "plot": {"old": 'ORANGE, INK, INK_2, GRID, LABEL_BAND = "#257de0"', "new": 'ORANGE, INK, INK_2, GRID, LABEL_BAND = "#000000"'},
    "markdown table": {"old": "def training_markdown(training: list[dict]) -> str:\n",
                       "new": "def training_markdown(training: list[dict]) -> str:\n    # a new comment\n"},
}


@pytest.mark.parametrize("edit", CODE_THAT_DOES_NOT)
def test_report_and_plot_edits_do_not_force_retraining(tmp_path, edit):
    cfg = trained_channel_for_report(tmp_path, "lstm")
    with train_module_from_copy(tmp_path / "copy", **CODE_THAT_DOES_NOT[edit]) as changed:
        for name in MODELS:
            assert changed.train_channel(cfg, name, "X-1", torch.device("cpu"), log=quiet).status == "skipped"
        # The report accepts both checkpoints. It stops later, at the baseline scores nobody saved here.
        with pytest.raises(FileNotFoundError, match="isolation_forest"):
            changed.build_report(cfg)


def test_editing_a_file_during_a_run_does_not_relabel_the_running_code(tmp_path):
    # Python keeps running the code it imported, so the fingerprint must describe that code and
    # not whatever the file says later.
    cfg = trained_channel_for_report(tmp_path, "cnn")
    with train_module_from_copy(tmp_path / "copy") as running:
        model_file = tmp_path / "copy" / "src" / "model.py"
        model_file.write_text(model_file.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
        assert running.train_channel(cfg, "cnn", "X-1", torch.device("cpu"), log=quiet).status == "skipped"


def test_tests_never_write_to_the_repo_results(cfg, tmp_path):
    small = small_cfg(tmp_path, {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300))})
    for key, folder in small["outputs"].items():
        assert tmp_path in folder.parents, key
    assert small["outputs"]["scores_dir"] != cfg["outputs"]["scores_dir"]
