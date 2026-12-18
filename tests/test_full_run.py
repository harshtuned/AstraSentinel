"""Tests for src/full_run.py: the plan, resume, the time limit, the laptop comparison, the tables.

Training tests use the small made-up channels of test_train.py in tmp_path. Tests on real data
read the data folder named in config.yaml, and nothing is written to the repo's results.
"""

import copy
import csv
import json
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.baselines import write_csv
from src.compare import (
    NO_CHECK,
    PHASE6_PER_CHANNEL_FIELDS,
    SAVED_METHODS,
    Alarms,
    all_alarms,
    load_inputs,
    saved_scores,
    score_alarms,
    score_all,
)
from src.dataset import count_events
from src.full_run import (
    LAPTOP_SCORES_FILE,
    PLAN_FILE,
    add_run_info,
    build_report,
    channels_with_other_scaling,
    check_plan,
    check_starters,
    compare_starters,
    full_channels,
    full_config,
    last_value_markdown,
    make_deterministic,
    match_markdown,
    save_laptop_scores,
    score_baselines,
    spans_unit_range,
    starters_twice,
    train_everything,
    training_plan,
    unfinished_models,
    without_epoch_lines,
    write_report,
)
from src.model import MODELS
from src.reference import reference_predictions
from src.train import load_saved_scores, output_paths, read_rows, train_channel, write_rows
from src.utils import load_config
from tests.test_train import made_up_channel, quiet, small_cfg

CPU = torch.device("cpu")
OTHER_SCALING = {"D-15", "F-4", "F-5", "F-8", "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "T-8"}


@pytest.fixture(scope="module")
def cfg():
    return full_config(load_config())


@pytest.fixture(scope="module")
def channels(cfg):
    return full_channels(cfg)


@pytest.fixture(scope="module")
def inp(cfg, channels):
    return load_inputs(cfg, channels)


@pytest.fixture
def laptop(tmp_path):
    """Two made-up channels, X-1 being the only starter, with the output folders of the earlier steps.

    Only the test sensor of X-2 spans [-1, 1], so X-1 is left out of the second table."""
    test = made_up_channel(4, 320)
    low, high = test[:, 0].min(), test[:, 0].max()
    test[:, 0] = 2 * (test[:, 0] - low) / (high - low) - 1
    cfg = small_cfg(tmp_path, {"X-1": (made_up_channel(1, 400), made_up_channel(2, 300)),
                               "X-2": (made_up_channel(3, 450), test)}, max_epochs=1)
    cfg["starter_channels"] = ["X-1"]
    return cfg


@pytest.fixture
def small(laptop, tmp_path):
    """The same channels, with the outputs of the full run in their own folder."""
    return full_config(laptop, out_dir=tmp_path / "full")


@pytest.fixture
def restore_torch_options():
    before = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
              torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(before[0])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = before[1:]


# ---------------------------------------------------------------- settings and channels


def test_full_run_writes_to_its_own_folders(tmp_path):
    cfg = load_config()
    full = full_config(cfg, data_dir=tmp_path / "data", out_dir=tmp_path / "out")
    assert full["paths"]["data_dir"] == (tmp_path / "data").resolve()
    for key in ("scores_dir", "checkpoints_dir", "loss_history_dir"):
        assert full["outputs"][key].parent == (tmp_path / "out").resolve()
        default = full_config(cfg)["outputs"][key]
        assert default.parent == cfg["outputs"]["full_run_dir"] and default != cfg["outputs"][key]
    changed = {k for k in cfg if cfg[k] != full[k]}
    assert changed == {"paths", "outputs"}  # no model, threshold or scoring setting differs
    assert cfg == load_config()  # the caller's config is not changed


def test_every_labelled_channel_is_used_in_label_file_order(cfg, channels, inp):
    assert len(channels) == 81 and "T-10" not in channels
    assert channels == list(inp.labels)
    assert set(cfg["starter_channels"]) <= set(channels)


def test_the_11_channels_with_other_scaling(cfg, channels, inp):
    other = channels_with_other_scaling(cfg, inp)
    assert set(other) == OTHER_SCALING and len(other) == 11
    rest = [c for c in channels if c not in other]
    assert sum(count_events(inp.labels, channels).values()) == 104
    assert count_events(inp.labels, rest) == {"point": 57, "contextual": 35}


def test_spans_unit_range_uses_a_tolerance():
    assert spans_unit_range(np.array([-1.0, 0.0, 1.0 - 5e-7]), 1e-6)
    assert not spans_unit_range(np.array([-1.0, 0.0, 0.999]), 1e-6)
    assert not spans_unit_range(np.array([-1.0, 0.0, 258.1]), 1e-6)


# ---------------------------------------------------------------- plan


def test_the_committed_plan_matches_the_current_code_settings_and_data(cfg, channels):
    # It fails when the training code or a setting changes: the Kaggle run would then stop at once.
    rows = check_plan(cfg, channels)
    assert len(rows) == 162
    by_key = {(r["model"], r["chan"]): r for r in rows}
    assert by_key["lstm", "A-4"]["n_parameters"] == 83921 and by_key["cnn", "T-1"]["n_parameters"] == 18705
    assert by_key["lstm", "D-12"]["n_train_windows"] == 49
    assert sum(r["n_test_windows"] for r in rows) == 2 * 489305


def test_the_plan_check_names_what_differs(small):
    channels = ["X-1", "X-2"]
    path = small["outputs"]["results_dir"] / PLAN_FILE
    with pytest.raises(FileNotFoundError, match="Training plan not found"):
        check_plan(small, channels)
    write_rows(path, training_plan(small, channels))
    assert len(check_plan(small, channels)) == 4

    other = copy.deepcopy(small)
    other["deep"]["learning_rate"] = 0.01
    with pytest.raises(ValueError, match=r"Data files differ for: none.*differ for: \['lstm X-1'"):
        check_plan(other, channels)
    with pytest.raises(ValueError, match="list different models"):
        check_plan(small, ["X-1"])

    file = small["paths"]["data_dir"] / "test" / "X-2.npy"  # another copy of the data, one value changed
    arr = np.load(file)
    arr[10, 0] += 0.001
    np.save(file, arr)
    with pytest.raises(ValueError, match=r"Data files differ for: \['lstm X-2', 'cnn X-2'\].*differ for: none"):
        check_plan(small, channels)


# ---------------------------------------------------------------- training: time limit and resume


def test_the_run_stops_at_the_time_limit_and_continues_later(small):
    channels, lines = ["X-1", "X-2"], []
    hours = iter([0.0, 0.0, 0.5, 2.0])  # start, then before each model
    runs = train_everything(small, channels, CPU, 1.0, lines.append, clock=lambda: 3600 * next(hours))
    assert [(r.model, r.chan) for r in runs] == [("lstm", "X-1"), ("lstm", "X-2")]
    assert lines[-1].startswith("TIME LIMIT") and "2 of 4 models not reached" in lines[-1]
    assert not any(" epoch " in line and line.startswith("  ") for line in lines)
    assert unfinished_models(small, channels) == [("cnn", "X-1"), ("cnn", "X-2")]

    runs = train_everything(small, channels, CPU, 1.0, quiet, clock=lambda: 0.0)
    assert [r.status for r in runs] == ["skipped", "skipped", "trained", "trained"]
    assert unfinished_models(small, channels) == []


def test_a_crash_keeps_the_models_that_were_finished(small, monkeypatch):
    real = train_everything.__globals__["train_channel"]

    def crash_on_the_second(cfg, name, chan, *args):
        if (name, chan) == ("lstm", "X-2"):
            raise RuntimeError("GPU lost")
        return real(cfg, name, chan, *args)

    monkeypatch.setattr("src.full_run.train_channel", crash_on_the_second)
    with pytest.raises(RuntimeError, match="GPU lost"):  # never hidden
        train_everything(small, ["X-1", "X-2"], CPU, 1.0, quiet)
    assert output_paths(small, "lstm", "X-1")["checkpoint"].is_file()
    assert ("lstm", "X-1") not in unfinished_models(small, ["X-1", "X-2"])


def test_epoch_lines_are_left_out_of_the_log_but_reasons_are_kept():
    lines = []
    log = without_epoch_lines(lines.append)
    for line in ("lstm X-1: best epoch 3 of 5", "  lstm X-1 epoch  1/100  train 0.1", "  X-1.npz is missing: training again"):
        log(line)
    assert lines == ["lstm X-1: best epoch 3 of 5", "  X-1.npz is missing: training again"]


def test_deterministic_options_are_set_before_the_gpu_is_used(monkeypatch, restore_torch_options):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "something else")
    make_deterministic()
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()  # an error, not just a warning
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="too late"):
        make_deterministic()


@pytest.mark.parametrize("name", MODELS)
def test_both_models_train_with_the_deterministic_options_and_give_the_same_scores(
        laptop, small, monkeypatch, restore_torch_options, name):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "")
    train_channel(laptop, name, "X-1", CPU, quiet)
    make_deterministic()
    train_channel(small, name, "X-1", CPU, quiet)
    a, b = (load_saved_scores(cfg, name, "X-1") for cfg in (laptop, small))
    assert np.array_equal(a["val_scores"], b["val_scores"]) and np.array_equal(a["test_scores"], b["test_scores"])


def test_run_info_adds_one_entry_per_session(small, monkeypatch, restore_torch_options):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "")
    add_run_info(small, CPU)
    make_deterministic()
    sessions = json.loads(add_run_info(small, CPU).read_text(encoding="utf-8"))
    assert len(sessions) == 2
    assert [x["deterministic_algorithms"] for x in sessions] == [False, True]
    assert sessions[1]["cudnn_deterministic"] is True and sessions[1]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert len(sessions[0]["commit"]) == 40 and sessions[0]["gpu"] == "none"
    assert sessions[0]["torch"] == str(torch.__version__)


# ---------------------------------------------------------------- starters: laptop against this run


def test_starter_comparison_says_identical_or_how_big_the_difference_is(laptop, small):
    for name in MODELS:
        train_channel(laptop, name, "X-1", CPU, quiet)
    save_laptop_scores(laptop)
    assert compare_starters(small) == ([], ["lstm X-1", "cnn X-1"])
    assert "0 of 0" in match_markdown([], ["lstm X-1"]) and "Not finished yet: lstm X-1." in match_markdown([], ["lstm X-1"])

    for name in MODELS:
        train_channel(small, name, "X-1", CPU, quiet)
    rows, missing = compare_starters(small)
    assert missing == [] and [r["identical"] for r in rows] == [True, True]
    assert all(r["test_rows_different"] == 0 and r["test_max_difference"] == 0.0 for r in rows)
    assert match_markdown(rows, missing).startswith("2 of 2 models give exactly the laptop's scores.")

    # The same file with three laptop scores changed by a known amount.
    path = small["outputs"]["results_dir"] / LAPTOP_SCORES_FILE
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    n = len(arrays["cnn_X-1_test"])
    arrays["cnn_X-1_test"][[0, 5]] += [0.5, 0.25]
    arrays["lstm_X-1_val"][3] += 1e-12  # the smallest differences count too, also in validation scores
    np.savez_compressed(path, **arrays)
    lstm, cnn = compare_starters(small)[0]
    assert not lstm["identical"] and lstm["val_rows_different"] == 1 and lstm["test_rows_different"] == 0
    assert not cnn["identical"] and cnn["test_rows_different"] == 2 and cnn["test_rows"] == n
    assert cnn["test_max_difference"] == pytest.approx(0.5)
    assert cnn["test_mean_difference"] == pytest.approx(0.75 / n)
    assert cnn["test_mean_difference_pct"] == pytest.approx(100 * 0.75 / arrays["cnn_X-1_test"].sum())
    text = match_markdown([lstm, cnn], [])
    assert text.startswith("0 of 2 models") and f"| **no** | 2 of {n} |" in text


def test_starter_comparison_refuses_laptop_scores_of_other_settings(laptop, small):
    with pytest.raises(FileNotFoundError, match="Laptop scores not found"):
        compare_starters(small)
    with pytest.raises(ValueError, match="not trained with the current settings"):
        save_laptop_scores(laptop)
    for name in MODELS:
        train_channel(laptop, name, "X-1", CPU, quiet)
    save_laptop_scores(laptop)
    small["deep"]["max_epochs"] = 2
    with pytest.raises(ValueError, match="trained with other settings, code or data"):
        compare_starters(small)


def test_the_committed_laptop_scores_fit_the_current_plan(cfg):
    results = cfg["outputs"]["results_dir"]
    with (results / PLAN_FILE).open(newline="", encoding="utf-8") as f:
        plan = {(r["model"], r["chan"]): r for r in csv.DictReader(f)}
    with np.load(results / LAPTOP_SCORES_FILE) as z:
        assert len(z.files) == len(MODELS) * len(cfg["starter_channels"]) * 4
        for name in MODELS:
            for chan in cfg["starter_channels"]:
                row = plan[name, chan]
                assert str(z[f"{name}_{chan}_fingerprint"]) == row["fingerprint"]
                assert len(z[f"{name}_{chan}_val"]) == int(row["n_val_windows"])
                assert len(z[f"{name}_{chan}_test"]) == int(row["n_test_windows"])


# ---------------------------------------------------------------- tables


def test_nasa_reference_over_all_channels_and_without_the_11(cfg, channels, inp):
    nasa = Alarms("nasa_reference", "published", "", reference_predictions(cfg["paths"]["nasa_results"], inp.labels),
                  {c: {} for c in channels})
    row, per_channel = score_alarms(cfg, inp, nasa)
    assert (row["tp"], row["fp"], row["fn"]) == (86, 13, 18)  # 87 in NASA's file, which lists P-2 twice
    assert (row["row_tp"], row["row_fp"], row["row_fn"], row["rows_scored"]) == (15706, 10625, 48032, 489305)

    part = [c for c in channels if c not in OTHER_SCALING]
    row, _ = score_alarms(cfg, replace(inp, channels=part), nasa)
    kept = [r for r in per_channel if r["chan"] in part]
    assert row["channels"] == 70
    for field in ("tp", "fp", "fn", "row_tp", "row_fp", "row_fn", "rows_scored"):
        assert row[field] == sum(r[field] for r in kept), field


@pytest.fixture(scope="module")
def two(cfg):
    """Two starter channels with made-up scores, one burst inside the first event of each."""
    cfg = copy.deepcopy(cfg)
    cfg["chance_test"]["n_shifts"] = 20
    cfg["random_detector"]["seeds"] = [0, 1]
    inp = load_inputs(cfg, ["T-1", "C-1"])
    scores = {}
    for k, chan in enumerate(inp.channels):
        rng = np.random.default_rng(k)
        val, test = (0.01 * rng.random(len(part)) for part in (inp.rows[chan].val, inp.rows[chan].test))
        first = inp.labels[chan].events[0].start + 20 - inp.window
        test[first : first + 60] = 1.0
        scores[chan] = (val, test)
    return cfg, inp, scores


def test_alarms_do_not_depend_on_the_channel_group(two):
    # Both tables must show the same alarms: the second one only counts fewer channels.
    cfg, inp, scores = two
    alarms = all_alarms(cfg, inp, {m: scores for m in SAVED_METHODS})
    _, everything, _ = score_all(cfg, inp, alarms)
    _, part, _ = score_all(cfg, replace(inp, channels=["C-1"]), alarms)
    assert part == [r for r in everything if r["chan"] == "C-1"]
    assert {r["seed"] for r in part if r["method"] == "random"} == {0, 1}


def test_methods_without_scores_are_left_out(two):
    cfg, inp, scores = two
    alarms = all_alarms(cfg, inp, {m: scores for m in ("isolation_forest", "pca", "last_value")})
    assert {a.method for a in alarms} == {"isolation_forest", "pca", "random", "last_value"}
    assert [a.name for a in alarms if a.method == "last_value"] == ["static", "dynamic", NO_CHECK]


def test_starter_rows_must_match_the_earlier_results(two):
    cfg, inp, scores = two
    _, rows, _ = score_all(cfg, inp, all_alarms(cfg, inp, {"pca": scores, "lstm": scores}))
    earlier = copy.deepcopy(rows)
    for r in earlier:
        if r["method"] in ("lstm", "random"):
            r["fp"] += 5  # trained on another machine, or drawn in another order: may differ
    assert check_starters(rows, earlier, ["T-1", "C-1"]) == 4  # PCA: 2 channels x 2 thresholds
    next(r for r in earlier if r["method"] == "pca")["row_fp"] += 1
    with pytest.raises(ValueError, match=r"differs from the starter results in \['row_fp'\]"):
        check_starters(rows, earlier, ["T-1", "C-1"])
    with pytest.raises(ValueError, match="no starter rows"):
        check_starters(rows, earlier, ["A-4"])


def report_inputs(small, monkeypatch):
    """What build_report needs on made-up channels: a starter table and NASA ranges."""
    small["random_detector"]["seeds"] = [0, 1]
    small["chance_test"]["n_shifts"] = 20
    monkeypatch.setattr("src.full_run.reference_predictions", lambda path, labels: {c: [(60, 70)] for c in labels})
    channels = full_channels(small)
    score_baselines(small, channels, quiet)
    inp = load_inputs(small, ["X-1"])
    alarms = all_alarms(small, inp, {m: saved_scores(small, inp, m) for m in ("isolation_forest", "pca", "last_value")})
    alarms.append(Alarms("nasa_reference", "telemanom dynamic (published)", "", {"X-1": [(60, 70)]}, {"X-1": {}}))
    _, rows, _ = score_all(small, inp, alarms)
    write_csv(small["outputs"]["results_dir"] / "phase6_starters_per_channel.csv", PHASE6_PER_CHANNEL_FIELDS, rows)
    return channels


def test_report_refuses_missing_models_and_says_not_run_yet_only_when_asked(small, monkeypatch):
    channels = report_inputs(small, monkeypatch)
    with pytest.raises(ValueError, match="4 of 4 deep models are not trained"):
        build_report(small, channels)
    train_everything(small, channels[:1], CPU, 1.0, quiet)
    with pytest.raises(ValueError, match="2 of 4 deep models are not trained.*lstm X-2, cnn X-2"):
        build_report(small, channels)

    rep = build_report(small, channels, baselines_only=True)
    assert rep["groups"] == {"all": ["X-1", "X-2"], "without_other_scaling": ["X-2"]}
    text = write_report(small, rep).read_text(encoding="utf-8")
    assert "LSTM forecaster and 1D-CNN autoencoder: not run yet" in text
    assert "| LSTM forecaster |" not in text and "| PCA |" in text
    assert not (small["outputs"]["results_dir"] / "phase7_training_summary.csv").exists()


def test_complete_report_on_made_up_channels(laptop, small, monkeypatch):
    channels = report_inputs(small, monkeypatch)
    train_everything(small, channels, CPU, 1.0, quiet)
    for name in MODELS:
        train_channel(laptop, name, "X-1", CPU, quiet)
    save_laptop_scores(laptop)
    results = small["outputs"]["results_dir"]
    monkeypatch.setattr("src.full_run.starters_twice", lambda summary, earlier: [
        r | {"laptop_tp": 0} for r in starters_twice(summary, summary)])
    write_rows(results / "phase6_starters_summary.csv", [{"method": "placeholder"}])
    rep = build_report(small, channels)
    text = write_report(small, rep).read_text(encoding="utf-8")
    assert "not run yet" not in text
    for part in ("| LSTM forecaster | static |", "| 1D-CNN autoencoder | dynamic, no sensor check |",
                 "## LSTM against the last-value forecast", "## The starter channels, trained twice", "4 models",
                 "2 of 2 models give exactly the laptop's scores."):
        assert part in text, part
    assert len(read_rows(results / "phase7_training_summary.csv")) == 4
    assert len(read_rows(results / "phase7_lstm_vs_last_value.csv")) == 2
    assert len(read_rows(results / "phase7_starter_scores_match.csv")) == 2
    with (results / "phase7_per_channel.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["chan"] for r in rows} == {"X-1", "X-2"} and "random" not in {r["method"] for r in rows}
    assert {"sensor_constant_in_training", "test_sensor_spans_minus1_to_1"} <= set(rows[0])


def test_last_value_text_groups_channels_by_the_validation_error():
    # G-3's sensor moves in training but stands still in the validation rows: last value is exact there too.
    rows = [("A-1", True, 0.01, 0.0), ("G-3", False, 0.01, 0.0), ("A-4", False, 0.01, 0.02), ("P-1", False, 0.05, 0.02)]
    text = last_value_markdown([
        {"chan": c, "sensor_constant_in_training": still, "lstm_val_mse": lstm, "last_value_val_mse": lv,
         "lstm_beats_last_value": lstm < lv} for c, still, lstm, lv in rows])
    assert "On 2 channels the sensor does not change in the validation rows" in text and "A-1, G-3." in text
    assert "On the other 2, the LSTM has the lower validation MSE on 1. It does not beat last value on 1: P-1." in text
