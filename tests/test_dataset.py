"""Tests for src/dataset.py.

The expected numbers are facts about NASA's released files and labels, checked
directly against the data. If one of these fails, the code is wrong, not the number. These tests read the real files
from the data folder named in config.yaml (read-only), so they fail if the data is
missing. No test hard-codes where that folder is.
"""

import ast
import csv
from collections import Counter

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.dataset import (
    Event,
    WindowDataset,
    baseline_split,
    channel_feature_mask,
    constant_columns,
    count_events,
    list_channels,
    load_channel,
    parse_labels,
    sensor_is_constant,
    time_split,
)
from src.utils import load_config

W = 250
VAL_FRACTION = 0.2
STARTERS = ["A-4", "P-1", "T-1", "C-1", "D-14"]
CSV_HEADER = "chan_id,spacecraft,anomaly_sequences,class,num_values"

# Channels whose training sensor never changes (found with max - min, not std).
CONSTANT_SENSOR = {
    "B-1", "C-2", "D-2", "D-7", "D-8", "D-9", "D-12", "D-13", "D-14",
    "G-2", "M-6", "P-4", "S-2", "T-5", "A-1", "R-1",
}
# NASA says the sensor was scaled with the test set's min and max, so test column 0
# should span [-1, 1]. These channels do not, and the next ones go outside it in
# training only.
TEST_SCALE_ODD = {"D-15", "F-4", "F-5", "F-8", "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "T-8"}
TRAIN_ONLY_OUTSIDE = {"C-1", "D-16", "M-7", "P-10", "P-15"}
T10_FEATURES = 55  # T-10 has no label row, so no spacecraft; its files have 55 columns
# Flags kept after the mask: (kept, total flags). Computed from training fit rows only;
# using test rows would change four of these.
KEPT_FLAGS = {"A-4": (17, 24), "P-1": (15, 24), "T-1": (2, 24), "C-1": (14, 54), "D-14": (17, 54)}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def data_dir(cfg):
    return cfg["paths"]["data_dir"]


@pytest.fixture(scope="module")
def tol(cfg):
    return cfg["data"]["constant_tol"]


@pytest.fixture(scope="module")
def labels(cfg):
    return parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)


@pytest.fixture(scope="module")
def labels_unmerged(cfg):
    return parse_labels(cfg["paths"]["labels_csv"], merge_p2=False)


@pytest.fixture(scope="module")
def raw_rows(cfg):
    with cfg["paths"]["labels_csv"].open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def arrays(cfg, labels):
    """{channel: (train, test)} for all 81 labelled channels, loaded once."""
    return {
        chan: (load(chan, "train", cfg, labels), load(chan, "test", cfg, labels))
        for chan in list_channels(cfg["paths"]["data_dir"], labels)
    }


def load(chan, split, cfg, labels):
    """Load a labelled channel with the feature count for its spacecraft."""
    n_features = cfg["data"]["n_features"][labels[chan].spacecraft]
    return load_channel(chan, split, cfg["paths"]["data_dir"], n_features)


def fit_rows(train):
    """Training rows 0..cut-1, the only rows the constant checks may look at."""
    rows, _ = baseline_split(len(train), W, VAL_FRACTION)
    return train[: rows.stop]


def write_csv(tmp_path, lines):
    path = tmp_path / "labels.csv"
    path.write_text("\n".join([CSV_HEADER, *lines]) + "\n", encoding="utf-8")
    return path


def save_npy(tmp_path, split, chan, arr):
    folder = tmp_path / split
    folder.mkdir(exist_ok=True)
    np.save(folder / f"{chan}.npy", arr)


# ================================================================ exact counts for known channels


def test_a4_forecast_windows(cfg, labels):
    arr = load("A-4", "test", cfg, labels)
    assert arr.shape[0] == 8080
    ds = WindowDataset(arr, W, mode="forecast")
    assert len(ds) == 7830

    X0, y0 = ds[0]
    assert tuple(X0.shape) == (250, 25)
    assert y0.item() == arr[250, 0]
    assert torch.equal(X0, torch.from_numpy(arr[0:250]))

    X_last, y_last = ds[len(ds) - 1]
    assert y_last.item() == arr[8079, 0]
    assert torch.equal(X_last, torch.from_numpy(arr[7829:8079]))

    # Item i is the score for raw row i + W: the first window needs W earlier rows.
    assert ds.target_rows[0] == 250
    assert ds.target_rows[-1] == 8079


def test_a4_reconstruct_windows(cfg, labels):
    arr = load("A-4", "test", cfg, labels)
    ds = WindowDataset(arr, W, mode="reconstruct")
    assert len(ds) == 7830

    X0, y0 = ds[0]  # covers raw rows 1 to 250
    assert tuple(X0.shape) == (250, 25)
    assert tuple(y0.shape) == (250,)
    assert torch.equal(X0, torch.from_numpy(arr[1:251]))
    assert torch.equal(y0, torch.from_numpy(arr[1:251, 0]))

    X_last, y_last = ds[len(ds) - 1]  # covers raw rows 7830 to 8079
    assert torch.equal(X_last, torch.from_numpy(arr[7830:8080]))
    assert torch.equal(y_last, torch.from_numpy(arr[7830:8080, 0]))

    # The window ends at its score row t, so the last position is row t itself.
    assert ds.target_rows[0] == 250
    assert ds.target_rows[-1] == 8079


def test_a4_train_split(cfg, labels):
    arr = load("A-4", "train", cfg, labels)
    assert arr.shape[0] == 2690
    train_rows, val_rows = time_split(arr.shape[0], W, VAL_FRACTION)
    assert len(train_rows) + len(val_rows) == 2440
    assert len(train_rows) == 1952
    assert len(val_rows) == 488
    # Time order: every training target comes before every validation target.
    assert train_rows[0] == 250
    assert train_rows[-1] + 1 == val_rows[0]
    assert val_rows[-1] == 2689


def test_d12_train_split(cfg, labels):
    arr = load("D-12", "train", cfg, labels)
    assert arr.shape[0] == 312
    train_rows, val_rows = time_split(arr.shape[0], W, VAL_FRACTION)
    assert len(train_rows) + len(val_rows) == 62
    assert len(train_rows) == 49
    assert len(val_rows) == 13
    for mode in ("forecast", "reconstruct"):
        assert len(WindowDataset(arr, W, mode=mode, targets=train_rows)) == 49
        assert len(WindowDataset(arr, W, mode=mode, targets=val_rows)) == 13


def test_baseline_split(cfg, labels):
    a4 = load("A-4", "train", cfg, labels)
    fit, val = baseline_split(len(a4), W, VAL_FRACTION)
    assert (len(fit), len(val)) == (2202, 488)
    assert fit == range(0, 2202) and val == range(2202, 2690)

    d12 = load("D-12", "train", cfg, labels)
    fit, val = baseline_split(len(d12), W, VAL_FRACTION)
    assert (len(fit), len(val)) == (299, 13)
    assert fit == range(0, 299) and val == range(299, 312)


def test_constant_sensor_check_finds_the_16_channels(arrays, tol):
    found = {chan for chan, (train, _) in arrays.items() if sensor_is_constant(fit_rows(train), tol)}
    assert found == CONSTANT_SENSOR
    # Using the whole training file instead of the fit rows gives the same 16.
    whole = {chan for chan, (train, _) in arrays.items() if sensor_is_constant(train, tol)}
    assert whole == CONSTANT_SENSOR


def test_kept_flag_counts(cfg):
    # The mask comes from the fit rows only. The whole training file would give D-14
    # 19 kept flags, and test rows would change four of these counts.
    for chan, (kept, total) in KEPT_FLAGS.items():
        mask = channel_feature_mask(cfg, chan)
        assert mask.dtype == bool
        assert mask[0], chan
        assert (int(mask[1:].sum()), len(mask) - 1) == (kept, total), chan


@pytest.mark.parametrize("mode", ["forecast", "reconstruct"])
def test_window_dataset_stores_only_the_2d_array(cfg, labels, mode):
    arr = load("A-4", "test", cfg, labels)
    ds = WindowDataset(arr, W, mode=mode)
    stored = [v for v in vars(ds).values() if isinstance(v, (np.ndarray, torch.Tensor))]
    assert len(stored) == 1
    assert tuple(stored[0].shape) == (8080, 25)  # the file itself, not (7830, 250, 25)
    ptr = stored[0].data_ptr() if isinstance(stored[0], torch.Tensor) else stored[0].ctypes.data
    assert ptr == arr.ctypes.data  # same memory as the loaded array: nothing was copied


# ================================================================ windows and splits


def test_reconstruct_window_is_the_next_forecast_window(cfg, labels):
    # Reconstruct item k ends at row t; forecast item k+1 ends at row t too.
    arr = load("A-4", "test", cfg, labels)
    fc = WindowDataset(arr, W, mode="forecast")
    rc = WindowDataset(arr, W, mode="reconstruct")
    for k in (0, 1000, len(rc) - 2):
        assert torch.equal(rc[k][0], fc[k + 1][0])


def test_validation_windows_follow_training_windows(cfg, labels):
    arr = load("A-4", "train", cfg, labels)
    train_rows, val_rows = time_split(arr.shape[0], W, VAL_FRACTION)
    _, y_last_train = WindowDataset(arr, W, mode="forecast", targets=train_rows)[-1]
    X_first_val, y_first_val = WindowDataset(arr, W, mode="forecast", targets=val_rows)[0]
    assert y_last_train.item() == arr[2201, 0]  # 250 + 1952 - 1
    assert y_first_val.item() == arr[2202, 0]
    # The first validation window's inputs are the 250 rows just before its target.
    assert torch.equal(X_first_val, torch.from_numpy(arr[1952:2202]))


def test_dataloader_batches(cfg, labels):
    arr = load("A-4", "test", cfg, labels)
    fc = DataLoader(WindowDataset(arr, W, mode="forecast"), batch_size=64, num_workers=0)
    X, y = next(iter(fc))
    assert tuple(X.shape) == (64, 250, 25) and tuple(y.shape) == (64,)
    assert X.dtype == torch.float32
    assert torch.equal(y, torch.from_numpy(arr[250:314, 0]))

    rc = DataLoader(WindowDataset(arr, W, mode="reconstruct"), batch_size=64, num_workers=0)
    X, y = next(iter(rc))
    assert tuple(X.shape) == (64, 250, 25) and tuple(y.shape) == (64, 250)


def test_d12_keeps_its_last_small_batch(cfg, labels):
    # D-12 has 49 training windows, fewer than one batch of 64.
    arr = load("D-12", "train", cfg, labels)
    train_rows, _ = time_split(len(arr), W, VAL_FRACTION)
    ds = WindowDataset(arr, W, mode="forecast", targets=train_rows)
    kept = DataLoader(ds, batch_size=64, shuffle=True, drop_last=False, num_workers=0)
    assert [len(y) for _, y in kept] == [49]
    dropped = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True, num_workers=0)
    assert len(dropped) == 0  # drop_last=True would train D-12 on nothing


def test_unknown_window_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        WindowDataset(np.zeros((300, 3), dtype=np.float32), W, mode="backcast")


@pytest.mark.parametrize("mode", ["forecast", "reconstruct"])
def test_window_dataset_rejects_bad_targets(mode):
    arr = np.zeros((300, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        WindowDataset(arr, W, mode=mode, targets=range(249, 300))  # before row W
    with pytest.raises(ValueError):
        WindowDataset(arr, W, mode=mode, targets=range(250, 301))  # row 300 does not exist
    with pytest.raises(ValueError):
        WindowDataset(arr, W, mode=mode, targets=range(250, 250))  # empty


def test_time_split_is_exact_for_many_lengths():
    # floor(0.8 * n) computed with integers only, for every target count up to 20000.
    for n_targets in range(2, 20_000):
        train_rows, val_rows = time_split(W + n_targets, W, VAL_FRACTION)
        assert len(train_rows) == (4 * n_targets) // 5
        assert len(train_rows) + len(val_rows) == n_targets


@pytest.mark.parametrize("n_rows", [100, 250, 251])
def test_time_split_too_short_raises(n_rows):
    # 251 rows give one target, which cannot be split into two non-empty parts.
    with pytest.raises(ValueError):
        time_split(n_rows, W, VAL_FRACTION)


# ================================================================ constant checks


def test_std_would_miss_a1_and_r1(arrays, tol):
    # Each holds one value (0.999), yet rounding gives a std that is not 0. In float32
    # it is about 1.2e-7 on the full training file and about 6e-8 on R-1's fit rows,
    # both above tol. max - min is exactly 0.
    for chan in ("A-1", "R-1"):
        train, _ = arrays[chan]
        assert float(train[:, 0].std()) > tol
        assert float(np.ptp(train[:, 0])) == 0.0
        assert sensor_is_constant(train, tol)
        assert sensor_is_constant(fit_rows(train), tol)
    assert float(fit_rows(arrays["R-1"][0])[:, 0].std()) > tol


def test_test_rows_would_change_four_kept_counts(arrays, tol):
    # Shows test_kept_flag_counts would catch a mask built from test rows by mistake.
    changed = {
        chan
        for chan, (kept, _) in KEPT_FLAGS.items()
        if int((~constant_columns(arrays[chan][1], tol))[1:].sum()) != kept
    }
    assert changed == {"P-1", "T-1", "C-1", "D-14"}


def test_d12_and_d13_keep_only_the_sensor(cfg, arrays, tol):
    for chan in ("D-12", "D-13"):
        assert constant_columns(fit_rows(arrays[chan][0]), tol).all()  # all constant
        mask = channel_feature_mask(cfg, chan)
        assert mask[0]
        assert not mask[1:].any()


def test_mask_always_keeps_a_constant_sensor(cfg, arrays, tol):
    assert sensor_is_constant(fit_rows(arrays["D-14"][0]), tol)  # a starter
    assert channel_feature_mask(cfg, "D-14")[0]


def test_mask_for_unlabelled_channel_raises(cfg):
    with pytest.raises(KeyError):
        channel_feature_mask(cfg, "T-10")


def test_65_channels_have_flags_that_only_change_in_test(cfg, labels, tol):
    # Data check over all 82 files. The mask uses training rows only;
    # test rows are looked at here just to count the flags that switch on later.
    data_dir = cfg["paths"]["data_dir"]
    count = 0
    for path in sorted((data_dir / "test").glob("*.npy")):
        chan = path.stem
        n_features = (
            cfg["data"]["n_features"][labels[chan].spacecraft] if chan in labels else T10_FEATURES
        )
        train = load_channel(chan, "train", data_dir, n_features)
        test = load_channel(chan, "test", data_dir, n_features)
        constant_in_training = constant_columns(fit_rows(train), tol)[1:]
        changes_in_test = np.ptp(test[:, 1:], axis=0) >= tol
        if (constant_in_training & changes_in_test).any():
            count += 1
    assert count == 65


def test_constant_checks_reject_bad_input():
    with pytest.raises(ValueError):
        constant_columns(np.zeros(10), 1e-8)  # 1-D
    with pytest.raises(ValueError):
        constant_columns(np.zeros((0, 3)), 1e-8)  # no rows
    with pytest.raises(ValueError):
        constant_columns(np.zeros((10, 3)), 0.0)  # tol must be positive


# ================================================================ labels


def test_label_file_has_82_rows_and_81_channels(raw_rows, labels):
    assert len(raw_rows) == 82
    assert len({r["chan_id"] for r in raw_rows}) == 81
    assert len(labels) == 81


def test_class_column_needs_custom_parsing(raw_rows, labels):
    raw = next(r["class"] for r in raw_rows if r["chan_id"] == "T-1")
    assert raw == "[point, contextual]"
    with pytest.raises(ValueError):
        ast.literal_eval(raw)
    assert [e.cls for e in labels["T-1"].events] == ["point", "contextual"]


def test_p2_merged_and_unmerged(labels, labels_unmerged):
    assert labels["P-2"].events == (Event(5300, 6575, "point"),)
    assert labels_unmerged["P-2"].events == (
        Event(5350, 6575, "point"),
        Event(5300, 6420, "point"),
    )


def test_event_totals(labels, labels_unmerged):
    assert count_events(labels_unmerged) == Counter(point=62, contextual=43)
    assert sum(count_events(labels_unmerged).values()) == 105
    assert count_events(labels) == Counter(point=61, contextual=43)
    assert sum(count_events(labels).values()) == 104


def test_unordered_ranges_keep_csv_order(labels):
    assert [(e.start, e.end) for e in labels["P-1"].events] == [
        (2149, 2349),
        (4536, 4844),
        (3539, 3779),
    ]
    assert labels["E-12"].events == (
        Event(5610, 6141, "contextual"),
        Event(5000, 5050, "contextual"),
    )
    assert labels["P-11"].events == (Event(1778, 1898, "point"), Event(1238, 1344, "point"))


def test_class_stays_with_its_range(tmp_path):
    path = write_csv(tmp_path, ['X-1,SMAP,"[[500, 600], [100, 200]]","[contextual, point]",1000'])
    assert parse_labels(path)["X-1"].events == (
        Event(500, 600, "contextual"),
        Event(100, 200, "point"),
    )


def test_event_may_end_on_last_row(tmp_path):
    # Inclusive ends: with 100 rows the last valid row is 99.
    path = write_csv(tmp_path, ['X-1,SMAP,"[[10, 99]]",[point],100'])
    assert parse_labels(path)["X-1"].events == (Event(10, 99, "point"),)


@pytest.mark.parametrize(
    "lines",
    [
        ['X-1,SMAP,"[[1, 2], [3, 4]]",[point],100'],  # 2 ranges, 1 class
        ['X-1,SMAP,"[[10, 100]]",[point],100'],  # row 100 does not exist
        ['X-1,SMAP,"[[20, 10]]",[point],100'],  # start after end
        ['X-1,SMAP,"[[1, 2]]",[spike],100'],  # unknown class
        ['X-1,MARS,"[[1, 2]]",[point],100'],  # unknown spacecraft
        ['X-1,SMAP,"[[1, 2]]",[point],100', 'X-1,SMAP,"[[5, 6]]",[point],100'],  # duplicate
    ],
)
def test_bad_label_rows_raise(tmp_path, lines):
    with pytest.raises(ValueError):
        parse_labels(write_csv(tmp_path, lines))


def test_missing_label_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_labels(tmp_path / "no_such_file.csv")


def test_starter_channels_have_10_events(labels):
    assert count_events(labels, STARTERS) == Counter(point=4, contextual=6)


def test_unlabelled_file_is_skipped_and_printed(data_dir, labels, capsys):
    channels = list_channels(data_dir, labels)
    assert len(channels) == 81
    assert "T-10" not in channels
    assert all(chan in channels for chan in STARTERS)
    out = capsys.readouterr().out
    assert out.count("Skipping") == 1
    assert "T-10" in out


# ================================================================ loading


def test_every_labelled_channel_loads(arrays, labels):
    assert len(arrays) == 81
    for chan, (train, test) in arrays.items():
        info = labels[chan]
        assert train.shape[0] > W, chan
        # Every column after the sensor is a command flag that is exactly 0 or 1.
        assert np.isin(train[:, 1:], (0.0, 1.0)).all(), chan
        assert np.isin(test[:, 1:], (0.0, 1.0)).all(), chan
        # Label ranges index raw test rows, so they must fit inside the test file.
        assert test.shape[0] == info.num_values, chan
        assert all(0 <= e.start <= e.end < test.shape[0] for e in info.events), chan


def test_scaling_facts_and_nothing_is_rescaled(arrays, cfg):
    # Compare with a tolerance of 1e-6 (the files are rounded), and never rescale.
    tol = cfg["data"]["scale_tol"]
    test_odd, train_only = set(), set()
    for chan, (train, test) in arrays.items():
        lo, hi = float(test[:, 0].min()), float(test[:, 0].max())
        if abs(lo + 1) <= tol and abs(hi - 1) <= tol:
            if train[:, 0].min() < -1 - tol or train[:, 0].max() > 1 + tol:
                train_only.add(chan)
        else:
            test_odd.add(chan)
    assert test_odd == TEST_SCALE_ODD
    assert train_only == TRAIN_ONLY_OUTSIDE
    # M-6 test reaches 258.1 and must be kept as it is.
    assert float(arrays["M-6"][1][:, 0].max()) == pytest.approx(258.108, abs=1e-3)


def test_load_channel_returns_float32_copy(data_dir):
    first = load_channel("A-4", "train", data_dir, 25)
    assert first.dtype == np.float32
    first[:] = 0.0  # changes only the copy in memory
    again = load_channel("A-4", "train", data_dir, 25)
    assert not np.all(again == 0.0)


def test_load_channel_missing_file_raises(data_dir):
    with pytest.raises(FileNotFoundError):
        load_channel("Z-99", "train", data_dir, 25)


def test_load_channel_bad_split_raises(data_dir):
    with pytest.raises(ValueError):
        load_channel("A-4", "val", data_dir, 25)


def test_load_channel_wrong_feature_count_raises(data_dir):
    with pytest.raises(ValueError, match="expected 55 features, got 25"):
        load_channel("A-4", "test", data_dir, 55)


def test_load_channel_not_2d_raises(tmp_path):
    save_npy(tmp_path, "train", "X-1", np.zeros(10))
    with pytest.raises(ValueError, match="2-D"):
        load_channel("X-1", "train", tmp_path, 3)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_load_channel_non_finite_raises(tmp_path, bad_value):
    arr = np.zeros((10, 3))
    arr[4, 0] = bad_value
    save_npy(tmp_path, "train", "X-1", arr)
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_channel("X-1", "train", tmp_path, 3)
