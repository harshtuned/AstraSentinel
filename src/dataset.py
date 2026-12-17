"""Load NASA SMAP/MSL channels, parse the labels, build windows, split by time.

Data layout (NASA's SMAP/MSL release, the same files the telemanom repo uses):
- data/train/<chan>.npy and data/test/<chan>.npy, shape (time, features).
- Column 0 is the sensor and the only target. Columns 1+ are 0/1 command flags (inputs only).
- labeled_anomalies.csv has one row per channel (P-2 has two). Ranges are inclusive
  at both ends and index rows of the raw test file.

Nothing here rescales, clips or drops values, and nothing writes to data/.
Run `python -m src.dataset` from the repo root for a summary of the starter channels.
"""

from __future__ import annotations

import ast
import csv
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils import load_config, set_seed

SPLITS = ("train", "test")
MODES = ("forecast", "reconstruct")
CLASSES = ("point", "contextual")
SPACECRAFT = ("SMAP", "MSL")
DUPLICATED_CHANNEL = "P-2"  # the only channel with two label rows; their ranges overlap
REQUIRED_COLUMNS = {"chan_id", "spacecraft", "anomaly_sequences", "class", "num_values"}


@dataclass(frozen=True)
class Event:
    """One labelled anomaly. `start` and `end` are raw test-file rows, both inclusive."""

    start: int
    end: int
    cls: str  # "point" or "contextual"


@dataclass(frozen=True)
class ChannelLabels:
    """Everything labeled_anomalies.csv says about one channel."""

    chan: str
    spacecraft: str
    num_values: int  # number of rows in the channel's test file
    events: tuple[Event, ...]


# ---------------------------------------------------------------- labels


def _parse_ranges(raw: str, chan: str) -> list[tuple[int, int]]:
    """Parse anomaly_sequences, e.g. '[[2149, 2349], [4536, 4844]]'."""
    ranges = ast.literal_eval(raw)
    if not isinstance(ranges, list) or not ranges:
        raise ValueError(f"{chan}: anomaly_sequences is not a non-empty list: {raw!r}")
    out = []
    for pair in ranges:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in pair)
        ):
            raise ValueError(f"{chan}: bad range {pair!r} in {raw!r}")
        out.append((pair[0], pair[1]))
    return out


def _parse_classes(raw: str, chan: str) -> list[str]:
    """Parse '[point, contextual]'. It has no quotes, so ast.literal_eval fails on it."""
    text = raw.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError(f"{chan}: class column is not a bracketed list: {raw!r}")
    classes = [part.strip() for part in text[1:-1].split(",")]
    unknown = [c for c in classes if c not in CLASSES]
    if unknown:
        raise ValueError(f"{chan}: unknown class value(s) {unknown} in {raw!r}")
    return classes


def _build_events(
    chan: str, ranges: list[tuple[int, int]], classes: list[str], num_values: int
) -> list[Event]:
    """Pair range i with class i and check each range fits in rows 0..num_values-1.

    Ranges are not always in time order (P-1, E-12, P-11), so neither list may be
    sorted on its own: class i belongs to range i.

    num_values comes from the CSV; this does not open the test file. A test checks that
    num_values equals the test file's length for every channel.
    """
    if len(ranges) != len(classes):
        raise ValueError(f"{chan}: {len(ranges)} ranges but {len(classes)} classes")
    events = []
    for (start, end), cls in zip(ranges, classes):
        # Ranges include both end rows (NASA scores with range(start, end + 1)),
        # so the last valid row is num_values - 1.
        if not 0 <= start <= end < num_values:
            raise ValueError(
                f"{chan}: range [{start}, {end}] does not fit rows 0..{num_values - 1}"
            )
        events.append(Event(start, end, cls))
    return events


def _merge_overlapping(chan: str, events: list[Event]) -> list[Event]:
    """Merge overlapping events into one. Sorting whole Events keeps each class with its range."""
    merged: list[Event] = []
    for ev in sorted(events, key=lambda e: (e.start, e.end)):
        if merged and ev.start <= merged[-1].end:
            last = merged[-1]
            if ev.cls != last.cls:
                raise ValueError(f"{chan}: overlapping events have different classes: {last}, {ev}")
            merged[-1] = Event(last.start, max(last.end, ev.end), last.cls)
        else:
            merged.append(ev)
    return merged


def parse_labels(csv_path: str | Path, merge_p2: bool = True) -> dict[str, ChannelLabels]:
    """Read labeled_anomalies.csv into {channel: ChannelLabels}.

    Events keep their CSV order, and class i stays paired with range i.
    P-2 has two rows with overlapping ranges. With merge_p2=True its overlapping ranges become one
    event [5300, 6575] (104 events in total). With merge_p2=False both are kept (105).
    Any other duplicated channel raises, because none is expected.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Label file not found: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{csv_path} is missing column(s): {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{csv_path} has no label rows")

    labels: dict[str, ChannelLabels] = {}
    for row in rows:
        chan = row["chan_id"].strip()
        spacecraft = row["spacecraft"].strip()
        if spacecraft not in SPACECRAFT:
            raise ValueError(f"{chan}: unknown spacecraft {spacecraft!r}")
        num_values = int(row["num_values"])
        ranges = _parse_ranges(row["anomaly_sequences"], chan)
        classes = _parse_classes(row["class"], chan)
        events = _build_events(chan, ranges, classes, num_values)

        if chan in labels:
            if chan != DUPLICATED_CHANNEL:
                raise ValueError(
                    f"{chan} has more than one label row; only {DUPLICATED_CHANNEL} should"
                )
            first = labels[chan]
            if (first.spacecraft, first.num_values) != (spacecraft, num_values):
                raise ValueError(f"{chan}: its label rows disagree on spacecraft or num_values")
            events = list(first.events) + events
            if merge_p2:
                events = _merge_overlapping(chan, events)
        labels[chan] = ChannelLabels(chan, spacecraft, num_values, tuple(events))
    return labels


def count_events(
    labels: dict[str, ChannelLabels], channels: Iterable[str] | None = None
) -> Counter:
    """Count events by class, over every channel or only the given ones."""
    chans = labels.keys() if channels is None else channels
    return Counter(ev.cls for chan in chans for ev in labels[chan].events)


# ---------------------------------------------------------------- files


def list_channels(data_dir: str | Path, labels: dict[str, ChannelLabels]) -> list[str]:
    """Return the labelled channels that have both a train and a test file, sorted.

    A .npy file with no label row is skipped and its name printed (in this release only T-10).
    A labelled channel with a missing file, or a train/test mismatch, raises.
    """
    data_dir = Path(data_dir)
    names: dict[str, set[str]] = {}
    for split in SPLITS:
        folder = data_dir / split
        if not folder.is_dir():
            raise FileNotFoundError(f"Data folder not found: {folder}")
        names[split] = {p.stem for p in folder.glob("*.npy")}
    if names["train"] != names["test"]:
        raise ValueError(
            "train and test files differ. "
            f"Only in train: {sorted(names['train'] - names['test'])}. "
            f"Only in test: {sorted(names['test'] - names['train'])}."
        )
    files = names["train"]
    missing = sorted(labels.keys() - files)
    if missing:
        raise FileNotFoundError(f"Labelled channel(s) with no .npy file: {missing}")
    for chan in sorted(files - labels.keys()):
        print(f"Skipping {chan}: it has no row in the label file")
    return sorted(files & labels.keys())


def load_channel(chan: str, split: str, data_dir: str | Path, n_features: int) -> np.ndarray:
    """Load data/<split>/<chan>.npy as a new float32 array of shape (time, n_features).

    Raises if the file is missing, the array is not 2-D, has no rows, has the wrong
    number of columns, or holds NaN or infinite values. Values are never rescaled,
    clipped or changed, and the file on disk is never written: NASA already scaled the
    sensor, and channels that fall outside [-1, 1] show how it was scaled, so they stay
    exactly as released.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = Path(data_dir) / split / f"{chan}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Channel file not found: {path}")
    raw = np.load(path, allow_pickle=False)
    if raw.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D array (time, features), got shape {raw.shape}")
    if raw.shape[0] == 0:
        raise ValueError(f"{path}: the file has no rows")
    if raw.shape[1] != n_features:
        raise ValueError(f"{path}: expected {n_features} features, got {raw.shape[1]}")
    arr = raw.astype(np.float32)  # astype always returns a new array
    if not np.isfinite(arr).all():
        bad = np.argwhere(~np.isfinite(arr))
        row, col = (int(v) for v in bad[0])
        raise ValueError(
            f"{path}: {len(bad)} NaN or infinite value(s) after conversion to float32, "
            f"first at row {row}, column {col}"
        )
    return arr


# ---------------------------------------------------------------- splits


def time_split(n_rows: int, window: int, val_fraction: float) -> tuple[range, range]:
    """Split one training file's target rows by time. Returns (train rows, validation rows).

    Targets are raw rows window..n_rows-1. The first floor((1 - val_fraction) * n_targets)
    are for training and the rest for validation, so validation always comes later in
    time. Fraction(str(val_fraction)) keeps the arithmetic exact (0.2 is exactly 1/5),
    so float rounding can never move a target across the split.
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction must be between 0 and 1, got {val_fraction}")
    n_targets = n_rows - window
    if n_targets < 1:
        raise ValueError(f"{n_rows} rows is too short for window {window}: no targets")
    n_train = math.floor((1 - Fraction(str(val_fraction))) * n_targets)
    n_val = n_targets - n_train
    if n_train < 1 or n_val < 1:
        raise ValueError(
            f"{n_rows} rows with window {window} gives {n_train} train and {n_val} "
            "validation targets; both must be at least 1"
        )
    first_val = window + n_train
    return range(window, first_val), range(first_val, n_rows)


def baseline_split(n_rows: int, window: int, val_fraction: float) -> tuple[range, range]:
    """Rows for the single-row baselines: fit on rows 0..cut-1, validate on rows cut..n_rows-1.

    cut = window + number of training targets, so the baselines use the same rows as the
    deep models: every row before cut is seen in training, every row from cut on only in
    validation. These fit rows are also the "training rows" for the constant checks below.
    """
    train_targets, _ = time_split(n_rows, window, val_fraction)
    cut = train_targets.stop
    return range(0, cut), range(cut, n_rows)


# ---------------------------------------------------------------- constant checks (train only)


def constant_columns(train_rows: np.ndarray, tol: float) -> np.ndarray:
    """Return one bool per column: True when max - min < tol in the given rows.

    Pass training rows only (the fit rows from baseline_split), never test rows.
    Uses max - min, not std: rounding can give a single-valued column a small std
    that is not 0. A-1 and R-1 hold one value, yet in float32 R-1's fit rows have a
    std of about 6e-8, and both full training files about 1.2e-7.
    """
    if not isinstance(train_rows, np.ndarray) or train_rows.ndim != 2:
        raise ValueError("train_rows must be a 2-D NumPy array (time, features)")
    if train_rows.shape[0] == 0:
        raise ValueError("train_rows has no rows")
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol}")
    return np.ptp(train_rows, axis=0) < tol


def sensor_is_constant(train_rows: np.ndarray, tol: float) -> bool:
    """True when the sensor (column 0) never changes in the training rows."""
    return bool(constant_columns(train_rows, tol)[0])


def _mask_from_rows(train_rows: np.ndarray, tol: float) -> np.ndarray:
    """Column 0 always, plus every flag that changes in the given rows. Private on purpose:
    callers use channel_feature_mask, which chooses the rows itself."""
    keep = ~constant_columns(train_rows, tol)
    keep[0] = True
    return keep


def channel_feature_mask(cfg: dict, chan: str) -> np.ndarray:
    """The feature mask for one channel: one bool per column, True = the models use it.

    Loads the channel's training file itself and looks only at the fit rows 0..cut-1,
    so test rows can never be passed in by mistake. All four models must get their
    mask from here. A flag that never changes in training means nothing a model could
    learn, so if it switches on in test the output is noise. Most channels have such a
    flag: constant in training, switching in test. Column 0 is kept
    even when it is constant. The dataset still returns every column.
    """
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    if chan not in labels:
        raise KeyError(f"{chan} has no label row, so it is not modelled")
    n_features = cfg["data"]["n_features"][labels[chan].spacecraft]
    train = load_channel(chan, "train", cfg["paths"]["data_dir"], n_features)
    fit_rows, _ = baseline_split(len(train), cfg["data"]["window"], cfg["data"]["val_fraction"])
    return _mask_from_rows(train[: fit_rows.stop], cfg["data"]["constant_tol"])


# ---------------------------------------------------------------- windows


class WindowDataset(Dataset):
    """Windows over one channel's array, built lazily in __getitem__.

    Item k is the score for raw row t = target_rows[k], never row k: the first window
    needs W earlier rows, so forgetting to add W back would shift every score W rows
    early. With the default targets, t = k + W. Two modes:
      forecast    (LSTM): X = arr[t-W : t, :]      ends one row before t,  y = arr[t, 0]
      reconstruct (CNN):  X = arr[t-W+1 : t+1, :]  ends at t,              y = X[:, 0]
    X always holds every column; the models apply channel_feature_mask themselves.
    Only the original 2-D array is stored, never all windows at once.
    One dataset never mixes channels or files, so no window crosses from one channel
    to another or from train to test.
    """

    def __init__(
        self, arr: np.ndarray, window: int, *, mode: str, targets: range | None = None
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not isinstance(arr, np.ndarray) or arr.ndim != 2:
            raise ValueError("arr must be a 2-D NumPy array (time, features)")
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        n_rows = arr.shape[0]
        if targets is None:
            targets = range(window, n_rows)
        if not isinstance(targets, range) or targets.step != 1:
            raise ValueError(f"targets must be a range with step 1, got {targets!r}")
        if len(targets) == 0:
            raise ValueError(f"no targets: {targets!r} is empty")
        # Both modes need t >= W (forecast reads rows t-W..t-1, reconstruct rows t-W+1..t).
        if targets.start < window or targets.stop > n_rows:
            raise ValueError(
                f"targets {targets!r} must lie inside rows {window}..{n_rows - 1}"
            )
        self.mode = mode
        self.window = window
        self.target_rows = targets
        # Shares memory with arr when it is already float32 and contiguous; nothing is written.
        self._data = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.target_rows)

    def __getitem__(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.target_rows[k]  # raises IndexError when k is out of range
        if self.mode == "forecast":
            return self._data[t - self.window : t], self._data[t, 0]
        x = self._data[t - self.window + 1 : t + 1]
        return x, x[:, 0]


# ---------------------------------------------------------------- summary


def main() -> None:
    """Print a summary of the data, to check it loads as expected."""
    cfg = load_config()
    set_seed(cfg["seed"])
    data_dir = cfg["paths"]["data_dir"]
    window = cfg["data"]["window"]
    val_fraction = cfg["data"]["val_fraction"]
    tol = cfg["data"]["constant_tol"]
    n_features = cfg["data"]["n_features"]

    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    channels = list_channels(data_dir, labels)
    totals = count_events(labels)
    print(f"Labelled channels with data: {len(channels)}")
    print(
        f"Events (P-2 merged: {cfg['data']['merge_p2']}): {sum(totals.values())} "
        f"({totals['point']} point, {totals['contextual']} contextual)"
    )

    constant = []
    for chan in channels:
        train = load_channel(chan, "train", data_dir, n_features[labels[chan].spacecraft])
        fit_rows, _ = baseline_split(len(train), window, val_fraction)
        if sensor_is_constant(train[: fit_rows.stop], tol):
            constant.append(chan)
    print(f"Constant training sensor: {len(constant)} channels: {', '.join(constant)}\n")

    for chan in cfg["starter_channels"]:
        info = labels[chan]
        train = load_channel(chan, "train", data_dir, n_features[info.spacecraft])
        test = load_channel(chan, "test", data_dir, n_features[info.spacecraft])
        train_targets, val_targets = time_split(len(train), window, val_fraction)
        fit_rows, val_rows = baseline_split(len(train), window, val_fraction)
        fit = train[: fit_rows.stop]
        mask = channel_feature_mask(cfg, chan)
        n_test = len(WindowDataset(test, window, mode="forecast"))  # same in both modes
        events = ", ".join(f"[{e.start}, {e.end}] {e.cls}" for e in info.events)
        print(
            f"{chan:5} {info.spacecraft:4} train {str(train.shape):11} test {str(test.shape):11} "
            f"| targets {len(train_targets)}/{len(val_targets)} "
            f"| baseline rows {len(fit_rows)}/{len(val_rows)} "
            f"| test windows {n_test} "
            f"| sensor constant: {'YES' if sensor_is_constant(fit, tol) else 'no'} "
            f"| flags kept {int(mask[1:].sum())}/{len(mask) - 1} "
            f"| events: {events}"
        )

    starter = count_events(labels, cfg["starter_channels"])
    print(
        f"\nStarter events: {sum(starter.values())} "
        f"({starter['point']} point, {starter['contextual']} contextual)"
    )


if __name__ == "__main__":
    main()
