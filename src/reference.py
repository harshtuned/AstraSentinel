"""Read NASA's published detections, for tests and for the reference row of result tables.

The file is results/2018-05-19_15.00.10.csv from NASA JPL's telemanom repository
(https://github.com/khundman/telemanom), copied unchanged into tests/fixtures/ next to
telemanom's licence. Copyright (c) 2018, California Institute of Technology ("Caltech").
U.S. Government sponsorship acknowledged.

The file has one row per row of labeled_anomalies.csv: 82 rows, with P-2 twice. A row's
predicted ranges are its tp_sequences plus its fp_sequences. Like the labels, they are raw
test-file rows, inclusive at both ends.

Its num_test_values column is not the length of the test file. It is the number of rows
NASA's model scored, 260 fewer: the first 250 rows only fill the first input window, and
the last 10 rows have no prediction. That holds for all 82 rows and is checked below.

It is used for three things only:
- tests: its ranges, scored by src/evaluate.py, must give the counts NASA published;
- the "NASA reference" row of a results table: its ranges are scored with our own code,
  next to our models, so the comparison uses one scoring method;
- checking our port of telemanom's threshold, together with the folder of NASA's own run
  (predictions y_hat, smoothed errors and params.log, part of the data download).
Nothing from either is loaded into a model, a score, a threshold or a setting.
"""

from __future__ import annotations

import ast
import csv
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.dataset import ChannelLabels, Event

# The results file repeats the label columns, so it is read with the same parsers as
# labeled_anomalies.csv: one parser for that format in the whole project.
from src.dataset import _parse_classes, _parse_ranges

Range = tuple[int, int]
NASA_UNSCORED_ROWS = 260  # test rows minus num_test_values, in every row of the file
REQUIRED_COLUMNS = {
    "chan_id", "spacecraft", "num_test_values", "anomaly_sequences", "class",
    "tp_sequences", "fp_sequences", "true_positives", "false_positives", "false_negatives",
}


@dataclass(frozen=True)
class ReferenceRow:
    """One row of NASA's results file, as it is."""

    chan: str
    spacecraft: str
    num_scored: int  # num_test_values: rows NASA scored, the test-file length minus 260
    events: tuple[Event, ...]  # this row's own anomaly_sequences and class columns
    predicted: tuple[Range, ...]  # tp_sequences then fp_sequences, in file order
    nasa_counts: tuple[int, int, int]  # NASA's own true_positives, false_positives, false_negatives


def _parse_predicted(raw: str, chan: str, column: str) -> list[Range]:
    """Parse '[(2130, 2349), (3540, 3679)]' or '[[3190, 3329]]' or '[]'."""
    value = ast.literal_eval(raw)
    if not isinstance(value, list):
        raise ValueError(f"{chan}: {column} is not a list: {raw!r}")
    out = []
    for pair in value:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in pair)
        ):
            raise ValueError(f"{chan}: bad range {pair!r} in {column}")
        if pair[0] > pair[1]:
            raise ValueError(f"{chan}: range {pair!r} in {column} has start after end")
        out.append((pair[0], pair[1]))
    return out


def load_reference_rows(path: str | Path) -> list[ReferenceRow]:
    """Every row of NASA's results file, in file order. P-2 stays as two rows."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"NASA results file not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing column(s): {sorted(missing)}")
        raw_rows = list(reader)
    if not raw_rows:
        raise ValueError(f"{path} has no rows")

    rows = []
    for r in raw_rows:
        chan = r["chan_id"].strip()
        ranges = _parse_ranges(r["anomaly_sequences"], chan)
        classes = _parse_classes(r["class"], chan)
        if len(ranges) != len(classes):
            raise ValueError(f"{chan}: {len(ranges)} ranges but {len(classes)} classes")
        # Class i belongs to range i. Bounds are checked when the ranges are scored,
        # against the real test-file length (this file does not hold it).
        events = tuple(Event(start, end, cls) for (start, end), cls in zip(ranges, classes))
        predicted = _parse_predicted(r["tp_sequences"], chan, "tp_sequences") + _parse_predicted(
            r["fp_sequences"], chan, "fp_sequences"
        )
        nasa = (int(r["true_positives"]), int(r["false_positives"]), int(r["false_negatives"]))
        rows.append(
            ReferenceRow(chan, r["spacecraft"].strip(), int(r["num_test_values"]), events, tuple(predicted), nasa)
        )
    return rows


def merge_ranges(ranges: Iterable[Sequence[int]]) -> list[Range]:
    """Sort ranges and join those that share at least one row.

    Ranges that only touch, such as (100, 200) and (201, 300), stay apart: they share no
    row, and the scoring treats them as two ranges.
    """
    out: list[Range] = []
    for start, end in sorted((int(s), int(e)) for s, e in ranges):
        if start > end:
            raise ValueError(f"range ({start}, {end}) has start after end")
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def reference_predictions(path: str | Path, labels: dict[str, ChannelLabels]) -> dict[str, list[Range]]:
    """NASA's predicted ranges with one entry per labelled channel, in label order.

    P-2 has two rows in the file. Our results merge its two label rows into one event, so
    its predictions are merged the same way: the union of both rows' ranges (both rows hold
    the same range). Raises unless the file covers exactly the channels in `labels`, with the
    same spacecraft, and NASA's scored rows are the test-file length minus 260.
    """
    by_chan: dict[str, list[Range]] = {}
    for row in load_reference_rows(path):
        if row.chan not in labels:
            raise ValueError(f"{row.chan} is in the NASA results file but has no label row")
        info = labels[row.chan]
        if row.spacecraft != info.spacecraft:
            raise ValueError(f"{row.chan}: NASA results say {row.spacecraft}, the labels say {info.spacecraft}")
        if row.num_scored != info.num_values - NASA_UNSCORED_ROWS:
            raise ValueError(
                f"{row.chan}: NASA scored {row.num_scored} rows, but the test file has "
                f"{info.num_values}; expected {info.num_values - NASA_UNSCORED_ROWS}"
            )
        by_chan.setdefault(row.chan, []).extend(row.predicted)
    missing = sorted(labels.keys() - by_chan.keys())
    if missing:
        raise ValueError(f"No NASA results for labelled channel(s): {missing}")
    return {chan: merge_ranges(by_chan[chan]) for chan in labels}


# ---------------------------------------------------------------- NASA's own run (a check only)

NASA_WINDOW = 250  # the first 250 test rows fill the first input window, so y_hat[i] is row 250 + i
NASA_STEPS = 10  # telemanom forecasts 10 steps; y_hat is the forecast of the first one


@dataclass(frozen=True)
class NasaRun:
    """One channel of NASA's run. Item i of each array belongs to raw test row 250 + i."""

    errors: np.ndarray  # |y_hat - sensor|, before smoothing
    targets: np.ndarray  # (n, 10): the sensor at rows 250 + i .. 259 + i, telemanom's y_test
    smoothed: np.ndarray  # the smoothed errors NASA saved


def load_nasa_run(run_dir: str | Path, chan: str, test_sensor: np.ndarray) -> NasaRun:
    """NASA's errors for one channel. test_sensor is column 0 of the raw test file, float64."""
    arrays = {}
    for name in ("y_hat", "smoothed_errors"):
        path = Path(run_dir) / name / f"{chan}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"NASA run file not found: {path}")
        arrays[name] = np.load(path, allow_pickle=False)
        if arrays[name].shape != (len(test_sensor) - NASA_UNSCORED_ROWS,):
            raise ValueError(f"{path}: shape {arrays[name].shape} does not fit {len(test_sensor)} test rows")
    n = len(arrays["y_hat"])
    targets = np.lib.stride_tricks.sliding_window_view(test_sensor, NASA_STEPS)[NASA_WINDOW : NASA_WINDOW + n]
    return NasaRun(np.abs(arrays["y_hat"] - targets[:, 0]), targets, arrays["smoothed_errors"])


def parse_run_log(path: str | Path) -> tuple[list[tuple[str, tuple[int, int, int]]], tuple[int, int, int]]:
    """(channel, (TP, FP, FN)) for each label row in params.log, in file order, and the final totals."""
    text = Path(path).read_text(encoding="utf-8")
    rows = [
        (chan, (int(tp), int(fp), int(fn)))
        for chan, tp, fp, fn in re.findall(
            r"Stream # \d+: (\S+)\s(?:(?!Stream #).)*?INFO TP: (\d+)\s+FP: (\d+)\s+FN: (\d+)", text, re.S
        )
    ]
    if not rows or len(rows) != len(re.findall(r"Stream # \d+:", text)):
        raise ValueError(f"{path}: could not read the counts of every channel")
    found = [re.findall(rf"INFO {name}: (\d+)", text)
             for name in ("True Positives", "False Positives", "False Negatives")]
    if any(len(f) != 1 for f in found):
        raise ValueError(f"{path}: no single set of final totals")
    totals = (int(found[0][0]), int(found[1][0]), int(found[2][0]))
    if totals != tuple(sum(r[1][k] for r in rows) for k in range(3)):
        raise ValueError(f"{path}: the final totals are not the sum of the channels")
    return rows, totals
