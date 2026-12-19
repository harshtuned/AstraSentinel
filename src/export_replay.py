"""Write the small replay pack that the dashboard reads: results/replay/<channel>.npz.

    python -m src.export_replay

The scores of the run on every channel are too large for the repo. This script copies the part that the
dashboard shows: the five starter channels and the channels of the three failure cases, every detector,
both thresholds. Nothing is trained, and it uses only the full run's scores, never the laptop's earlier
ones. It stops unless the alarms give exactly the counts of results/phase7_per_channel.csv.

When is an alarm known? A replay may only show what a monitor could know at that row. So every alarm row
comes with the row at which it is known to be an alarm ("known at"):
- Static threshold: a row over the threshold is known at once. A row between two of them, which is an
  alarm only because alarms up to 10 rows apart are joined, is known at the next row over the threshold.
- Dynamic threshold: a row is decided when the last row of its batch has arrived, because the batch is
  part of the window that its threshold comes from (DynamicResult.last_used in src/thresholding.py).
  That is 0 to 69 rows later, and much longer in the first window.
A range is known at the row where its first row is known. A dynamic range over several batches grows
after that, so its end can be known later than its start.

What a file holds. Arrays marked * have one value per scored row: value i is for raw row window + i.
Every "known at" is a raw row, and -1 means never.
  sensor                         column 0 of the whole test file, from row 0
  events                         the labelled anomalies, (first row, last row), both inclusive
  window                         W: the first scored row
  dynamic_threshold_known_at *   row at which the dynamic threshold is known (the same for every detector)
  smoothed_known_at *            row at which the smoothed score is known: its own row, except at the start
and for every detector D:
  D_scores *                     the scores of the full run, rounded to float32
  D_smoothed *                   the smoothed scores, which the dynamic threshold is compared with
  D_static_threshold             one value, in float64 as in the per-channel results file
  D_dynamic_threshold *          alarm when the smoothed score is at or above this
  D_dynamic_threshold_low *      ... or at or below this: unusually low scores raise alarms too
and for every detector D and threshold T (static, dynamic):
  D_T_ranges                     the alarms, (first row, last row), both inclusive
  D_T_known_at                   row at which each range is first known
  D_T_alarm_known_at *           row at which this row is known to be an alarm, -1 when it is none
The ranges are found with the original float64 scores, before the rounding. To find them again from the
rounded scores, round the static threshold to float32 too: hundreds of rows of D-14 score exactly the
threshold, and rounding only one side would move some of them over it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from src.baselines import per_channel_row, score_ranges
from src.compare import (
    PRUNING_FIELDS,
    SAVED_METHODS,
    THRESHOLDS,
    Inputs,
    Scores,
    find_alarms,
    load_inputs,
    saved_scores,
)
from src.full_run import COUNT_FIELDS, check_one_gpu, full_config
from src.model import MODELS
from src.thresholding import DynamicSettings, Range, dynamic_ranges, dynamic_settings, flagged_rows
from src.train import _same_value, load_channel_data, read_rows
from src.utils import load_config

REPLAY_DIR = "replay"  # inside results_dir
MAX_BYTES = 5_000_000  # the whole folder: it is part of the repo
NEVER = -1


def replay_channels(cfg: dict) -> list[str]:
    """The starter channels, then the channels of the failure cases."""
    cases = read_rows(Path(cfg["outputs"]["results_dir"]) / "phase7_failure_cases.csv")
    return list(dict.fromkeys([*cfg["starter_channels"], *(r["chan"] for r in cases)]))


# ---------------------------------------------------------------- when is it known?


def static_alarm_known_at(flagged: np.ndarray, ranges: list[Range], first_row: int, n_scores: int) -> np.ndarray:
    """Per score: the raw row at which its row is known to be an alarm, NEVER when it is none.

    flagged: the raw rows over the threshold, in increasing order. Every range starts and ends with one."""
    known = np.full(n_scores, NEVER, dtype=np.int32)
    for start, end in ranges:
        rows = np.arange(start, end + 1)
        known[rows - first_row] = flagged[np.searchsorted(flagged, rows)]  # the first one at or after the row
    return known


def dynamic_alarm_known_at(last_used: np.ndarray, ranges: list[Range], first_row: int) -> np.ndarray:
    """Per score: the raw row at which its row is known to be an alarm, NEVER when it is none.

    last_used: index of the last score that each row's decision depends on."""
    known = np.full(len(last_used), NEVER, dtype=np.int32)
    for start, end in ranges:
        part = slice(start - first_row, end - first_row + 1)
        if (last_used[part] < 0).any():
            raise ValueError(f"alarm ({start}, {end}) holds a row that no window decided about")
        known[part] = last_used[part] + first_row
    return known


def smoothed_known_at(n_scores: int, s: DynamicSettings, first_row: int) -> np.ndarray:
    """Per score: the raw row at which its smoothed score is known.

    Smoothing uses earlier scores only, except at the start: the first `history` values are all replaced by
    the mean of the first 2 x history, so they are known when the last of those is."""
    known = np.arange(first_row, first_row + n_scores, dtype=np.int32)
    known[: s.history] = first_row + min(2 * s.history, n_scores) - 1
    return known


# ---------------------------------------------------------------- one channel


def check_against_report(inp: Inputs, report: list[dict], method: str, threshold: str, chan: str,
                         ranges: list[Range], notes: dict) -> None:
    """Raise unless these alarms give the same threshold and counts as the per-channel results file."""
    found = [r for r in report if (r["method"], r["threshold"], r["chan"]) == (method, threshold, chan)]
    if len(found) != 1:
        raise ValueError(f"the results file has {len(found)} rows for {method} {threshold} {chan}")
    counts = score_ranges(inp.labels[chan], ranges, inp.window)
    here = per_channel_row(method, "", inp.rows[chan], "", "", ranges, *counts)
    here |= {**dict.fromkeys(PRUNING_FIELDS, ""), **notes}
    bad = [f for f in COUNT_FIELDS if not _same_value(here[f], found[0][f])]
    if bad:
        raise ValueError(f"{method} {threshold} {chan} differs from the results file in {bad}. "
                         "Run `python -m src.full_run report` first.")


def channel_pack(cfg: dict, inp: Inputs, scores: dict[str, Scores], report: list[dict], chan: str) -> dict:
    """Every array of one channel's file. The keys are explained at the top of this file."""
    w, s, label = inp.window, dynamic_settings(cfg), inp.labels[chan]
    n = label.num_values - w
    pack = {
        "sensor": load_channel_data(cfg, chan).test[:, 0].astype(np.float32),  # checks the number of rows too
        "events": np.array([(ev.start, ev.end) for ev in label.events], dtype=np.int32).reshape(-1, 2),
        "window": np.int32(w),
        "smoothed_known_at": smoothed_known_at(n, s, w),
    }
    for method in SAVED_METHODS:
        test = scores[method][chan][1]
        alarms = {t: find_alarms(cfg, replace(inp, channels=[chan]), method, t, scores[method]) for t in THRESHOLDS}
        for t, found in alarms.items():
            check_against_report(inp, report, method, t, chan, found.ranges[chan], found.notes[chan])

        limit = alarms["static"].notes[chan]["threshold_value"]
        checked = method in cfg["threshold"]["dynamic"]["sensor_check"]
        dynamic = dynamic_ranges(test, s, first_row=w, n_rows=label.num_values,
                                 sensor=inp.sensor(chan) if checked else None)
        if dynamic.ranges != alarms["dynamic"].ranges[chan]:
            raise ValueError(f"{method} {chan}: the dynamic threshold gave two different answers")
        decided = np.where(dynamic.last_used >= 0, dynamic.last_used + w, NEVER).astype(np.int32)
        if not np.array_equal(pack.setdefault("dynamic_threshold_known_at", decided), decided):
            raise ValueError(f"{chan}: the detectors' thresholds are known at different rows")
        pack |= {
            f"{method}_scores": test.astype(np.float32),
            f"{method}_smoothed": dynamic.smoothed.astype(np.float32),
            f"{method}_static_threshold": np.float64(limit),
            f"{method}_dynamic_threshold": dynamic.upper.astype(np.float32),
            f"{method}_dynamic_threshold_low": dynamic.lower.astype(np.float32),
        }
        flagged = flagged_rows(test, limit, first_row=w)
        known = {
            "static": static_alarm_known_at(flagged, alarms["static"].ranges[chan], w, n),
            "dynamic": dynamic_alarm_known_at(dynamic.last_used, dynamic.ranges, w),
        }
        for t, per_row in known.items():
            ranges = np.array(alarms[t].ranges[chan], dtype=np.int32).reshape(-1, 2)
            pack |= {f"{method}_{t}_ranges": ranges, f"{method}_{t}_known_at": per_row[ranges[:, 0] - w],
                     f"{method}_{t}_alarm_known_at": per_row}
    return pack


# ---------------------------------------------------------------- the folder


def folder_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.iterdir())


def export(cfg: dict, channels: list[str], log=print) -> Path:
    """Write one file per channel. cfg: the config of the full run. Returns the folder."""
    folder = Path(cfg["outputs"]["results_dir"]) / REPLAY_DIR
    other = sorted(p.name for p in folder.glob("*") if p.name not in {f"{c}.npz" for c in channels})
    if other:
        raise ValueError(f"{folder} holds files of no replay channel: {other}. Remove them first.")
    check_one_gpu(cfg, [(m, c) for m in MODELS for c in channels])  # the deep scores must be the full run's
    inp = load_inputs(cfg, channels)
    scores = {m: saved_scores(cfg, inp, m) for m in SAVED_METHODS}  # raises if a model is missing or outdated
    report = read_rows(Path(cfg["outputs"]["results_dir"]) / "phase7_per_channel.csv")
    packs = {chan: channel_pack(cfg, inp, scores, report, chan) for chan in channels}
    folder.mkdir(parents=True, exist_ok=True)
    for chan, pack in packs.items():
        path = folder / f"{chan}.npz"
        np.savez_compressed(path, **pack)
        log(f"{chan:5} {len(pack['sensor'])} rows, {path.stat().st_size / 1e6:.2f} MB")
    size = folder_bytes(folder)
    if size >= MAX_BYTES:
        raise ValueError(f"{folder} holds {size / 1e6:.2f} MB, and must stay under {MAX_BYTES / 1e6:.0f} MB")
    log(f"Wrote {len(packs)} files to {folder}: {size / 1e6:.2f} MB in total (limit {MAX_BYTES / 1e6:.0f} MB)")
    return folder


def main() -> None:
    cfg = full_config(load_config())
    export(cfg, replay_channels(cfg))


if __name__ == "__main__":
    main()
