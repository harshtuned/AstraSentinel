"""Compare the static and the dynamic threshold on every model, from saved scores.

Nothing is trained here. Isolation Forest, PCA, LSTM, CNN and last-value scores are read from
the scores folder, random scores are drawn again from their seeds, and each goes through both
thresholds of src/thresholding.py and the same event-level and row-level scoring. Labels are
used only for that scoring and to shade the plots.

Run from the repo root, in any order:
  python -m src.compare nasa       # check our port of telemanom's threshold against NASA's own run
  python -m src.compare lookahead  # measure how many later rows the dynamic threshold uses
  python -m src.compare report     # results table, chance test and figures
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from src.baselines import (
    METHOD_NAMES,
    NUMERIC_FIELDS,
    PER_CHANNEL_FIELDS,
    SUMMARY_FIELDS,
    ChannelRows,
    load_channel_rows,
    markdown_table,
    mean_and_std,
    per_channel_row,
    random_scores,
    score_ranges,
    static_detect,
    summary_row,
    write_csv,
)
from src.dataset import ChannelLabels, parse_labels
from src.evaluate import Counts, count_channel, shift_test, sum_counts
from src.model import MODELS
from src.reference import (
    NASA_STEPS,
    NASA_WINDOW,
    load_nasa_run,
    load_reference_rows,
    parse_run_log,
    reference_predictions,
)
from src.thresholding import DynamicSettings, Range, dynamic_ranges, dynamic_settings, window_layout
from src.train import (
    BLUE,
    INK,
    INK_2,
    LABEL_BAND,
    ORANGE,
    _same_value,
    _style_axes,
    load_channel_data,
    load_saved_scores,
    read_rows,
    require_finished,
    write_rows,
)
from src.utils import load_config, set_seed

SAVED_METHODS = ("isolation_forest", "pca", "lstm", "cnn", "last_value")
TABLE_METHODS = ("isolation_forest", "pca", "lstm", "cnn", "random", "last_value")
THRESHOLDS = ("static", "dynamic")
NO_CHECK = "dynamic, no sensor check"
SHOWN_WITHOUT_CHECK = ("lstm", "last_value")  # these get one more row in the results table
CHANCE_FIELDS = ("chance_row_f1", "chance_percentile")
CHANCE_COLUMNS = (("Row F1 by chance", "chance_row_f1", 3), ("Chance percentile", "chance_percentile", 1))
PHASE6_SUMMARY_FIELDS = [*SUMMARY_FIELDS[:-1], *CHANCE_FIELDS, "flooded_channels"]
PRUNING_FIELDS = ("windows_over_threshold", "windows_after_pruning", "largest_peak_step")
PHASE6_PER_CHANNEL_FIELDS = ["method", "threshold", *(f for f in PER_CHANNEL_FIELDS[1:] if f != "n_components"),
                             *PRUNING_FIELDS]
FIGURE_CHANNELS = ("A-4", "T-1")

Scores = dict[str, tuple[np.ndarray, np.ndarray]]  # channel -> (validation scores, test scores)


# ---------------------------------------------------------------- inputs


@dataclass(frozen=True)
class Inputs:
    channels: list[str]
    labels: dict[str, ChannelLabels]
    rows: dict[str, ChannelRows]
    window: int

    def sensor(self, chan: str) -> np.ndarray:
        """The sensor value of each scored test row (column 0 is always the first kept column)."""
        return self.rows[chan].test[:, 0].astype(np.float64)


def load_inputs(cfg: dict, channels: list[str] | None = None) -> Inputs:
    """Labels and rows of the given channels (default: the starter channels)."""
    channels = list(cfg["starter_channels"] if channels is None else channels)
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    return Inputs(channels, labels, {c: load_channel_rows(cfg, c) for c in channels}, cfg["data"]["window"])


def saved_scores(cfg: dict, inp: Inputs, method: str) -> Scores:
    """One model's saved scores, checked against the rows and mask they should belong to.

    For the deep models the checkpoint must also match the current settings, code and data."""
    out = {}
    for chan in inp.channels:
        if method in MODELS:
            require_finished(cfg, method, load_channel_data(cfg, chan))
        s, rows = load_saved_scores(cfg, method, chan), inp.rows[chan]
        if (int(s["val_first_row"]), int(s["test_first_row"])) != (rows.val_first_row, inp.window):
            raise ValueError(f"{method} {chan}: saved scores start at the wrong rows")
        if len(s["val_scores"]) != len(rows.val) or len(s["test_scores"]) != len(rows.test):
            raise ValueError(f"{method} {chan}: wrong number of saved scores")
        if not np.array_equal(s["mask"], rows.mask):
            raise ValueError(f"{method} {chan}: saved with a different feature mask")
        out[chan] = (s["val_scores"], s["test_scores"])
    return out


def random_detector_scores(inp: Inputs, seed: int) -> Scores:
    """The random detector's scores for one seed: one generator, channels in config order."""
    rng = np.random.default_rng(seed)
    return {c: random_scores(rng, len(inp.rows[c].val), len(inp.rows[c].test)) for c in inp.channels}


# ---------------------------------------------------------------- detection and scoring


def detect(cfg: dict, threshold: str, val: np.ndarray, test: np.ndarray, first_row: int,
           sensor: np.ndarray | None) -> tuple[list[Range], dict]:
    """(predicted ranges, notes for the per-channel file). The scores run to the end of the file.

    The notes hold the threshold value for the static method. The dynamic one has a threshold
    per window, so its notes say what pruning did instead."""
    if threshold == "static":
        value, ranges = static_detect(cfg, val, test, first_row)
        return ranges, {"threshold_value": value}
    if threshold == "dynamic":
        d = dynamic_ranges(test, dynamic_settings(cfg), first_row=first_row, n_rows=first_row + len(test),
                           sensor=sensor)
        return d.ranges, dict(zip(PRUNING_FIELDS, (d.crossed, d.kept, d.largest_step)))
    raise ValueError(f"threshold must be one of {THRESHOLDS}, got {threshold!r}")


def score_detector(cfg: dict, inp: Inputs, method: str, name: str, ranges: dict[str, list[Range]],
                   seed: int | str = "", notes: dict[str, dict] | None = None) -> tuple[dict, list[dict]]:
    """One row of the results table (with its chance test) and one row per channel."""
    events, row_counts, per_channel = [], {}, []
    for chan in inp.channels:
        ev, rw = score_ranges(inp.labels[chan], ranges[chan], inp.window)
        events.append(ev)
        row_counts[chan] = rw
        row = per_channel_row(method, seed, inp.rows[chan], "", "", ranges[chan], ev, rw)
        per_channel.append({**row, "threshold": name, **dict.fromkeys(PRUNING_FIELDS, ""),
                            **(notes[chan] if notes else {})})
    chance = shift_test(
        {c: (inp.labels[c].events, ranges[c], inp.labels[c].num_values) for c in inp.channels},
        inp.window, cfg["chance_test"]["n_shifts"], cfg["chance_test"]["seed"],
    )
    summary = summary_row(method, name, events, row_counts)
    if not _same_value(chance.row_f1, summary["row_f1"]):
        raise AssertionError(f"{method}: the chance test and the row scores disagree on row F1")
    summary |= {"chance_row_f1": chance.chance_row_f1, "chance_percentile": chance.percentile}
    return summary, per_channel


@dataclass(frozen=True)
class Alarms:
    """One detector's predicted ranges on every channel, before any label is looked at."""

    method: str
    name: str  # the threshold as shown in the tables
    seed: int | str  # random detector only, else ""
    ranges: dict[str, list[Range]]
    notes: dict[str, dict]


def find_alarms(cfg: dict, inp: Inputs, method: str, threshold: str, scores: Scores, *, seed: int | str = "",
                sensor_check: bool | None = None, name: str | None = None) -> Alarms:
    """Threshold one set of scores on every channel. sensor_check: None = as in the config."""
    if sensor_check is None:
        sensor_check = method in cfg["threshold"]["dynamic"]["sensor_check"]
    ranges, notes = {}, {}
    for chan in inp.channels:
        sensor = inp.sensor(chan) if sensor_check else None
        ranges[chan], notes[chan] = detect(cfg, threshold, *scores[chan], inp.window, sensor)
    return Alarms(method, name or threshold, seed, ranges, notes)


def score_alarms(cfg: dict, inp: Inputs, alarms: Alarms) -> tuple[dict, list[dict]]:
    """Score the alarms on the channels of `inp`, which may be fewer than the alarms cover."""
    return score_detector(cfg, inp, alarms.method, alarms.name, alarms.ranges, alarms.seed, alarms.notes)


def run_detector(cfg: dict, inp: Inputs, method: str, threshold: str, scores: Scores, *, seed: int | str = "",
                 sensor_check: bool | None = None, name: str | None = None) -> tuple[dict, list[dict]]:
    """Threshold one set of scores and score the ranges."""
    return score_alarms(cfg, inp, find_alarms(cfg, inp, method, threshold, scores, seed=seed,
                                              sensor_check=sensor_check, name=name))


def check_static_is_unchanged(summary: list[dict], phase5: list[dict]) -> None:
    """The static rows must equal the Phase 5 table, or the saved scores are not the same ones."""
    for row in (r for r in summary if r["threshold"] == "static"):
        old = [o for o in phase5 if (o["method"], o["stat"]) == (row["method"], row["stat"])]
        if len(old) != 1:
            raise ValueError(f"no single Phase 5 row for {row['method']} {row['stat']}")
        bad = [f for f in [*NUMERIC_FIELDS, "flooded_channels"] if not _same_value(row[f], old[0][f])]
        if bad:
            raise ValueError(f"{row['method']} {row['stat']}: static results differ from Phase 5 in {bad}")


def all_alarms(cfg: dict, inp: Inputs, scores: dict[str, Scores]) -> list[Alarms]:
    """Both thresholds on every detector, in table order. A method without scores is left out.

    The detectors of the config's sensor_check list are run a second time without it."""
    out = []
    for method in TABLE_METHODS:
        if method != "random" and method not in scores:
            continue
        for threshold in THRESHOLDS:
            if method == "random":
                out += [find_alarms(cfg, inp, method, threshold, random_detector_scores(inp, seed), seed=seed)
                        for seed in cfg["random_detector"]["seeds"]]
            else:
                out.append(find_alarms(cfg, inp, method, threshold, scores[method]))
        if method in cfg["threshold"]["dynamic"]["sensor_check"]:
            out.append(find_alarms(cfg, inp, method, "dynamic", scores[method], sensor_check=False, name=NO_CHECK))
    return out


def score_all(cfg: dict, inp: Inputs, alarms: list[Alarms]) -> tuple[list[dict], list[dict], list[dict]]:
    """(table rows, rows per channel, rows without the sensor check) on the channels of `inp`.

    The seeds of the random detector become one mean row and one std row. All rows without the
    sensor check are returned, and the SHOWN_WITHOUT_CHECK ones are in the table too."""
    summary, per_channel, unchecked = [], [], []
    for (method, name), group in groupby(alarms, key=lambda a: (a.method, a.name)):
        rows, flooded = [], Counter()
        for one in group:
            row, chans = score_alarms(cfg, inp, one)
            rows.append(row)
            per_channel.extend(chans)
            flooded.update(r["chan"] for r in chans if r["flooded"])
        if method == "random":
            summary.extend(mean_and_std(method, name, rows, flooded, CHANCE_FIELDS))
            continue
        (row,) = rows
        if name == NO_CHECK:
            unchecked.append(row)
        if name != NO_CHECK or method in SHOWN_WITHOUT_CHECK:
            summary.append(row)
    return summary, per_channel, unchecked


def build_rows(cfg: dict, inp: Inputs, scores: dict[str, Scores]) -> tuple[list[dict], list[dict], list[dict]]:
    """Both thresholds on every detector, found and scored on the same channels."""
    return score_all(cfg, inp, all_alarms(cfg, inp, scores))


def build_report(cfg: dict) -> dict:
    inp = load_inputs(cfg)
    scores = {m: saved_scores(cfg, inp, m) for m in SAVED_METHODS}
    summary, per_channel, unchecked = build_rows(cfg, inp, scores)
    nasa = reference_predictions(cfg["paths"]["nasa_results"], inp.labels)
    row, chans = score_detector(cfg, inp, "nasa_reference", "telemanom dynamic (published)", nasa)
    summary.append(row)
    per_channel.extend(chans)
    check_static_is_unchanged(summary, read_rows(Path(cfg["outputs"]["results_dir"]) / "phase5_starters_summary.csv"))
    return {"inputs": inp, "scores": scores, "summary": summary, "per_channel": per_channel, "unchecked": unchecked}


def per_channel_table(per_channel: list[dict], channels: list[str]) -> str:
    """Event TP/FP/FN and rows under alarm for each channel, detectors with one run only."""
    lines = ["| Method | Threshold | " + " | ".join(channels) + " |", "|---|---|" + "---|" * len(channels)]
    keys = dict.fromkeys((r["method"], r["threshold"]) for r in per_channel if r["method"] != "random")
    for method, threshold in keys:
        cells = []
        for chan in channels:
            (r,) = [x for x in per_channel if (x["method"], x["threshold"], x["chan"]) == (method, threshold, chan)]
            cells.append(f"{r['tp']}/{r['fp']}/{r['fn']}, {r['alarm_pct']:.2f}%")
        lines.append(f"| {METHOD_NAMES[method]} | {threshold} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pruning_table(per_channel: list[dict]) -> str:
    """What pruning did to each detector's dynamic alarms, summed over channels (and seeds)."""
    lines = ["| Method | Windows with a range over the threshold | Still there after pruning | Largest peak step |",
             "|---|---|---|---|"]
    for method in TABLE_METHODS:
        rows = [r for r in per_channel if (r["method"], r["threshold"]) == (method, "dynamic")]
        crossed, kept = (sum(r[f] for r in rows) for f in PRUNING_FIELDS[:2])
        step = float(np.fmax.reduce([r["largest_peak_step"] for r in rows]))
        name = METHOD_NAMES[method] + (" (all 20 seeds together)" if method == "random" else "")
        largest = "n/a" if math.isnan(step) else f"{100 * step:.1f}%"  # nan: no window crossed its threshold
        lines.append(f"| {name} | {crossed} | {kept} | {largest} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- figures


def plot_thresholds(cfg: dict, inp: Inputs, scores: dict[str, Scores], chan: str, path: Path) -> None:
    """One row per detector. Left: raw score and static threshold. Right: smoothed score and
    dynamic threshold. Each threshold is drawn on the score it is compared with."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    s = dynamic_settings(cfg)
    n_rows = inp.labels[chan].num_values
    x = np.arange(inp.window, n_rows)
    fig, axes = plt.subplots(len(SAVED_METHODS), 2, figsize=(14, 2.25 * len(SAVED_METHODS) + 0.9), sharex=True)
    for i, method in enumerate(SAVED_METHODS):
        val, test = scores[method][chan]
        value, static = static_detect(cfg, val, test, inp.window)
        sensor = inp.sensor(chan) if method in cfg["threshold"]["dynamic"]["sensor_check"] else None
        dyn = dynamic_ranges(test, s, first_row=inp.window, n_rows=n_rows, sensor=sensor)
        dash = {"color": INK_2, "linewidth": 1.5, "linestyle": (0, (6, 4))}
        panels = (
            (axes[i][0], test, static, f"raw score, static threshold {value:.3g}"),
            (axes[i][1], dyn.smoothed, dyn.ranges, "smoothed score, dynamic threshold"),
        )
        for col, (ax, line, ranges, text) in enumerate(panels):
            for ev in inp.labels[chan].events:
                ax.axvspan(ev.start, ev.end, color=LABEL_BAND, linewidth=0, zorder=0)
            _style_axes(ax)
            ax.plot(x, line, color=BLUE, linewidth=0.9)
            low, top = float(line.min()), float(line.max())
            if col == 0:
                top = max(top, value)
                ax.axhline(value, **dash)
            else:
                # A window with no useful threshold sits at mean +- 12 std. Lines far outside the
                # range of the score are left out, or they would flatten it.
                room = 0.5 * (top - low)
                upper = np.where(dyn.upper <= top + room, dyn.upper, np.nan)
                lower = np.where(dyn.lower >= low - room, dyn.lower, np.nan)
                for limit in (upper, lower):
                    ax.plot(x, limit, drawstyle="steps-mid", **dash)
                top = float(np.nanmax(np.append(upper, top)))
                low = float(np.nanmin(np.append(lower, low)))
            height = (top - low) or 1.0
            # The outline keeps an alarm of one row visible at this scale.
            ax.broken_barh([(start, end + 1 - start) for start, end in ranges], (top + 0.11 * height, 0.07 * height),
                           facecolor=ORANGE, edgecolor=ORANGE, linewidth=0.8)
            ax.set_ylim(low - 0.05 * height, top + 0.24 * height)
            ax.set_xlim(inp.window, n_rows - 1)
            ax.set_title(f"{METHOD_NAMES[method]}: {text}, {len(ranges)} alarm range{'s' * (len(ranges) != 1)}",
                         fontsize=8.5, color=INK, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("raw test row", fontsize=8, color=INK_2)
    handles = [
        Line2D([], [], color=BLUE, linewidth=2, label="score"),
        Line2D([], [], color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)),
               label="threshold (dynamic: an upper and a lower line, not drawn where far from the score)"),
        Line2D([], [], color=ORANGE, linewidth=5, label="alarm ranges"),
        Patch(color=LABEL_BAND, label="labelled anomaly (used for scoring only)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle(f"{chan}: the same scores with the static and the dynamic threshold", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def cmd_report(cfg: dict) -> None:
    rep = build_report(cfg)
    inp = rep["inputs"]
    results_dir = Path(cfg["outputs"]["results_dir"])
    write_csv(results_dir / "phase6_starters_summary.csv", PHASE6_SUMMARY_FIELDS, rep["summary"])
    write_csv(results_dir / "phase6_starters_per_channel.csv", PHASE6_PER_CHANNEL_FIELDS, rep["per_channel"])
    write_csv(results_dir / "phase6_sensor_check.csv", PHASE6_SUMMARY_FIELDS, rep["unchecked"])
    table = markdown_table(rep["summary"], CHANCE_COLUMNS)
    by_channel = per_channel_table(rep["per_channel"], inp.channels)
    hidden = [r for r in rep["unchecked"] if r["method"] not in SHOWN_WITHOUT_CHECK]
    other = markdown_table(hidden, CHANCE_COLUMNS)
    pruning = pruning_table(rep["per_channel"])
    prune = cfg["threshold"]["dynamic"]["telemanom"]["prune"]
    n_shifts = cfg["chance_test"]["n_shifts"]
    (results_dir / "phase6_starters_table.md").write_text(
        "# Phase 6 results: five starter channels, static and dynamic threshold\n\n"
        f"Channels: {', '.join(inp.channels)} ({sum(len(inp.labels[c].events) for c in inp.channels)} labelled "
        f"events). Scored rows: W = {inp.window} to the end of each test file.\n"
        "Written by `python -m src.compare report`; every number comes from `phase6_starters_summary.csv`, "
        "`phase6_starters_per_channel.csv` and `phase6_sensor_check.csv`. The scores are the saved ones of "
        "Phases 4 and 5, and the static rows equal the Phase 5 table.\n\n"
        f"Chance test: the alarms of each row are slid along every channel by {n_shifts} random offsets. "
        "\"Row F1 by chance\" is the mean row F1 of the moved alarms. \"Chance percentile\" is the percentage "
        "of moves that score below the real row F1: about 50 means no better than luck.\n\n"
        f"{table}\n\n"
        "\"Dynamic\" uses telemanom's sensor check for every score in sensor units: "
        f"{', '.join(METHOD_NAMES[m] for m in cfg['threshold']['dynamic']['sensor_check'])}. It ignores errors that "
        "are small compared with the sensor's own spread. Last value did not have it in the first version of this "
        "table. It was added after those results were seen, so the LSTM and last value are also shown without it.\n\n"
        "Per channel, event TP/FP/FN and rows under alarm:\n\n"
        f"{by_channel}\n\n"
        "## What pruning removes\n\n"
        f"A range survives only if its peak is at least {100 * prune:.0f}% above the next one, measured relative to "
        "the peak itself. The last column is the largest gap between a window's highest alarm and its highest "
        "non-alarm score.\n\n"
        f"{pruning}\n\n"
        "## The remaining detector without the sensor check\n\n"
        "`phase6_sensor_check.csv` holds all three detectors without it. Two of them are in the table above. "
        "The third one:\n\n"
        f"{other}\n\n"
        "Figures: " + ", ".join(f"`figures/phase6_{c}.png`" for c in FIGURE_CHANNELS) + ".\n",
        encoding="utf-8",
        newline="\n",
    )
    for chan in FIGURE_CHANNELS:
        plot_thresholds(cfg, inp, rep["scores"], chan, Path(cfg["outputs"]["figures_dir"]) / f"phase6_{chan}.png")
    print(table, by_channel, pruning, other, sep="\n\n")
    print(f"\nWrote phase6_starters_summary.csv, phase6_starters_per_channel.csv, phase6_sensor_check.csv and "
          f"phase6_starters_table.md in {results_dir}, and figures in {cfg['outputs']['figures_dir']}")


# ---------------------------------------------------------------- check against NASA's own run


def _text(ranges: list[Range]) -> str:
    return " ".join(f"{a}-{b}" for a, b in sorted(ranges)) or "none"


def _triple(counts: Counts) -> tuple[int, int, int]:
    return counts.tp, counts.fp, counts.fn


def check_nasa_run(cfg: dict) -> tuple[list[dict], list[dict]]:
    """Feed NASA's own predictions through our port. Returns (one row per label row, totals).

    Two references: the ranges NASA published on GitHub, and the log of the run in May 2018.
    NASA skips the start averaging for C-2 by name, and so does this check."""
    s = dynamic_settings(cfg)
    if s.history != NASA_WINDOW:
        raise ValueError(f"NASA's run used a window of {NASA_WINDOW} rows, the config says {s.history}")
    if s.forecast_steps != NASA_STEPS:
        raise ValueError(f"NASA's run forecast {NASA_STEPS} steps, the config says {s.forecast_steps}")
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    published = load_reference_rows(cfg["paths"]["nasa_results"])
    log, log_totals = parse_run_log(Path(cfg["paths"]["nasa_run"]) / "params.log")
    if [c for c, _ in log] != [r.chan for r in published]:
        raise ValueError("the log and the published results list different channels")

    found: dict[str, dict[str, list[Range]]] = {}
    smoothed_diff = {}
    for chan, info in labels.items():
        raw = np.load(Path(cfg["paths"]["data_dir"]) / "test" / f"{chan}.npy", mmap_mode="r")[:, 0]
        run = load_nasa_run(cfg["paths"]["nasa_run"], chan, np.array(raw, dtype=np.float64))
        usual = {"first_row": NASA_WINDOW, "n_rows": info.num_values, "sensor": run.targets,
                 "average_start": chan != "C-2"}
        port = dynamic_ranges(run.errors, s, **usual)
        smoothed_diff[chan] = float(np.abs(port.smoothed - run.smoothed).max())
        found[chan] = {
            "port": port.ranges,
            "bug": dynamic_ranges(run.errors, s, **usual, offset_bug_2018=True).ranges,
            "c2_averaged": dynamic_ranges(run.errors, s, **(usual | {"average_start": True})).ranges,
            "one_step": dynamic_ranges(run.errors, s, **(usual | {"sensor": run.targets[:, 0]})).ranges,
        }

    names = {
        "port": "our port, telemanom's current rules",
        "bug": "our port with the 2018 pruning bug",
        "c2_averaged": "our port without telemanom's exception for C-2",
        "one_step": "our port, sensor check on 1 target per row instead of 10",
    }
    rows, counts = [], {case: [] for case in names}
    for ref, (_, logged) in zip(published, log, strict=True):
        n_rows = labels[ref.chan].num_values
        c = {case: count_channel(ref.events, found[ref.chan][case], n_rows, chan=ref.chan) for case in names}
        for case in names:
            counts[case].append(c[case])
        rows.append({
            "chan": ref.chan,
            "n_scores": ref.num_scored,
            "max_smoothed_difference": smoothed_diff[ref.chan],
            "published_ranges": _text(list(ref.predicted)),
            "port_ranges": _text(found[ref.chan]["port"]),
            "same_as_published": sorted(ref.predicted) == found[ref.chan]["port"],
            "log_2018_tp_fp_fn": "/".join(map(str, logged)),
            "port_tp_fp_fn": "/".join(map(str, _triple(c["port"]))),
            "port_same_as_log": _triple(c["port"]) == logged,
            "port_2018_bug_ranges": _text(found[ref.chan]["bug"]),
            "port_2018_bug_tp_fp_fn": "/".join(map(str, _triple(c["bug"]))),
            "port_2018_bug_same_as_log": _triple(c["bug"]) == logged,
        })
    published_totals = tuple(sum(r.nasa_counts[k] for r in published) for k in range(3))
    sources = [("NASA's published ranges (GitHub CSV)", published_totals),
               ("NASA's log of the 2018 run (params.log)", log_totals)]
    sources += [(names[case], _triple(sum_counts(counts[case]))) for case in names]
    return rows, [{"source": name, "tp": t[0], "fp": t[1], "fn": t[2]} for name, t in sources]


def cmd_nasa(cfg: dict) -> None:
    rows, totals = check_nasa_run(cfg)
    results_dir = Path(cfg["outputs"]["results_dir"])
    write_rows(results_dir / "phase6_nasa_check.csv", rows)
    write_rows(results_dir / "phase6_nasa_check_totals.csv", totals)
    print(f"Label rows: {len(rows)}")
    print(f"Largest difference from NASA's smoothed errors: {max(r['max_smoothed_difference'] for r in rows)}")
    print(f"Range lists identical to the published ones: {sum(r['same_as_published'] for r in rows)}")
    for t in totals:
        print(f"  TP {t['tp']:3} FP {t['fp']:3} FN {t['fn']:3}  {t['source']}")
    for r in rows:
        if not r["same_as_published"]:
            print(f"  {r['chan']}: published {r['published_ranges']}, port {r['port_ranges']}")
    print("Counts that differ from the 2018 log (TP/FP/FN):")
    for r in rows:
        if not r["port_same_as_log"]:
            print(f"  {r['chan']:5} log {r['log_2018_tp_fp_fn']}, port {r['port_tp_fp_fn']}, "
                  f"port with the 2018 bug {r['port_2018_bug_tp_fp_fn']}")
    print(f"With the 2018 bug, label rows that still differ: {sum(not r['port_2018_bug_same_as_log'] for r in rows)}")
    print(f"Wrote phase6_nasa_check.csv and phase6_nasa_check_totals.csv in {results_dir}")


# ---------------------------------------------------------------- how far ahead does it look?


def measure_look_ahead(scores: np.ndarray, sensor: np.ndarray | None, window: int, s: DynamicSettings) -> int:
    """Check by experiment which scores each error window uses. Returns the number of windows.

    The scores start at raw row `window` and run to the end of the test file.

    For every window, two changes to the input:
    - everything after the window's last row is replaced. The thresholds and alarms up to
      that row must stay exactly the same, so no later row is used;
    - only the window's last score is raised. The threshold of the rows the window decides
      about must change, so the last row is used.
    Together they show that a row looks ahead exactly to the end of its window."""
    n = len(scores)
    place = {"first_row": window, "n_rows": window + n}
    base = dynamic_ranges(scores, s, **place, sensor=sensor)

    def alarms(result) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        for start, end in result.ranges:
            mask[start - window : end - window + 1] = True
        return mask

    layout = window_layout(n, window + n, s)
    for start, stop, first_new in layout:
        if stop < n:
            later, later_sensor = scores.copy(), None if sensor is None else sensor.copy()
            later[stop:] = scores.max() * 3 + 1 - scores[stop:]
            if later_sensor is not None:
                later_sensor[stop:] = -5 * later_sensor[stop:] + 3
            out = dynamic_ranges(later, s, **place, sensor=later_sensor)
            same = (np.array_equal(out.upper[:stop], base.upper[:stop], equal_nan=True)
                    and np.array_equal(out.lower[:stop], base.lower[:stop], equal_nan=True)
                    and np.array_equal(alarms(out)[:stop], alarms(base)[:stop]))
            if not same:
                raise AssertionError(f"rows before {stop} changed when only later rows were changed")
        last = scores.copy()
        last[stop - 1] += scores.max() + 1
        out = dynamic_ranges(last, s, **place, sensor=sensor)
        if (out.upper[first_new:stop] == base.upper[first_new:stop]).any():
            raise AssertionError(f"the threshold of window {start}..{stop - 1} ignores its last row")
    return len(layout)


def first_score_that_can_alarm(layout: list[tuple[int, int, int]], s: DynamicSettings) -> int:
    """The first score that can ever be part of an alarm, whatever the scores are.

    Skipped scores cannot. In files where none are skipped there is a second limit: the first
    `history` smoothed scores are all replaced by one average. A group of k equal values among n
    is at most sqrt((n - k) / k) standard deviations from the mean, whatever the others are. When
    that is below z_min, so n < k (1 + z_min^2), the group can never cross a threshold. The
    earliest alarm is then the buffer in front of the first score after it."""
    _, stop, skipped = layout[0]
    if skipped >= s.history or stop >= s.history * (1 + s.z_min**2):
        return skipped
    return max(skipped, s.history - s.error_buffer)


def look_ahead_row(info: ChannelLabels, window: int, s: DynamicSettings) -> dict:
    """How far ahead each decided row looks in one channel, from the window layout."""
    n = info.num_values - window
    layout = window_layout(n, info.num_values, s)
    first, later = layout[0], layout[1:]
    decided = np.zeros(n, dtype=bool)
    for _, stop, first_new in layout:
        decided[first_new:stop] = True
    skipped = first[2]
    can_alarm = decided.copy()
    can_alarm[: first_score_that_can_alarm(layout, s)] = False
    silent = sum(not can_alarm[ev.start - window : ev.end - window + 1].any() for ev in info.events)
    return {
        "chan": info.chan,
        "n_scores": n,
        "windows": len(layout),
        "rows_never_decided_at_start": skipped,
        "rows_never_decided_near_end": int((~decided[skipped:]).sum()),
        "first_raw_row_that_can_alarm": window + int(np.flatnonzero(can_alarm)[0]),
        "first_window_rows_decided": first[1] - skipped,
        "first_window_max_rows_ahead": first[1] - 1 - skipped,
        "later_rows_decided": sum(stop - first_new for _, stop, first_new in later),
        "later_max_rows_ahead": max((stop - 1 - first_new for _, stop, first_new in later), default=""),
        "later_mean_rows_ahead": (s.batch_size - 1) / 2 if later else "",
        "events_it_can_never_find": silent,
    }


def cmd_lookahead(cfg: dict) -> None:
    """Look-ahead of every labelled channel, confirmed on the starters with the LSTM's scores."""
    s = dynamic_settings(cfg)
    inp = load_inputs(cfg)
    scores = saved_scores(cfg, inp, "lstm")
    rows = []
    for chan, info in inp.labels.items():
        checked = measure_look_ahead(scores[chan][1], inp.sensor(chan), inp.window, s) if chan in inp.channels else 0
        rows.append({**look_ahead_row(info, inp.window, s), "windows_confirmed_by_changing_rows": checked})
        if checked:
            print(", ".join(f"{k} {v}" for k, v in rows[-1].items()))
    one = [r for r in rows if r["windows"] == 1]
    print(f"{len(rows)} channels, {len(one)} with a single window over the whole file")
    print(f"Furthest look-ahead inside a first window: {max(r['first_window_max_rows_ahead'] for r in rows)} rows")
    print(f"Furthest look-ahead after it: {max(r['later_max_rows_ahead'] for r in rows if r['windows'] > 1)} rows")
    print("Events it can never find: "
          + (", ".join(f"{r['chan']} ({r['events_it_can_never_find']})" for r in rows if r["events_it_can_never_find"])
             or "none"))
    path = Path(cfg["outputs"]["results_dir"]) / "phase6_lookahead.csv"
    write_rows(path, rows)
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Static and dynamic thresholds on every model.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("nasa", help="check the port of telemanom's threshold against NASA's own run")
    sub.add_parser("lookahead", help="measure how many later rows the dynamic threshold uses")
    sub.add_parser("report", help="results table, chance test and figures")
    args = parser.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    {"nasa": cmd_nasa, "lookahead": cmd_lookahead, "report": cmd_report}[args.command](cfg)


if __name__ == "__main__":
    main()
