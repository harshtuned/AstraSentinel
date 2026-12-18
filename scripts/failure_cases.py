"""Pick and measure three failures of the LSTM in the run on every labelled channel.

    python -m scripts.failure_cases

It reads saved scores, the sensor files and the labels. Nothing is trained, and no threshold or
setting depends on it. The labels are used as in scoring: to say which alarms are wrong.

The LSTM is the model studied because it has the best event-level and row-level F1 of the four
models. One failure of each kind is taken by a fixed rule, so that none is picked because it is
easy to explain:
  1. missed event:  the longest labelled event that the dynamic threshold misses
  2. false alarm:   the longest dynamic alarm that touches no labelled event
  3. flood:         the channel where the static threshold puts the most normal rows under alarm
Each channel is used once, in this order. If a channel is already taken, the next one follows.

Writes results/phase7_failure_cases.csv (every number the text uses) and
results/figures/phase7_failure_cases.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.baselines import write_csv
from src.compare import Inputs, find_alarms, load_inputs, saved_scores
from src.dataset import ChannelLabels
from src.evaluate import f_beta
from src.full_run import check_plan, full_channels, full_config
from src.thresholding import DynamicResult, Range, dynamic_ranges, dynamic_settings
from src.train import BLUE, INK, INK_2, LABEL_BAND, ORANGE, _style_axes, load_channel_data
from src.utils import load_config

METHOD = "lstm"
FIELDS = ["case", "chan", "measure", "value", "meaning"]
# To describe the false alarm. They change no alarm and no score.
JUMP = 0.2  # a jump row: the sensor changed by more than this since the row before
FLAT = 0.05  # a flat row: it changed by at most this
JUST_BEFORE = 3  # "just before a jump": the next jump is at most this many rows ahead


def _touch(a: Range, b: Range) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _length(r: Range) -> int:
    return r[1] - r[0] + 1


def normal_rows_under_alarm(labels: ChannelLabels, ranges: list[Range]) -> int:
    """Rows under alarm that are in no labelled event."""
    alarm = np.zeros(labels.num_values, dtype=bool)
    for start, end in ranges:
        alarm[start : end + 1] = True
    for ev in labels.events:
        alarm[ev.start : ev.end + 1] = False
    return int(alarm.sum())


def pick_cases(labels: dict[str, ChannelLabels], dynamic: dict[str, list[Range]],
               static: dict[str, list[Range]]) -> list[tuple[str, str, Range | None]]:
    """(case, channel, range) by the rule in the file header. Of equal ones, the first in the label file wins."""
    missed, false = [], []
    for chan, ranges in dynamic.items():
        events = [(ev.start, ev.end) for ev in labels[chan].events]
        missed += [(_length(e), chan, e) for e in events if not any(_touch(e, r) for r in ranges)]
        false += [(_length(r), chan, r) for r in ranges if not any(_touch(e, r) for e in events)]
    flood = [(normal_rows_under_alarm(labels[c], r), c, None) for c, r in static.items()]
    out: list[tuple[str, str, Range | None]] = []
    for case, found in (("missed event", missed), ("false alarm", false), ("flood", flood)):
        free = [f for f in found if f[0] > 0 and f[1] not in {chan for _, chan, _ in out}]
        if not free:
            raise ValueError(f"no {case} left to pick")
        _, chan, where = max(free, key=lambda f: f[0])  # max keeps the first of equal ones
        out.append((case, chan, where))
    return out


def check_against_report(path: Path, chan: str, threshold: str, labels: ChannelLabels, ranges: list[Range]) -> dict:
    """The report's row for this channel. Raises unless it counts the same alarms."""
    with path.open(newline="", encoding="utf-8") as f:
        row = [r for r in csv.DictReader(f) if (r["method"], r["threshold"], r["chan"]) == (METHOD, threshold, chan)]
    if len(row) != 1:
        raise ValueError(f"{path.name} has {len(row)} rows for {METHOD} {threshold} {chan}")
    here = (len(ranges), normal_rows_under_alarm(labels, ranges))
    if here != (int(row[0]["n_ranges"]), int(row[0]["row_fp"])):
        raise ValueError(f"{chan}: the alarms differ from {path.name}. Run `python -m src.full_run report` first.")
    return row[0]


def errors_around_jumps(sensor: np.ndarray, scores: np.ndarray, limit: float) -> dict[str, np.ndarray]:
    """Where the errors sit relative to the sensor's jumps, as one True/False value per score.

    sensor has one value more than scores: it starts one row earlier, because a change needs the row
    before. A score over `limit` is a big error. Each big error is in exactly one of big_on_jump,
    big_just_before (the next jump is 1 to JUST_BEFORE rows ahead) and big_elsewhere. near_jump are
    all rows on a jump or just before one, whatever their error."""
    if len(sensor) != len(scores) + 1:
        raise ValueError(f"need {len(scores) + 1} sensor values for {len(scores)} scores, got {len(sensor)}")
    change = np.abs(np.diff(sensor))
    jump, big = change > JUMP, scores > limit
    ahead = np.zeros(len(scores), dtype=bool)
    for k in range(1, JUST_BEFORE + 1):
        ahead[:-k] |= jump[k:]
    return {"jump": jump, "near_jump": jump | ahead, "flat": change <= FLAT, "big": big, "big_on_jump": big & jump,
            "big_just_before": big & ahead & ~jump, "big_elsewhere": big & ~ahead & ~jump}


def alarm_without(cfg: dict, inp: Inputs, chan: str, test: np.ndarray, left_out: np.ndarray,
                  where: Range) -> tuple[float, int]:
    """What the alarm becomes if the left-out scores had been ordinary ones (the file's median).

    Returns the highest smoothed score in the range, and how many alarms still touch the range."""
    w = inp.window
    result = dynamic_ranges(np.where(left_out, np.median(test), test), dynamic_settings(cfg), first_row=w,
                            n_rows=inp.labels[chan].num_values, sensor=inp.sensor(chan))
    return float(result.smoothed[where[0] - w : where[1] - w + 1].max()), sum(_touch(r, where) for r in result.ranges)


def measure(cfg: dict, inp: Inputs, scores: dict, case: str, chan: str, where: Range | None,
            result: DynamicResult, report_row: dict) -> list[tuple[str, float | int, str]]:
    """(name, value, meaning) of every number used to explain one case."""
    w = inp.window
    data = load_channel_data(cfg, chan)
    train = data.train[:, 0].astype(np.float64)
    sensor, (val, test) = inp.sensor(chan), scores[chan]
    rows = np.arange(w, w + len(test))
    in_event = np.zeros(len(test), dtype=bool)
    for ev in inp.labels[chan].events:
        in_event |= (rows >= ev.start) & (rows <= ev.end)
    limit = max(np.percentile(val, cfg["threshold"]["static"]["percentile"]), cfg["threshold"]["static"]["floor"])
    out = [
        ("train_rows", len(train), "rows in the training file"),
        ("static_threshold", limit, "99th percentile of the validation scores"),
        ("train_sensor_min", train.min(), "lowest training sensor value"),
        ("train_sensor_max", train.max(), "highest training sensor value"),
    ]
    if case == "missed event":
        inside, before = (rows >= where[0]) & (rows <= where[1]), rows < where[0]
        s = dynamic_settings(cfg)
        out += [
            ("event_start", where[0], "first row of the event"),
            ("event_end", where[1], "last row of the event"),
            ("event_rows", _length(where), "length of the event"),
            ("dynamic_window_rows", s.batch_size * s.window_batches, "rows the dynamic threshold compares with"),
            ("train_sensor_min_distance_from_0", np.abs(train).min(), "smallest |sensor| in training"),
            ("sensor_mean_before", sensor[before].mean(), "mean sensor, scored rows before the event"),
            ("sensor_max_distance_from_0_before", np.abs(sensor[before]).max(), "largest |sensor| before the event"),
            ("sensor_mean_inside", sensor[inside].mean(), "mean sensor inside the event"),
            ("largest_step_inside", np.abs(np.diff(sensor[inside])).max(),
             "largest |sensor[t] - sensor[t-1]| in the event"),
            ("score_mean_before", test[before].mean(), "mean LSTM score, scored rows before the event"),
            ("score_mean_inside", test[inside].mean(), "mean LSTM score inside the event"),
        ]
    elif case == "false alarm":
        here = (rows >= where[0]) & (rows <= where[1])
        over = rows[here & (result.smoothed >= result.upper)]
        peak = int(rows[here][result.smoothed[here].argmax()])
        at = errors_around_jumps(data.test[w - 1 :, 0].astype(np.float64), test, limit)
        out += [
            ("alarm_start", where[0], "first row of the alarm"),
            ("alarm_end", where[1], "last row of the alarm"),
            ("alarm_rows", _length(where), "length of the alarm"),
            ("rows_over_threshold", len(over), "alarm rows whose smoothed score reaches the threshold"),
            ("first_row_over_threshold", int(over[0]), "first of them"),
            ("last_row_over_threshold", int(over[-1]), "last of them"),
            ("rows_below_threshold_between", int(over[-1] - over[0]) + 1 - len(over),
             "rows between the first and the last of them that do not reach the threshold"),
            ("error_buffer", dynamic_settings(cfg).error_buffer,
             "rows telemanom adds on each side of every row over the threshold"),
            ("smoothed_peak", result.smoothed[peak - w], "highest smoothed score in the alarm"),
            ("smoothed_peak_row", peak, "its row"),
            ("dynamic_threshold", result.upper[peak - w], "dynamic threshold at that row"),
            ("score_median", np.median(test), "median LSTM score of the test file"),
            ("jump_rows", int(at["jump"].sum()), f"scored rows where |sensor[t] - sensor[t-1]| > {JUMP}"),
            ("flat_rows", int(at["flat"].sum()), f"scored rows where |sensor[t] - sensor[t-1]| <= {FLAT}"),
            ("score_mean_jump_rows", test[at["jump"]].mean(), "mean LSTM score on the jump rows"),
            ("score_mean_flat_rows", test[at["flat"]].mean(), "mean LSTM score on the flat rows"),
        ]
        for ev in inp.labels[chan].events:
            part = result.smoothed[ev.start - w : ev.end - w + 1]
            out.append((f"smoothed_peak_event_{ev.start}_{ev.end}", part.max(),
                        "highest smoothed score in this labelled event"))
        for where_text, name, inside in (("test file", "big_errors", np.ones(len(test), dtype=bool)),
                                         ("alarm", "big_errors_in_alarm", here)):
            out += [
                (name, int((at["big"] & inside).sum()), f"scores over the static threshold in the {where_text}"),
                (f"{name}_on_jump", int((at["big_on_jump"] & inside).sum()), "of these, on a jump row"),
                (f"{name}_just_before", int((at["big_just_before"] & inside).sum()),
                 f"of these, 1 to {JUST_BEFORE} rows before a jump row and not on one"),
                (f"{name}_elsewhere", int((at["big_elsewhere"] & inside).sum()), "of these, anywhere else"),
            ]
        for name, left_out, text in (
            ("near_jumps", at["near_jump"] & here, f"alarm rows on a jump or up to {JUST_BEFORE} rows before one"),
            ("big_errors", at["big"] & here, "alarm rows over the static threshold"),
        ):
            top, still = alarm_without(cfg, inp, chan, test, left_out, where)
            out += [
                (f"without_{name}_rows", int(left_out.sum()), f"{text}, set to the median score"),
                (f"without_{name}_smoothed_peak", top, "highest smoothed score in the alarm's rows after that"),
                (f"without_{name}_alarms", still, "alarms that still touch these rows after that"),
            ]
    else:
        tp, fp, fn = (int(report_row[k]) for k in ("tp", "fp", "fn"))
        row_tp, row_fp, row_fn = (int(report_row[k]) for k in ("row_tp", "row_fp", "row_fn"))
        jump = rows[sensor > 0]
        out += [
            ("normal_rows_under_alarm", row_fp, "scored rows outside the event under alarm"),
            ("alarm_pct", float(report_row["alarm_pct"]), "percent of scored rows under alarm"),
            ("event_f1", f_beta(tp, fp, fn, 1.0), "event-level F1 of this channel alone"),
            ("row_precision", row_tp / (row_tp + row_fp), "row-level precision of this channel"),
            ("row_f1", f_beta(row_tp, row_fp, row_fn, 1.0), "row-level F1 of this channel"),
            ("sensor_mean_normal", sensor[~in_event].mean(), "mean test sensor outside the event"),
            ("score_mean_normal", test[~in_event].mean(), "mean LSTM score outside the event"),
            ("score_min", test.min(), "lowest LSTM score of the test file"),
            ("score_min_row", int(rows[test.argmin()]), "its row"),
            ("event_rows", int(in_event.sum()), "rows in the labelled event"),
            ("rows_with_sensor_over_0", len(jump), "scored rows where the sensor is above 0"),
            ("first_row_with_sensor_over_0", int(jump[0]), "first of them"),
            ("last_row_with_sensor_over_0", int(jump[-1]), "last of them"),
        ]
    return [(name, value if isinstance(value, int) else float(value), meaning) for name, value, meaning in out]


def plot_cases(inp: Inputs, scores: dict, cases: list, results: dict[str, DynamicResult],
               static: dict[str, list[Range]], limits: dict[str, float], path: Path) -> None:
    """One row per case. Left: the sensor. Right: the score that is compared with the threshold."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(len(cases), 2, figsize=(13, 2.5 * len(cases) + 0.9))
    dash = {"color": INK_2, "linewidth": 1.5, "linestyle": (0, (6, 4))}
    for (left, right), (case, chan, where) in zip(axes, cases):
        rows = np.arange(inp.window, inp.window + len(scores[chan][1]))
        res = results[chan]
        zoom = (where[0] - 150, where[1] + 150) if case == "false alarm" else (rows[0], rows[-1])
        if case == "flood":
            line, ranges, name = scores[chan][1], static[chan], "raw score, static threshold"
            limit = np.full(len(rows), limits[chan])
        else:
            # A window with no useful threshold sits at mean + 12 std, far above every score.
            line, ranges, name = res.smoothed, res.ranges, "smoothed score, dynamic threshold"
            limit = np.where(res.upper <= 1.5 * line.max(), res.upper, np.nan)
        for ax, y in ((left, inp.sensor(chan)), (right, line)):
            _style_axes(ax)
            for ev in inp.labels[chan].events:
                ax.axvspan(ev.start, ev.end, color=LABEL_BAND, linewidth=0, zorder=0)
            ax.plot(rows, y, color=BLUE, linewidth=0.9)
        right.plot(rows, limit, **dash)
        for ax in (left, right):
            low, top = ax.get_ylim()
            ax.broken_barh([(a, b + 1 - a) for a, b in ranges], (top, 0.07 * (top - low)), facecolor=ORANGE, linewidth=0)
            ax.set_ylim(low, top + 0.12 * (top - low))
            ax.set_xlim(rows[0], rows[-1])
        left.set_xlim(*zoom)
        shown = f"sensor, rows {zoom[0]} to {zoom[1]} only" if case == "false alarm" else "sensor"
        left.set_title(f"{chan} ({case}): {shown}", fontsize=9, color=INK, loc="left")
        right.set_title(f"{chan}: LSTM {name}", fontsize=9, color=INK, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("raw test row", fontsize=8, color=INK_2)
    fig.legend(handles=[
        Line2D([], [], color=BLUE, linewidth=2, label="sensor (left), score (right)"),
        Line2D([], [], color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)),
               label="threshold (not drawn where far above the score)"),
        Line2D([], [], color=ORANGE, linewidth=5, label="alarm"),
        Patch(color=LABEL_BAND, label="labelled anomaly"),
    ], loc="lower center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Three failures of the LSTM, picked by rule", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def main() -> None:
    cfg = full_config(load_config())
    channels = full_channels(cfg)
    check_plan(cfg, channels)
    inp = load_inputs(cfg, channels)
    scores = saved_scores(cfg, inp, METHOD)  # raises if a model is missing or outdated
    dynamic = find_alarms(cfg, inp, METHOD, "dynamic", scores).ranges
    static = find_alarms(cfg, inp, METHOD, "static", scores).ranges
    cases = pick_cases(inp.labels, dynamic, static)

    out_dir = Path(cfg["outputs"]["results_dir"])
    rows, results, limits = [], {}, {}
    for case, chan, where in cases:
        threshold, ranges = ("static", static) if case == "flood" else ("dynamic", dynamic)
        report_row = check_against_report(out_dir / "phase7_per_channel.csv", chan, threshold, inp.labels[chan],
                                          ranges[chan])
        n_rows = inp.labels[chan].num_values
        results[chan] = dynamic_ranges(scores[chan][1], dynamic_settings(cfg), first_row=inp.window, n_rows=n_rows,
                                       sensor=inp.sensor(chan))
        if results[chan].ranges != dynamic[chan]:
            raise ValueError(f"{chan}: the dynamic threshold gave two different answers")
        found = measure(cfg, inp, scores, case, chan, where, results[chan], report_row)
        limits[chan] = dict((name, value) for name, value, _ in found)["static_threshold"]
        rows += [dict(zip(FIELDS, (case, chan, *f))) for f in found]
    write_csv(out_dir / "phase7_failure_cases.csv", FIELDS, rows)
    plot_cases(inp, scores, cases, results, static, limits, out_dir / "figures" / "phase7_failure_cases.png")
    for row in rows:
        value = row["value"]
        print(f"{row['case']:13} {row['chan']:5} {row['measure']:36} {value if isinstance(value, int) else format(value, '.4g')}")


if __name__ == "__main__":
    main()
