"""Dashboard: the saved results of the run on every channel, and a replay of eight channels.

    streamlit run app.py

It trains nothing and scores nothing. It works in a fresh clone, because it reads only committed files:
- results/phase7_*.csv         the results tables and the numbers of the failure cases
- results/replay/*.npz         scores, thresholds and alarms of eight channels (src/export_replay.py)
- docs/phase_7.md and results/figures/phase7_failure_cases.png   text and figure of the failure cases
A missing file is an error on the page. Nothing is ever filled in for it.

The replay shows only what a monitor could know at the chosen row. Every alarm row in results/replay/
comes with the row at which it is known to be an alarm, and it stays hidden until then. The labels are
the exception: they are drawn from the start, and no detector ever sees them.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPO_URL = "https://github.com/harshtuned/AstraSentinel"
PAPER_URL = "https://arxiv.org/abs/1802.04431"
TELEMANOM_URL = "https://github.com/khundman/telemanom"
ADJUSTMENT_URL = "https://arxiv.org/abs/2109.05257"

METHOD_NAMES = {  # the same names as in the results tables of the repo
    "isolation_forest": "Isolation Forest",
    "pca": "PCA",
    "lstm": "LSTM forecaster",
    "cnn": "1D-CNN autoencoder",
    "last_value": "Last value (sanity)",
    "random": "Random scores",
    "nasa_reference": "NASA telemanom (published)",
}
REPLAY_METHODS = ("isolation_forest", "pca", "lstm", "cnn", "last_value")
THRESHOLD_NAMES = {"dynamic": "Dynamic", "static": "Static"}
GROUPS = {  # value of the `group` column: heading
    "all": "All {} labelled channels",
    "without_other_scaling": "The {} channels whose test sensor spans [-1, 1]",
}
# Results table: field, heading, digits (None: a count), explanation. The first one is pinned beside
# the detector's name, so an event-level score is never on screen without the rows under alarm.
COLUMNS = [
    ("alarm_pct", "Rows under alarm", 3, "Share of all scored rows that are inside an alarm."),
    ("tp", "TP", None, "Labelled events that at least one alarm overlaps."),
    ("fp", "FP", None, "Alarms that overlap no labelled event."),
    ("fn", "FN", None, "Labelled events that no alarm overlaps."),
    ("precision", "Precision", 3, "Event level: TP / (TP + FP)."),
    ("recall", "Recall", 3, "Event level: TP / (TP + FN)."),
    ("f1", "F1", 3, "Event level, from the counts summed over all channels."),
    ("f0_5", "F0.5", 3, "Event level. Precision counts more than recall."),
    ("recall_point", "Recall point", 3, "Recall on events labelled as point anomalies."),
    ("recall_contextual", "Recall contextual", 3, "Recall on events labelled as contextual anomalies."),
    ("row_precision", "Row precision", 3, "Share of the rows under alarm that are labelled anomalous."),
    ("row_recall", "Row recall", 3, "Share of the labelled rows that are under alarm."),
    ("row_f1", "Row F1", 3, "Every row counts once. No point adjustment."),
    ("chance_row_f1", "Row F1 by chance", 3, "Mean row F1 when the same alarms are moved to random places."),
    ("chance_percentile", "Chance percentile", 1,
     "Percent of those random moves with a lower row F1. About half means luck. n/a: no alarms to move."),
]

# The colours of the plots in results/figures.
BLUE, ORANGE, INK, INK_2, GRID, LABEL_BAND = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#d9d9d9"
DASH = {"color": INK_2, "linewidth": 1.5, "linestyle": (0, (6, 4))}
NOT_SCORED = {"facecolor": "white", "edgecolor": LABEL_BAND, "hatch": "////", "linewidth": 0}


# ---------------------------------------------------------------- reading files


def read_table(name: str) -> list[dict[str, str]]:
    """A results CSV as text, exactly as written."""
    with (RESULTS / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_pack(chan: str) -> dict[str, np.ndarray]:
    """One channel's replay file. The keys are explained in src/export_replay.py."""
    with np.load(RESULTS / "replay" / f"{chan}.npz") as z:
        return {key: z[key] for key in z.files}


def one_row(rows: list[dict[str, str]], **keys: str) -> dict[str, str]:
    found = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    if len(found) != 1:
        raise ValueError(f"expected one row for {keys}, found {len(found)}")
    return found[0]


def failure_text() -> tuple[str, str]:
    """The section about the failure cases in docs/phase_7.md: (text before its figure, text after it)."""
    text = (ROOT / "docs" / "phase_7.md").read_text(encoding="utf-8")
    _, found, rest = text.partition("\n## Three failure cases\n")
    section = rest.split("\n## ")[0]
    lines = section.splitlines()
    figures = [i for i, line in enumerate(lines) if line.startswith("![")]
    if not found or len(figures) != 1:
        raise ValueError("docs/phase_7.md must have one section 'Three failure cases' with one figure")
    return "\n".join(lines[: figures[0]]).strip(), "\n".join(lines[figures[0] + 1 :]).strip()


# ---------------------------------------------------------------- results tab


def number(text: str, digits: int | None) -> str:
    """A CSV number, rounded for display. nan means "not defined", for example precision without alarms."""
    value = float(text)
    if math.isnan(value):
        return "n/a"
    return text if digits is None else f"{value:.{digits}f}"


def results_table(summary: list[dict[str, str]], group: str, threshold: str) -> pd.DataFrame:
    """The rows of one channel group: one threshold, plus NASA's published result.

    The random detector has a mean row and a std row in the file. They become one row, mean ± std."""
    rows = [r for r in summary if r["group"] == group
            and (r["threshold"].split(",")[0] == threshold or r["method"] == "nasa_reference")]
    out = []
    for r in rows:
        if r["stat"].startswith("std"):
            continue
        line = {"Detector": METHOD_NAMES[r["method"]], "Threshold": r["threshold"]}
        if r["stat"] == "value":
            line |= {name: number(r[field], digits) for field, name, digits, _ in COLUMNS}
        else:
            std = one_row(rows, method=r["method"], threshold=r["threshold"], stat=r["stat"].replace("mean", "std"))
            line["Detector"] += " (mean ± std)"
            for field, name, digits, _ in COLUMNS:
                digits = 1 if digits is None else digits  # the mean of a count is not a whole number
                line[name] = f"{number(r[field], digits)} ± {number(std[field], digits)}"
        line["Rows under alarm"] += " %"
        line["Flooded channels"] = r["flooded_channels"]
        out.append(line)
    return pd.DataFrame(out)


def show_results(summary: list[dict[str, str]], per_channel: list[dict[str, str]]) -> None:
    threshold = st.radio("Threshold", list(THRESHOLD_NAMES), format_func=THRESHOLD_NAMES.get, horizontal=True,
                         key="results_threshold")
    st.markdown(
        "Event-level scores can be fooled: one alarm over the whole file finds every event and has no false "
        "alarm. So read them together with the **rows under alarm**, which stay beside the detector's name when "
        "you scroll. *Last value* (“the next value equals this one”) and *random scores* are sanity checks, not "
        "models. NASA's row comes from its own published run with its own threshold, so it is the same for both "
        "choices."
    )
    if threshold == "dynamic":
        st.markdown(
            "The sensor check ignores errors that are tiny compared with the sensor's own spread. It is used for "
            "every detector whose score is in sensor units. The LSTM and last value are shown without it too, so "
            "that this choice cannot favour the LSTM."
        )
    # Widths in pixels: wide enough for the longest threshold name and for "4620.8 ± 232.8".
    config = {"Detector": st.column_config.TextColumn(pinned=True, width=195),
              "Threshold": st.column_config.TextColumn(pinned=True, width=205),
              "Flooded channels": st.column_config.TextColumn(
                  width="large", help="Channels where alarms cover more than half of the normal rows. For the random "
                  "detector: in how many of its runs.")}
    config |= {name: st.column_config.TextColumn(help=text, alignment="right", width=118, pinned=field == "alarm_pct")
               for field, name, _, text in COLUMNS}
    for group, heading in GROUPS.items():
        (channels,) = {r["channels"] for r in summary if r["group"] == group}
        st.subheader(heading.format(channels))
        if group != "all":
            names = ", ".join(other_scaling(per_channel))
            st.markdown(f"Left out, because they were scaled in some other way: {names}.")
        st.dataframe(results_table(summary, group, threshold), hide_index=True, column_config=config)


def other_scaling(per_channel: list[dict[str, str]]) -> list[str]:
    """The channels whose test sensor does not span [-1, 1], in the order of the results file."""
    return list(dict.fromkeys(r["chan"] for r in per_channel if r["test_sensor_spans_minus1_to_1"] == "False"))


# ---------------------------------------------------------------- replay tab


def known(known_at: np.ndarray, cursor: int) -> np.ndarray:
    """True where a value is known once row `cursor` has arrived. -1 means it is never known."""
    return (known_at >= 0) & (known_at <= cursor)


def alarms_at(pack: dict[str, np.ndarray], method: str, threshold: str, cursor: int) -> list[dict[str, int]]:
    """The alarms known at row `cursor`, each one only as far as it is known by then."""
    first = int(pack["window"])
    shown = known(pack[f"{method}_{threshold}_alarm_known_at"], cursor)
    out = []
    for (start, end), at in zip(pack[f"{method}_{threshold}_ranges"], pack[f"{method}_{threshold}_known_at"]):
        if 0 <= at <= cursor:  # -1 means never known, as in known()
            rows = np.flatnonzero(shown[start - first : end - first + 1])
            out.append({"First row": int(start), "Last row known so far": int(start + rows[-1]),
                        "Known at row": int(at), "Delay in rows": int(at - start)})
    return out


def drawn_threshold(pack: dict[str, np.ndarray], method: str, threshold: str, cursor: int) -> list[np.ndarray]:
    """The threshold lines to draw, one value per scored row, nan where there is nothing to draw.

    A dynamic threshold is hidden until it is known. Where it is far outside the range of the score (a
    window without a useful threshold sits 12 standard deviations away) it is left out, or it would
    squeeze the score into a flat line."""
    if threshold == "static":
        return [np.full(len(pack[f"{method}_scores"]), float(pack[f"{method}_static_threshold"]))]
    low, top = pack[f"{method}_smoothed"].min(), pack[f"{method}_smoothed"].max()
    room = 0.5 * (top - low)
    now = known(pack["dynamic_threshold_known_at"], cursor)
    upper, lower = pack[f"{method}_dynamic_threshold"], pack[f"{method}_dynamic_threshold_low"]
    return [np.where(now & (upper <= top + room), upper, np.nan), np.where(now & (lower >= low - room), lower, np.nan)]


def draw_replay(pack: dict[str, np.ndarray], method: str, threshold: str, cursor: int) -> Figure:
    """Top: the sensor up to the cursor, and the labels. Bottom: score, threshold and the alarms known so far.

    The axes cover the whole file from the start, so nothing jumps when the cursor moves."""
    n_rows, first = len(pack["sensor"]), int(pack["window"])
    rows, scored = np.arange(n_rows), np.arange(first, n_rows)
    if threshold == "static":
        score, score_known = pack[f"{method}_scores"], scored <= cursor
    else:
        score, score_known = pack[f"{method}_smoothed"], known(pack["smoothed_known_at"], cursor)
    fig = Figure(figsize=(13, 5.6), facecolor="white")
    top, bottom = fig.subplots(2, 1, sharex=True)

    for ax, line in ((top, pack["sensor"]), (bottom, score)):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_2)
        ax.tick_params(colors=INK_2, labelsize=8)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.axvspan(0, first, zorder=0.5, **NOT_SCORED)
        ax.axvline(cursor, color=INK, linewidth=1)
        low, high = float(line.min()), float(line.max())
        margin = 0.08 * (high - low) or 0.5
        ax.set_ylim(low - margin, high + margin)
    top.set_xlim(0, n_rows - 1)

    for start, end in pack["events"]:
        top.axvspan(start, end + 1, color=LABEL_BAND, linewidth=0.8, zorder=0.4)
    top.plot(rows[: cursor + 1], pack["sensor"][: cursor + 1], color=BLUE, linewidth=0.9)
    top.set_title("Sensor (column 0)", fontsize=9, color=INK, loc="left")

    bottom.plot(scored, np.where(score_known, score, np.nan), color=BLUE, linewidth=0.9)
    for limit in drawn_threshold(pack, method, threshold, cursor):
        bottom.plot(scored, limit, **DASH)
    # Room for every threshold of the file, also the ones that are not known yet.
    ends = np.concatenate([bottom.get_ylim(), *drawn_threshold(pack, method, threshold, n_rows - 1)])
    low, high = np.nanmin(ends), np.nanmax(ends)
    bottom.set_ylim(low - 0.03 * (high - low), high + 0.03 * (high - low))
    alarms = [(a["First row"], a["Last row known so far"] + 1 - a["First row"])
              for a in alarms_at(pack, method, threshold, cursor)]
    # The outline keeps an alarm of one row visible at this scale.
    bottom.broken_barh(alarms, (0, 1), transform=bottom.get_xaxis_transform(), facecolor=ORANGE, edgecolor=ORANGE,
                       linewidth=0.8, alpha=0.35, zorder=0.6)
    kind = "Smoothed score" if threshold == "dynamic" else "Score"
    bottom.set_title(f"{kind}: {METHOD_NAMES[method]}, {threshold} threshold", fontsize=9, color=INK, loc="left")
    bottom.set_xlabel("row of the test file", fontsize=8, color=INK_2)

    fig.legend(handles=[
        Line2D([], [], color=BLUE, linewidth=2, label="sensor (top), score (bottom)"),
        Line2D([], [], label="threshold", **DASH),
        Patch(facecolor=ORANGE, alpha=0.35, label="alarm known so far"),
        Patch(color=LABEL_BAND, label="labelled anomaly (labels, used only for scoring)"),
        Patch(label="not scored", **NOT_SCORED),
        Line2D([], [], color=INK, linewidth=1, label="current row"),
    ], loc="lower center", ncol=6, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def show_replay(per_channel: list[dict[str, str]], cases: dict[str, str]) -> None:
    channels = sorted(p.stem for p in (RESULTS / "replay").glob("*.npz"))
    if not channels:
        raise FileNotFoundError("no replay files in results/replay. Run `python -m src.export_replay`.")
    left, middle, right = st.columns(3)
    chan = left.selectbox("Channel", channels, key="channel",
                          format_func=lambda c: f"{c} (failure case: {cases[c]})" if c in cases else c)
    method = middle.selectbox("Detector", REPLAY_METHODS, index=REPLAY_METHODS.index("lstm"),
                              format_func=METHOD_NAMES.get, key="detector")
    threshold = right.selectbox("Threshold", list(THRESHOLD_NAMES), format_func=THRESHOLD_NAMES.get, key="threshold")
    pack = read_pack(chan)
    last, first = len(pack["sensor"]) - 1, int(pack["window"])
    cursor = st.slider("Current row", 0, last, last, key=f"row_{chan}",
                       help="The plots show what is known once this row has arrived. Arrow keys move it by one row.")
    st.pyplot(draw_replay(pack, method, threshold, cursor))

    alarms = alarms_at(pack, method, threshold, cursor)
    if cursor < first:
        st.markdown(f"**Row {cursor}: not scored yet.** The models need {first} rows of history before the first "
                    "score.")
    elif not alarms:
        st.markdown(f"**Row {cursor}: no alarm known.**")
    else:
        st.markdown(f"**Row {cursor}: {len(alarms)} alarm{'s' * (len(alarms) != 1)} known**")
        st.dataframe(pd.DataFrame(alarms), hide_index=True, width="content")
    if cursor == last:
        r = one_row(per_channel, method=method, threshold=threshold, chan=chan)
        events = int(r["tp"]) + int(r["fn"])
        st.markdown(f"Whole file, scored with the labels: {r['tp']} of {events} event{'s' * (events != 1)} found, "
                    f"{r['fp']} false alarm{'s' * (r['fp'] != '1')}, {number(r['alarm_pct'], 3)} % of rows "
                    "under alarm.")

    if threshold == "dynamic":
        st.caption(
            "The dynamic threshold is worked out in batches, from scores that include the batch itself. So an alarm "
            "is known only when its batch is complete: up to 69 rows late, and much later in the first window. "
            "A live monitor could not have shown it earlier. An alarm over several batches grows as they "
            "arrive. A score over the threshold is not always an alarm: small errors and weak peaks are dropped. "
            "The threshold is not drawn where it is far above the score, or where no alarm can ever be raised."
        )
    else:
        st.caption(
            "The static threshold is fixed before the test file starts, so a row over it is an alarm at once. "
            "Alarms up to 10 rows apart are joined, and the rows between them turn into alarm rows when the later "
            "one arrives."
        )
    if method == "isolation_forest" and one_row(per_channel, method=method, threshold=threshold, chan=chan)[
            "sensor_constant_in_training"] == "True":
        st.info("The sensor never changes in this channel's training file. Isolation Forest cannot split on a "
                "constant column, so here it does not see the sensor at all.")


# ---------------------------------------------------------------- failure cases and about


def show_failures(cases: list[dict[str, str]]) -> None:
    before, after = failure_text()
    st.markdown(before)
    st.image(RESULTS / "figures" / "phase7_failure_cases.png", width="stretch",
             caption="Left: the sensor. Right: the LSTM's score and its threshold. Orange: alarm. Grey: labelled "
             "anomaly.")
    st.markdown(after)
    st.markdown("All three channels are in the Replay tab.")
    with st.expander("Every number used in the text"):
        st.dataframe(pd.DataFrame(cases), hide_index=True)


def show_about(summary: list[dict[str, str]], per_channel: list[dict[str, str]]) -> None:
    nasa = one_row(summary, group="all", method="nasa_reference")
    other = other_scaling(per_channel)
    st.markdown(f"""
### What this is
Models learn what normal spacecraft telemetry looks like from a training file, then flag stretches of a test
file that do not fit. They never see a label. This page only shows saved results: nothing is trained or scored
here. How it works and how to run it again: [README and code on GitHub]({REPO_URL}#readme).

### Data
Telemetry of two NASA spacecraft, the SMAP satellite and the Mars rover Curiosity (MSL), published by NASA JPL
with the [telemanom code]({TELEMANOM_URL}) and the paper [Hundman et al., KDD 2018]({PAPER_URL}).
{nasa["channels"]} labelled channels with {int(nasa["tp"]) + int(nasa["fn"])} labelled events. The dynamic
threshold is a port of telemanom's, and the NASA row in the results comes from its published detections.

### Known problem: the scaling leak
NASA scaled each sensor before the release, and says that it used the minimum and maximum of the **test** file.
So the data already holds a little knowledge about the test file, and nobody can undo that. In
{len(other)} channels the test sensor does not run from -1 to 1, so they must have been scaled in some other
way: {", ".join(other)}. Nothing was rescaled or dropped here. The Results tab shows the table with and without them.

### How it is scored
- **Event level:** a labelled event is found when at least one alarm overlaps it. An alarm that overlaps no event
  is a false alarm.
- **Row level:** every row counts once.
- **No point adjustment.** Some papers count a whole event as found, row by row, when one of its rows is flagged.
  That makes even random scores look excellent ([Kim et al., AAAI 2022]({ADJUSTMENT_URL})). It is not used here,
  so these numbers cannot be compared with papers that use it.

### The replay
An alarm appears only at the row where it is known. The dynamic threshold decides in batches, so its alarms come
late, and the replay shows by how many rows. The labels are drawn only to compare with.
""")


def main() -> None:
    st.set_page_config(page_title="AstraSentinel", layout="wide")
    st.title("AstraSentinel")
    st.markdown("Anomaly detection without labels on NASA spacecraft telemetry (SMAP and MSL). Saved results only.")
    summary, per_channel = read_table("phase7_summary.csv"), read_table("phase7_per_channel.csv")
    cases = read_table("phase7_failure_cases.csv")
    results, replay, failures, about = st.tabs(["Results", "Replay", "Failure cases", "About"])
    with results:
        show_results(summary, per_channel)
    with replay:
        show_replay(per_channel, {r["chan"]: r["case"] for r in cases})
    with failures:
        show_failures(cases)
    with about:
        show_about(summary, per_channel)


if __name__ == "__main__":
    main()
