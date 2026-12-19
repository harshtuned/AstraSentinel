"""Draw the plots of README.md into docs/img/.

    python -m scripts.readme_plots

It reads only committed results: no data, no checkpoints, no saved scores. Nothing is trained or scored.
- results_overview.png   event F1, rows under alarm and row F1 of every detector, side by side
- thresholds_A-4.png     the same LSTM scores with both thresholds, from the dashboard's replay file
- failure_cases.png      a copy of the figure that scripts/failure_cases.py drew
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.baselines import METHOD_NAMES
from src.compare import NO_CHECK
from src.make_readme import EXAMPLE, MODELS, OTHERS, Row, pick
from src.train import BLUE, INK, INK_2, LABEL_BAND, ORANGE, _style_axes, read_rows
from src.utils import REPO_ROOT, load_config

AQUA = "#00b894"  # with BLUE and ORANGE, the palette of the first notebook, checked for colour-blind readers
PANELS = (("f1", "Event F1", "{:.3f}"), ("alarm_pct", "Rows under alarm (%)", "{:.1f}"), ("row_f1", "Row F1", "{:.3f}"))
MAX_BYTES = 300_000  # per image, so the page loads fast


def plot_overview(summary: list[Row], path: Path) -> None:
    """Event F1, rows under alarm and row F1 side by side, for every detector and threshold.

    The LSTM and last value have a third bar, without the sensor check: there the two are closest."""
    rows = [r for r in summary if r["group"] == "all" and not r["stat"].startswith("std")]
    # The outlined bars are the same threshold as the blue ones with one step left out, so they share the colour.
    styles = {"dynamic": {"color": BLUE}, "static": {"color": AQUA},
              NO_CHECK: {"facecolor": "white", "edgecolor": BLUE, "linewidth": 1, "hatch": "////"}}
    methods = (*MODELS, *OTHERS)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(12, 5.4), sharey=True)
    for ax, (field, title, shown) in zip(axes, PANELS):
        _style_axes(ax)
        ax.grid(False)
        for y, method in enumerate(methods):
            if method == "nasa_reference":
                bars = [(pick(rows, method=method), {"color": INK_2})]
            else:
                mine = {r["threshold"]: r for r in rows if r["method"] == method}
                bars = [(mine[t], styles[t]) for t in ("dynamic", NO_CHECK, "static") if t in mine]
            for k, (row, style) in enumerate(bars):
                at = y + 0.27 * (k - (len(bars) - 1) / 2)
                ax.barh(at, row[field], height=0.23, **style)
                ax.annotate(shown.format(row[field]), (row[field], at), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 1.15 * max(r[field] for r in rows))
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.axhline(len(MODELS) - 0.5, color=LABEL_BAND, linewidth=1)
    axes[0].set_yticks(range(len(methods)), [METHOD_NAMES[m] for m in methods], color=INK)
    axes[0].invert_yaxis()
    names = {"dynamic": "dynamic threshold", NO_CHECK: "dynamic, no sensor check", "static": "static threshold"}
    fig.legend(handles=[*(Patch(**styles[t], label=name) for t, name in names.items()),
                        Patch(color=INK_2, label="NASA's own run and threshold")],
               loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"All {rows[0]['channels']} channels. Above the line: the four models. Below it: what they are "
                 "compared with.", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    _save(fig, path)


def plot_example(pack: dict[str, np.ndarray], chan: str, path: Path) -> None:
    """The sensor, and the LSTM's score with each threshold and its alarms. pack: the channel's replay file."""
    first, n_rows = int(pack["window"]), len(pack["sensor"])
    rows = np.arange(first, n_rows)
    upper = pack["lstm_dynamic_threshold"]
    panels = (
        ("sensor (column 0)", pack["sensor"][first:], None, []),
        ("LSTM score, static threshold", pack["lstm_scores"], np.full(len(rows), float(pack["lstm_static_threshold"])),
         pack["lstm_static_ranges"]),
        # A window without a useful threshold sits at mean + 12 std, far above every score.
        ("LSTM score, smoothed, dynamic threshold", pack["lstm_smoothed"],
         np.where(upper <= 1.5 * pack["lstm_smoothed"].max(), upper, np.nan), pack["lstm_dynamic_ranges"]),
    )
    dash = {"color": INK_2, "linewidth": 1.5, "linestyle": (0, (6, 4))}
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 5.6), sharex=True)
    for ax, (title, line, limit, alarms) in zip(axes, panels):
        _style_axes(ax)
        for start, end in pack["events"]:
            ax.axvspan(start, end + 1, color=LABEL_BAND, linewidth=0, zorder=0)
        ax.plot(rows, line, color=BLUE, linewidth=0.9)
        if limit is not None:
            ax.plot(rows, limit, **dash)
            low, top = ax.get_ylim()
            # The outline keeps an alarm of one row visible.
            ax.broken_barh([(a, b + 1 - a) for a, b in alarms], (top, 0.08 * (top - low)), facecolor=ORANGE,
                           edgecolor=ORANGE, linewidth=1)
            ax.set_ylim(low, top + 0.14 * (top - low))
        ax.set_xlim(first, n_rows - 1)
        ax.set_title(f"{chan}: {title}", fontsize=9, color=INK, loc="left")
    axes[-1].set_xlabel("row of the test file", fontsize=8, color=INK_2)
    fig.legend(handles=[
        Line2D([], [], color=BLUE, linewidth=2, label="sensor (top), score (below)"),
        Line2D([], [], label="threshold (not drawn where far above the score)", **dash),
        Line2D([], [], color=ORANGE, linewidth=5, label="alarm"),
        Patch(color=LABEL_BAND, label="labelled anomaly"),
    ], loc="lower center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, path)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    results_dir, images = load_config()["outputs"]["results_dir"], REPO_ROOT / "docs" / "img"
    plot_overview(read_rows(results_dir / "phase7_summary.csv"), images / "results_overview.png")
    with np.load(results_dir / "replay" / f"{EXAMPLE}.npz") as z:
        plot_example({k: z[k] for k in z.files}, EXAMPLE, images / f"thresholds_{EXAMPLE}.png")
    shutil.copyfile(results_dir / "figures" / "phase7_failure_cases.png", images / "failure_cases.png")
    for path in sorted(images.glob("*.png")):
        size = path.stat().st_size
        print(f"{path.relative_to(REPO_ROOT).as_posix()}: {size / 1000:.0f} KB")
        if size > MAX_BYTES:
            raise ValueError(f"{path.name} is larger than {MAX_BYTES / 1000:.0f} KB")


if __name__ == "__main__":
    main()
