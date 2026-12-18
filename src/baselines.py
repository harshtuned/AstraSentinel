"""Single-row baselines (Isolation Forest and PCA) and the random-score detector.

Both baselines score one row at a time from column 0 (the sensor) and the command flags
that channel_feature_mask keeps (flags that change in the fit rows). They use the same
rows as the deep models:
- fit on training-file rows 0..cut-1, where cut = W + the number of training targets;
- validation scores for training-file rows cut..T_train-1, used only to set the threshold;
- test scores for test-file rows W..T_test-1, so score i is for raw row W + i. Rows
  0..W-1 of the test file are not scored by any model, so no model gets them.
No label is read here except in main(), where the finished ranges are scored.

Known limits. They are reported, not worked around:
- Isolation Forest only splits on columns that vary in the fit rows. In the 16 channels
  whose training sensor never changes, it can't see the sensor at all: a test row
  scores the same whatever its sensor value.
- Both baselines look at one row at a time, so a sensor that freezes at a normal value,
  or any anomaly that is only unusual in context, is invisible to them.

Run `python -m src.baselines` from the repo root. It scores the starter channels with
both baselines, the random detector and NASA's published detections, saves every
baseline's validation and test scores in the scores folder, and writes the result tables.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from src.dataset import (
    ChannelLabels,
    baseline_split,
    channel_feature_mask,
    constant_columns,
    load_channel,
    parse_labels,
    sensor_is_constant,
)
from src.evaluate import (
    Counts,
    RowCounts,
    compute_row_scores,
    compute_scores,
    count_channel,
    count_rows,
    format_metric,
)
from src.reference import reference_predictions
from src.thresholding import Range, static_ranges, static_threshold
from src.utils import load_config, set_seed

BASELINES = ("isolation_forest", "pca")


# ---------------------------------------------------------------- rows


@dataclass(frozen=True)
class ChannelRows:
    """One channel's rows for the single-row baselines, already reduced to the kept columns."""

    chan: str
    spacecraft: str
    mask: np.ndarray  # one bool per column of the raw files; True = used by the models
    fit: np.ndarray  # training-file rows 0..cut-1
    val: np.ndarray  # training-file rows cut..T_train-1
    test: np.ndarray  # test-file rows W..T_test-1
    val_first_row: int  # cut: val[i] is training-file row cut + i
    test_first_row: int  # W: test[i] is test-file row W + i
    n_test_rows: int  # rows in the whole test file
    sensor_constant: bool  # column 0 never changes in the fit rows


def load_channel_rows(cfg: dict, chan: str) -> ChannelRows:
    """Load one channel and cut it into fit, validation and test rows, with the feature mask."""
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    if chan not in labels:
        raise KeyError(f"{chan} has no label row, so it is not modelled")
    spacecraft = labels[chan].spacecraft
    n_features = cfg["data"]["n_features"][spacecraft]
    data_dir = cfg["paths"]["data_dir"]
    window = cfg["data"]["window"]
    train = load_channel(chan, "train", data_dir, n_features)
    test = load_channel(chan, "test", data_dir, n_features)
    if len(test) <= window:
        raise ValueError(f"{chan}: the test file has {len(test)} rows, no more than W = {window}")

    fit_rows, val_rows = baseline_split(len(train), window, cfg["data"]["val_fraction"])
    mask = channel_feature_mask(cfg, chan)  # built from the fit rows of the training file only
    return ChannelRows(
        chan=chan,
        spacecraft=spacecraft,
        mask=mask,
        fit=train[fit_rows.start : fit_rows.stop][:, mask],
        val=train[val_rows.start : val_rows.stop][:, mask],
        test=test[window:][:, mask],
        val_first_row=val_rows.start,
        test_first_row=window,
        n_test_rows=len(test),
        sensor_constant=sensor_is_constant(train[: fit_rows.stop], cfg["data"]["constant_tol"]),
    )


def _check_rows(rows: np.ndarray, n_cols: int | None = None) -> np.ndarray:
    """Raise unless rows is a non-empty 2-D array of finite numbers (with n_cols columns)."""
    if not isinstance(rows, np.ndarray) or rows.ndim != 2:
        raise ValueError("rows must be a 2-D NumPy array (time, features)")
    if rows.shape[0] == 0 or rows.shape[1] == 0:
        raise ValueError(f"rows must not be empty, got shape {rows.shape}")
    if n_cols is not None and rows.shape[1] != n_cols:
        raise ValueError(f"expected {n_cols} columns (as in the fit rows), got {rows.shape[1]}")
    if not np.isfinite(rows).all():
        raise ValueError("rows hold NaN or infinite values")
    return rows


# ---------------------------------------------------------------- models


def n_components_for(ratios: np.ndarray, variance: float) -> int:
    """The smallest k whose first k explained-variance ratios add up to at least `variance`.

    "At least", so a share of exactly 95% is enough. (scikit-learn's PCA(n_components=0.95)
    asks for strictly more.) If float rounding leaves the total a hair under `variance`,
    every component is kept.
    """
    cumulative = np.cumsum(np.asarray(ratios, dtype=np.float64))
    if cumulative.size == 0:
        raise ValueError("no explained-variance ratios")
    return min(int(np.searchsorted(cumulative, variance, side="left")) + 1, len(cumulative))


class PCABaseline:
    """Squared reconstruction error after PCA, fitted on the fit rows only.

    Keeps the smallest number of components whose explained variance adds up to at least
    `variance` (0.95) of the training variance. The score of a row is the sum of squared
    differences between the row and its reconstruction from those components.

    If every kept column is constant in the fit rows (max - min < tol), the training
    variance is zero. Then no component is kept, and the score is the squared distance
    from the training mean. In this data that happens only when the mask keeps the sensor
    alone and the sensor is constant (D-12 and D-13), because every flag the mask keeps
    changes in the fit rows. scikit-learn's PCA would divide by a total variance of 0 and
    keep one component, which spans the whole one-column space. It would then reconstruct
    every row exactly and give every row an error of 0, so it would miss everything.

    A column that is constant in training (such as a frozen sensor) gets no weight in any
    kept component, so a change in that column shows up in full in the reconstruction
    error. The data is not standardised: the sensor is already scaled to about [-1, 1] by
    NASA and the flags are 0 or 1, and dividing by a tiny training spread would blow up
    rounding noise.
    """

    def __init__(self, variance: float, tol: float) -> None:
        if not 0 < variance <= 1:
            raise ValueError(f"variance must be in (0, 1], got {variance}")
        if not tol > 0:
            raise ValueError(f"tol must be positive, got {tol}")
        self.variance = variance
        self.tol = tol
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None

    def fit(self, rows: np.ndarray) -> PCABaseline:
        rows = _check_rows(rows)
        x = rows.astype(np.float64)
        if constant_columns(rows, self.tol).all():
            self.mean_ = x.mean(axis=0)
            self.components_ = np.zeros((0, x.shape[1]))
            return self
        pca = PCA(svd_solver="full").fit(x)
        k = n_components_for(pca.explained_variance_ratio_, self.variance)
        self.mean_ = pca.mean_
        self.components_ = pca.components_[:k]
        return self

    @property
    def n_components(self) -> int:
        if self.components_ is None:
            raise RuntimeError("PCABaseline is not fitted")
        return int(self.components_.shape[0])

    def score(self, rows: np.ndarray) -> np.ndarray:
        if self.components_ is None or self.mean_ is None:
            raise RuntimeError("PCABaseline is not fitted")
        x = _check_rows(rows, self.mean_.shape[0]).astype(np.float64)
        centred = x - self.mean_
        residual = centred - (centred @ self.components_.T) @ self.components_
        return np.square(residual).sum(axis=1)


class IsolationForestBaseline:
    """scikit-learn's Isolation Forest, fitted on the fit rows only.

    The score is -score_samples(row), the anomaly score from the original paper (Liu et
    al., 2008): between 0 and 1, higher means easier to isolate, so more anomalous.
    """

    def __init__(self, n_estimators: int, max_samples: int | float | str, max_features: float, seed: int) -> None:
        self.params = dict(
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            random_state=seed,
        )
        self.model_: IsolationForest | None = None
        self.n_cols_: int | None = None

    def fit(self, rows: np.ndarray) -> IsolationForestBaseline:
        rows = _check_rows(rows)
        self.model_ = IsolationForest(**self.params).fit(rows)
        self.n_cols_ = rows.shape[1]
        return self

    def score(self, rows: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("IsolationForestBaseline is not fitted")
        rows = _check_rows(rows, self.n_cols_)
        return -self.model_.score_samples(rows).astype(np.float64)


def make_baseline(cfg: dict, method: str) -> PCABaseline | IsolationForestBaseline:
    """Build an unfitted baseline from the config."""
    if method == "pca":
        return PCABaseline(cfg["baselines"]["pca"]["variance"], cfg["data"]["constant_tol"])
    if method == "isolation_forest":
        p = cfg["baselines"]["isolation_forest"]
        return IsolationForestBaseline(p["n_estimators"], p["max_samples"], p["max_features"], cfg["seed"])
    raise ValueError(f"method must be one of {BASELINES}, got {method!r}")


@dataclass(frozen=True)
class ChannelScores:
    """A baseline's scores for one channel. val[i] is for training row val_first_row + i,
    test[i] for test row test_first_row + i."""

    chan: str
    method: str
    val: np.ndarray
    val_first_row: int
    test: np.ndarray
    test_first_row: int
    n_components: int | None  # PCA only


def score_baseline(cfg: dict, rows: ChannelRows, method: str) -> ChannelScores:
    """Fit a baseline on the fit rows, then score the validation and test rows."""
    model = make_baseline(cfg, method).fit(rows.fit)
    return ChannelScores(
        chan=rows.chan,
        method=method,
        val=model.score(rows.val),
        val_first_row=rows.val_first_row,
        test=model.score(rows.test),
        test_first_row=rows.test_first_row,
        n_components=model.n_components if isinstance(model, PCABaseline) else None,
    )


def save_scores(scores_dir: Path, s: ChannelScores, mask: np.ndarray) -> Path:
    """Save one channel's scores as <scores_dir>/<method>/<chan>.npz, for later steps."""
    folder = Path(scores_dir) / s.method
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{s.chan}.npz"
    np.savez(
        path,
        val_scores=s.val,
        val_first_row=s.val_first_row,
        test_scores=s.test,
        test_first_row=s.test_first_row,
        mask=mask,
    )
    return path


def random_scores(rng: np.random.Generator, n_val: int, n_test: int) -> tuple[np.ndarray, np.ndarray]:
    """Uniform random validation and test scores in [0, 1), for the sanity row."""
    if n_val < 1 or n_test < 1:
        raise ValueError(f"need at least one score each, got n_val={n_val}, n_test={n_test}")
    return rng.random(n_val), rng.random(n_test)


def last_value_scores(train_sensor: np.ndarray, test_sensor: np.ndarray, val_first_row: int,
                      test_first_row: int) -> tuple[np.ndarray, np.ndarray]:
    """Scores of the simplest forecast, "the next value equals the current one": |sensor[t] - sensor[t-1]|.

    A sanity row beside the random detector: a forecasting model that does not beat it on
    validation error has learned little beyond "the sensor changes slowly".
    val[i] is for training row val_first_row + i (to the end of the training file), test[i]
    for test row test_first_row + i (to the end of the test file), the same rows as every
    model. Only the sensor (column 0) is used.
    """
    out = []
    for name, sensor, first in (("train", train_sensor, val_first_row), ("test", test_sensor, test_first_row)):
        x = np.asarray(sensor, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError(f"{name} sensor must be 1-D, got shape {x.shape}")
        if isinstance(first, bool) or not isinstance(first, (int, np.integer)) or not 1 <= first < len(x):
            raise ValueError(f"{name} first row must be an int in 1..{len(x) - 1}, got {first!r}")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} sensor holds NaN or infinite values")
        out.append(np.abs(x[first:] - x[first - 1 : -1]))
    return out[0], out[1]


# ---------------------------------------------------------------- scoring and tables


def static_detect(cfg: dict, val: np.ndarray, test: np.ndarray, first_row: int) -> tuple[float, list[Range]]:
    """Threshold from the validation scores, then predicted ranges from the test scores."""
    st = cfg["threshold"]["static"]
    threshold = static_threshold(val, st["percentile"], st["floor"])
    return threshold, static_ranges(test, threshold, first_row=first_row, join_gap=st["join_gap"])


def score_ranges(info: ChannelLabels, ranges: list[Range], window: int) -> tuple[Counts, RowCounts]:
    """Event-level and row-level counts for one channel's predicted ranges."""
    return (
        count_channel(info.events, ranges, info.num_values, chan=info.chan),
        count_rows(info.events, ranges, info.num_values, window, chan=info.chan),
    )


SUMMARY_FIELDS = [
    "method", "threshold", "stat", "channels",
    "tp", "fp", "fn", "precision", "recall", "f1", "f0_5", "recall_point", "recall_contextual",
    "rows_scored", "row_tp", "row_fp", "row_fn", "alarm_pct", "row_precision", "row_recall", "row_f1",
    "flooded_channels",
]
NUMERIC_FIELDS = SUMMARY_FIELDS[4:-1]

PER_CHANNEL_FIELDS = [
    "method", "seed", "chan", "spacecraft", "sensor_constant_in_training", "flags_kept", "flags_total",
    "n_components", "threshold_value", "n_ranges",
    "tp", "fp", "fn", "tp_point", "fn_point", "tp_contextual", "fn_contextual",
    "rows_scored", "row_tp", "row_fp", "row_fn", "row_tn", "alarm_pct", "flooded",
]


def summary_row(method: str, threshold: str, events: list[Counts], rows: dict[str, RowCounts]) -> dict:
    """One results-table row: event-level and row-level metrics from counts summed over channels."""
    ev = compute_scores(events)
    rw = compute_row_scores(rows)
    return {
        "method": method,
        "threshold": threshold,
        "stat": "value",
        "channels": len(rows),
        "tp": ev.counts.tp,
        "fp": ev.counts.fp,
        "fn": ev.counts.fn,
        "precision": ev.precision,
        "recall": ev.recall,
        "f1": ev.f1,
        "f0_5": ev.f0_5,
        "recall_point": ev.recall_point,
        "recall_contextual": ev.recall_contextual,
        "rows_scored": rw.counts.scored,
        "row_tp": rw.counts.tp,
        "row_fp": rw.counts.fp,
        "row_fn": rw.counts.fn,
        "alarm_pct": rw.alarm_pct,
        "row_precision": rw.precision,
        "row_recall": rw.recall,
        "row_f1": rw.f1,
        "flooded_channels": " ".join(rw.flooded) if rw.flooded else "none",
    }


def per_channel_row(method: str, seed: int | str, rows: ChannelRows, n_components: int | str,
                    threshold_value: float | str, ranges: list[Range], ev: Counts, rw: RowCounts) -> dict:
    return {
        "method": method,
        "seed": seed,
        "chan": rows.chan,
        "spacecraft": rows.spacecraft,
        "sensor_constant_in_training": rows.sensor_constant,
        "flags_kept": int(rows.mask[1:].sum()),
        "flags_total": len(rows.mask) - 1,
        "n_components": n_components,
        "threshold_value": threshold_value,
        "n_ranges": len(ranges),
        "tp": ev.tp,
        "fp": ev.fp,
        "fn": ev.fn,
        "tp_point": ev.tp_point,
        "fn_point": ev.fn_point,
        "tp_contextual": ev.tp_contextual,
        "fn_contextual": ev.fn_contextual,
        "rows_scored": rw.scored,
        "row_tp": rw.tp,
        "row_fp": rw.fp,
        "row_fn": rw.fn,
        "row_tn": rw.tn,
        "alarm_pct": 100 * rw.alarm / rw.scored,
        "flooded": rw.flooded,
    }


def mean_and_std(method: str, threshold: str, per_seed: list[dict], flooded: Counter,
                 extra_fields: tuple[str, ...] = ()) -> list[dict]:
    """Mean and sample standard deviation (ddof=1) of every metric over the seeds."""
    n = len(per_seed)
    if n < 2:
        raise ValueError("need at least two seeds for a standard deviation")
    flooded_text = "; ".join(f"{c} {k}/{n}" for c, k in flooded.items()) or "none"
    out = []
    for stat, fn in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1))):
        row = {"method": method, "threshold": threshold, "stat": f"{stat} of {n} seeds",
               "channels": per_seed[0]["channels"], "flooded_channels": flooded_text}
        for field in (*NUMERIC_FIELDS, *extra_fields):
            row[field] = float(fn(np.array([r[field] for r in per_seed], dtype=np.float64)))
        out.append(row)
    return out


def _csv_value(value: object) -> object:
    if isinstance(value, float):
        return "nan" if math.isnan(value) else repr(value)
    return value


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row[k]) for k in fields})


METHOD_NAMES = {
    "isolation_forest": "Isolation Forest",
    "pca": "PCA",
    "random": "Random scores",
    "nasa_reference": "NASA telemanom (published)",
    "lstm": "LSTM forecaster",
    "cnn": "1D-CNN autoencoder",
    "last_value": "Last value (sanity)",
}


def markdown_table(summary: list[dict], extra: tuple[tuple[str, str, int], ...] = ()) -> str:
    """The summary as a Markdown table. Random-detector rows are shown as mean ± std.

    extra: more columns before the last one, as (header, field, digits).
    """
    header = ("| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | "
              "Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | "
              + "".join(f"{name} | " for name, _, _ in extra) + "Flooded channels |")
    lines = [header, "|" + "---|" * (16 + len(extra))]
    metric_fields = ["precision", "recall", "f1", "f0_5", "recall_point", "recall_contextual"]
    row_fields = ["row_precision", "row_recall", "row_f1"]
    i = 0
    while i < len(summary):
        r = summary[i]
        name = METHOD_NAMES.get(r["method"], r["method"])
        if r["stat"] == "value":
            counts = [str(r[f]) for f in ("tp", "fp", "fn")]
            metrics = [format_metric(r[f]) for f in metric_fields]
            alarm = f"{format_metric(r['alarm_pct'])}%"
            rows = [format_metric(r[f]) for f in row_fields]
            rows += [format_metric(r[f], digits) for _, f, digits in extra]
            i += 1
        else:
            m, s = r, summary[i + 1]
            if not (m["stat"].startswith("mean") and s["stat"].startswith("std")):
                raise ValueError(f"expected a mean row then a std row for {r['method']}")
            name = f"{name} ({m['stat'].split(' of ')[1]}, mean ± std)"
            counts = [f"{m[f]:.1f} ± {s[f]:.1f}" for f in ("tp", "fp", "fn")]
            metrics = [f"{format_metric(m[f])} ± {format_metric(s[f])}" for f in metric_fields]
            alarm = f"{format_metric(m['alarm_pct'])}% ± {format_metric(s['alarm_pct'])}"
            rows = [f"{format_metric(m[f])} ± {format_metric(s[f])}" for f in row_fields]
            rows += [f"{format_metric(m[f], d)} ± {format_metric(s[f], d)}" for _, f, d in extra]
            i += 2
        lines.append("| " + " | ".join([name, r["threshold"], *counts, *metrics, alarm, *rows,
                                         r["flooded_channels"]]) + " |")
    return "\n".join(lines)


def per_channel_markdown(per_channel: list[dict], channels: list[str]) -> str:
    """Event TP/FP/FN and rows under alarm per channel, for the methods with one run."""
    lines = ["| Method | " + " | ".join(channels) + " |", "|---|" + "---|" * len(channels)]
    methods = [m for m in dict.fromkeys(r["method"] for r in per_channel) if m != "random"]
    for method in methods:
        cells = []
        for chan in channels:
            (r,) = [x for x in per_channel if x["method"] == method and x["chan"] == chan]
            cells.append(f"{r['tp']}/{r['fp']}/{r['fn']}, {r['alarm_pct']:.2f}%")
        lines.append(f"| {METHOD_NAMES.get(method, method)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- run


def main() -> None:
    """Score the starter channels and write the Phase 4 result tables."""
    cfg = load_config()
    set_seed(cfg["seed"])
    window = cfg["data"]["window"]
    channels = list(cfg["starter_channels"])
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    results_dir = cfg["outputs"]["results_dir"]
    scores_dir = cfg["outputs"]["scores_dir"]

    rows_by_chan = {}
    for chan in channels:
        rows = load_channel_rows(cfg, chan)
        if rows.n_test_rows != labels[chan].num_values:
            raise ValueError(f"{chan}: test file has {rows.n_test_rows} rows, labels say {labels[chan].num_values}")
        rows_by_chan[chan] = rows

    summary: list[dict] = []
    per_channel: list[dict] = []

    # Isolation Forest and PCA, static threshold.
    for method in BASELINES:
        events, row_counts = [], {}
        for chan in channels:
            rows = rows_by_chan[chan]
            s = score_baseline(cfg, rows, method)
            if len(s.test) != rows.n_test_rows - window or len(s.val) != len(rows.val):
                raise ValueError(f"{chan}: wrong number of {method} scores")
            save_scores(scores_dir, s, rows.mask)
            threshold, ranges = static_detect(cfg, s.val, s.test, s.test_first_row)
            ev, rw = score_ranges(labels[chan], ranges, window)
            events.append(ev)
            row_counts[chan] = rw
            n_comp = s.n_components if s.n_components is not None else ""
            per_channel.append(per_channel_row(method, "", rows, n_comp, threshold, ranges, ev, rw))
        summary.append(summary_row(method, "static", events, row_counts))

    # Random scores through the same static threshold, one generator per seed.
    seeds = cfg["random_detector"]["seeds"]
    per_seed, flooded = [], Counter()
    for seed in seeds:
        rng = np.random.default_rng(seed)
        events, row_counts = [], {}
        for chan in channels:
            rows = rows_by_chan[chan]
            val, test = random_scores(rng, len(rows.val), rows.n_test_rows - window)
            threshold, ranges = static_detect(cfg, val, test, window)
            ev, rw = score_ranges(labels[chan], ranges, window)
            events.append(ev)
            row_counts[chan] = rw
            per_channel.append(per_channel_row("random", seed, rows, "", threshold, ranges, ev, rw))
        row = summary_row("random", "static", events, row_counts)
        flooded.update(chan for chan, rw in row_counts.items() if rw.flooded)
        per_seed.append(row)
    summary.extend(mean_and_std("random", "static", per_seed, flooded))

    # NASA's published detections (LSTM + telemanom's dynamic threshold), scored with our code.
    nasa = reference_predictions(cfg["paths"]["nasa_results"], labels)
    events, row_counts = [], {}
    for chan in channels:
        ev, rw = score_ranges(labels[chan], nasa[chan], window)
        events.append(ev)
        row_counts[chan] = rw
        per_channel.append(per_channel_row("nasa_reference", "", rows_by_chan[chan], "", "", nasa[chan], ev, rw))
    summary.append(summary_row("nasa_reference", "telemanom dynamic (published)", events, row_counts))

    write_csv(results_dir / "phase4_starters_summary.csv", SUMMARY_FIELDS, summary)
    write_csv(results_dir / "phase4_starters_per_channel.csv", PER_CHANNEL_FIELDS, per_channel)
    table = markdown_table(summary)
    by_channel = per_channel_markdown(per_channel, channels)
    (results_dir / "phase4_starters_table.md").write_text(
        "# Phase 4 results: five starter channels\n\n"
        f"Channels: {', '.join(channels)} ({sum(len(labels[c].events) for c in channels)} labelled events). "
        f"Scored rows: W = {window} to the end of each test file.\n"
        "Written by `python -m src.baselines`; every number comes from "
        "`phase4_starters_summary.csv` and `phase4_starters_per_channel.csv`.\n\n"
        f"{table}\n\n"
        "Per channel, event TP/FP/FN and rows under alarm:\n\n"
        f"{by_channel}\n",
        encoding="utf-8",
        newline="\n",
    )
    print(table)
    print()
    print(by_channel)
    print(f"\nWrote {results_dir / 'phase4_starters_summary.csv'}")
    print(f"Wrote {results_dir / 'phase4_starters_per_channel.csv'}")
    print(f"Wrote {results_dir / 'phase4_starters_table.md'}")
    print(f"Saved scores in {scores_dir}")


if __name__ == "__main__":
    main()
