"""Event-level scoring: compare predicted anomaly ranges with labelled events.

Inputs are ranges only. A range is a (start, end) pair of raw test-file rows, inclusive
at both ends, the same convention as the labels (NASA scores with range(start, end + 1)).
This module never sees scores, thresholds or models. Whatever turns scores into ranges
must already have mapped each score back to its raw row: with window length W the first
score belongs to row W, not row 0, and forgetting that shifts every range W rows early.

Counting, per channel:
- TP: a labelled event that at least one predicted range overlaps. Several predictions
  on one event still count once.
- FN: a labelled event that no predicted range overlaps.
- FP: a predicted range that overlaps no labelled event.
Two ranges overlap when they share at least one row, so (100, 200) and (200, 210) overlap
and (100, 200) and (201, 210) do not. One prediction that covers two events gives two TPs.

Across channels, TP, FP and FN are summed first, then precision, recall, F1 and F0.5 are
computed once from the totals. Averaging per-channel F1 would give a channel with one
event as much weight as a channel with three, and F1 is undefined for a channel with no
predictions and no events.

Point adjustment is not computed. It marks every row of an event as found when any one
row is flagged and then counts rows, which makes even random scores look strong
(Kim et al., AAAI 2022, arXiv 2109.05257). Overlap counting is also generous to wide
ranges, which is why results are compared with a random-score detector run through
the same pipeline.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from numbers import Integral

from src.dataset import CLASSES, Event

Range = tuple[int, int]


@dataclass(frozen=True)
class Counts:
    """Event-level counts for one channel, or summed over several.

    TP and FN are kept per class, because recall is reported separately for point and
    contextual events. FP has no class: a false alarm matches no event, so it has none,
    and precision is never split by class.
    """

    fp: int = 0
    tp_point: int = 0
    fn_point: int = 0
    tp_contextual: int = 0
    fn_contextual: int = 0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{f.name} must be a non-negative int, got {value!r}")

    @property
    def tp(self) -> int:
        return self.tp_point + self.tp_contextual

    @property
    def fn(self) -> int:
        return self.fn_point + self.fn_contextual

    def __add__(self, other: Counts) -> Counts:
        if not isinstance(other, Counts):
            return NotImplemented
        return Counts(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)})


@dataclass(frozen=True)
class Scores:
    """Metrics computed from summed counts. A value that is 0/0 is nan, shown as "n/a"."""

    counts: Counts
    precision: float
    recall: float
    f1: float
    f0_5: float
    recall_point: float
    recall_contextual: float


# ---------------------------------------------------------------- checks


def _as_range(pair: object, what: str, where: str) -> Range:
    """Turn a (start, end) pair of integers into a tuple of Python ints, or raise."""
    try:
        start, end = pair  # type: ignore[misc]
    except (TypeError, ValueError):
        raise ValueError(f"{where}{what} range {pair!r} is not a (start, end) pair") from None
    for value in (start, end):
        # bool is a subclass of int, and a float row like 100.0 hides a bug upstream.
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(
                f"{where}{what} range {pair!r}: rows must be integers, "
                f"got {type(value).__name__}"
            )
    return int(start), int(end)


def _check_ranges(ranges: list[Range], n_rows: int, what: str, where: str) -> None:
    """Raise if a range has start after end, leaves rows 0..n_rows-1, or overlaps another."""
    for start, end in ranges:
        if start > end:
            raise ValueError(f"{where}{what} range [{start}, {end}] has start after end")
        if start < 0 or end >= n_rows:
            raise ValueError(
                f"{where}{what} range [{start}, {end}] does not fit rows 0..{n_rows - 1} "
                "of the test file"
            )
    # Overlapping ranges in one list would let one stretch of rows be counted twice.
    ordered = sorted(ranges)
    for a, b in zip(ordered, ordered[1:]):
        if b[0] <= a[1]:
            raise ValueError(f"{where}{what} ranges [{a[0]}, {a[1]}] and [{b[0]}, {b[1]}] overlap")


def _overlap(a: Range, b: Range) -> bool:
    """True when two inclusive ranges share at least one row."""
    return a[0] <= b[1] and b[0] <= a[1]


# ---------------------------------------------------------------- counting


def count_channel(
    events: Sequence[Event],
    predicted: Iterable[Sequence[int]],
    n_rows: int,
    *,
    chan: str | None = None,
) -> Counts:
    """Count TP, FP and FN for one channel.

    events: the channel's labelled events (src.dataset.Event), in any order.
    predicted: (start, end) pairs of raw test-file rows, in any order. An empty list
        means no predictions.
    n_rows: the number of rows in the channel's test file.
    chan: only used in error messages.

    Raises if any range has start after end, falls outside rows 0..n_rows-1, or overlaps
    another range in the same list. Neither input list is changed.
    """
    where = f"{chan}: " if chan else ""
    if isinstance(n_rows, bool) or not isinstance(n_rows, Integral) or n_rows < 1:
        raise ValueError(f"{where}n_rows must be a positive int, got {n_rows!r}")
    n_rows = int(n_rows)

    events = list(events)  # a copy, so the caller's list is never changed or used up
    for ev in events:
        if not isinstance(ev, Event):
            raise TypeError(f"{where}true events must be Event objects, got {ev!r}")
        if ev.cls not in CLASSES:
            raise ValueError(f"{where}unknown event class {ev.cls!r} in {ev!r}")
    true_ranges = [_as_range((ev.start, ev.end), "true", where) for ev in events]
    pred_ranges = [_as_range(pair, "predicted", where) for pair in predicted]
    _check_ranges(true_ranges, n_rows, "true", where)
    _check_ranges(pred_ranges, n_rows, "predicted", where)

    tp = {cls: 0 for cls in CLASSES}
    fn = {cls: 0 for cls in CLASSES}
    for ev, rng in zip(events, true_ranges):
        found = any(_overlap(rng, p) for p in pred_ranges)
        (tp if found else fn)[ev.cls] += 1
    fp = sum(not any(_overlap(p, t) for t in true_ranges) for p in pred_ranges)

    return Counts(
        fp=fp,
        tp_point=tp["point"],
        fn_point=fn["point"],
        tp_contextual=tp["contextual"],
        fn_contextual=fn["contextual"],
    )


def sum_counts(per_channel: Iterable[Counts]) -> Counts:
    """Add up the counts of several channels. Raises if there are none."""
    total = Counts()
    n = 0
    for counts in per_channel:
        total = total + counts  # TypeError if an item is not Counts
        n += 1
    if n == 0:
        raise ValueError("no channel counts to sum")
    return total


# ---------------------------------------------------------------- metrics


def _ratio(num: int, den: int) -> float:
    return num / den if den else math.nan


def f_beta(tp: int, fp: int, fn: int, beta: float) -> float:
    """F-beta straight from the counts: (1 + b^2)TP / ((1 + b^2)TP + b^2 FN + FP).

    Working from counts instead of from precision and recall means "no predictions"
    gives 0 (TP = FP = 0, FN > 0), not nan. It is nan only when all three counts are 0.
    """
    if not beta > 0:
        raise ValueError(f"beta must be positive, got {beta}")
    b2 = beta * beta
    den = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / den if den else math.nan


def compute_scores(per_channel: Iterable[Counts]) -> Scores:
    """Sum the counts over channels, then compute every metric once from the totals.

    Pass a list with one Counts to score a single channel. There is deliberately no way
    to average per-channel scores here.

    precision = TP / (TP + FP): nan with no predictions at all (shown as "n/a").
    recall    = TP / (TP + FN): 0 with no predictions; nan only with no events.
    Recall is also given per class. Precision is not, because a false alarm has no class.
    """
    c = sum_counts(per_channel)
    return Scores(
        counts=c,
        precision=_ratio(c.tp, c.tp + c.fp),
        recall=_ratio(c.tp, c.tp + c.fn),
        f1=f_beta(c.tp, c.fp, c.fn, 1.0),
        f0_5=f_beta(c.tp, c.fp, c.fn, 0.5),
        recall_point=_ratio(c.tp_point, c.tp_point + c.fn_point),
        recall_contextual=_ratio(c.tp_contextual, c.tp_contextual + c.fn_contextual),
    )


def format_metric(value: float, digits: int = 3) -> str:
    """Format a metric for a table: nan becomes "n/a"."""
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"
