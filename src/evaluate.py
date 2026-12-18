"""Event-level and row-level scoring: compare predicted anomaly ranges with labelled events.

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

Row-level scoring is always reported beside event-level, because event-level counts can
be fooled: one alarm over the whole file overlaps every event, so it gets F1 = 1.00 with
no false alarm at all. Row-level counts every scored row once, over rows first_row..n_rows-1
(first_row is the window length W: no model has a score for an earlier row):
- TP: a row inside a labelled event and inside a predicted range. FP: a predicted row
  outside every event. FN: an event row outside every prediction. TN: neither.
- Rows under alarm = (TP + FP) / scored rows.
- A channel is "flooded" when its alarms cover more than half of its normal rows
  (FP > (FP + TN) / 2). Flooded channels are listed by name.
Row counts are also summed over channels before precision, recall and F1 are computed.

Chance test: a detector with many alarm rows gets some row F1 by luck alone. shift_test
slides its alarms along each channel by random offsets and asks how often the moved alarms
score lower than the real ones.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from numbers import Integral

import numpy as np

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


@dataclass(frozen=True)
class RowCounts:
    """Row-level counts over the scored rows of one channel, or summed over several.

    Every scored row is in exactly one of tp, fp, fn and tn, so they add up to the number
    of scored rows. Rows before the first scored row are not counted at all.
    """

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{f.name} must be a non-negative int, got {value!r}")

    @property
    def scored(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def alarm(self) -> int:
        """Rows inside a predicted range."""
        return self.tp + self.fp

    @property
    def normal(self) -> int:
        """Rows outside every labelled event."""
        return self.fp + self.tn

    @property
    def flooded(self) -> bool:
        """True when alarms cover more than half of the normal rows. Integer test, no rounding."""
        return 2 * self.fp > self.normal

    def __add__(self, other: RowCounts) -> RowCounts:
        if not isinstance(other, RowCounts):
            return NotImplemented
        return RowCounts(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)})


@dataclass(frozen=True)
class RowScores:
    """Row-level metrics from row counts summed over channels. 0/0 is nan, shown as "n/a"."""

    counts: RowCounts
    alarm_pct: float  # percentage of scored rows under alarm
    precision: float
    recall: float
    f1: float
    flooded: tuple[str, ...]  # channels whose alarms cover more than half their normal rows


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


def _checked_inputs(
    events: Iterable[Event], predicted: Iterable[Sequence[int]], n_rows: int, chan: str | None
) -> tuple[list[Event], list[Range], list[Range]]:
    """Check one channel's inputs, shared by event-level and row-level counting.

    Returns (events, true ranges, predicted ranges) as new lists, so the caller's lists are
    never changed or used up. Raises on a bad n_rows, a non-Event or unknown class, and on any
    range that has start after end, leaves rows 0..n_rows-1 or overlaps another in its list.
    """
    where = f"{chan}: " if chan else ""
    if isinstance(n_rows, bool) or not isinstance(n_rows, Integral) or n_rows < 1:
        raise ValueError(f"{where}n_rows must be a positive int, got {n_rows!r}")
    n_rows = int(n_rows)

    events = list(events)
    for ev in events:
        if not isinstance(ev, Event):
            raise TypeError(f"{where}true events must be Event objects, got {ev!r}")
        if ev.cls not in CLASSES:
            raise ValueError(f"{where}unknown event class {ev.cls!r} in {ev!r}")
    true_ranges = [_as_range((ev.start, ev.end), "true", where) for ev in events]
    pred_ranges = [_as_range(pair, "predicted", where) for pair in predicted]
    _check_ranges(true_ranges, n_rows, "true", where)
    _check_ranges(pred_ranges, n_rows, "predicted", where)
    return events, true_ranges, pred_ranges


def _overlap(a: Range, b: Range) -> bool:
    """True when two inclusive ranges share at least one row."""
    return a[0] <= b[1] and b[0] <= a[1]


def _shared_rows(a: Range, b: Range) -> int:
    """Number of rows two inclusive ranges have in common (0 when they do not overlap)."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)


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
    events, true_ranges, pred_ranges = _checked_inputs(events, predicted, n_rows, chan)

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


def count_rows(
    events: Sequence[Event],
    predicted: Iterable[Sequence[int]],
    n_rows: int,
    first_row: int,
    *,
    chan: str | None = None,
) -> RowCounts:
    """Count TP, FP, FN and TN rows for one channel, over rows first_row..n_rows-1.

    Takes the same events and predicted ranges as count_channel, with the same checks.
    first_row is the first scored row: with window length W every model's first score
    belongs to row W, so pass W. A range (true or predicted) that starts before first_row
    raises. For a prediction it means a score was not shifted back by W. For a label it
    would mean event rows that no model can score, silently left out (the earliest labelled
    event starts at row 290, after W = 250).

    Ranges in one list never overlap (that is checked), so the rows shared by the two lists
    are the sum of the rows each true range shares with each predicted range. Every row is
    counted once.
    """
    where = f"{chan}: " if chan else ""
    events, true_ranges, pred_ranges = _checked_inputs(events, predicted, n_rows, chan)
    n_rows = int(n_rows)  # already checked; a NumPy integer would fail the RowCounts check
    if isinstance(first_row, bool) or not isinstance(first_row, Integral):
        raise ValueError(f"{where}first_row must be an int, got {first_row!r}")
    first_row = int(first_row)
    if not 0 <= first_row < n_rows:
        raise ValueError(f"{where}first_row {first_row} must lie in rows 0..{n_rows - 1}")
    for what, ranges in (("true", true_ranges), ("predicted", pred_ranges)):
        for start, end in ranges:
            if start < first_row:
                raise ValueError(
                    f"{where}{what} range [{start}, {end}] starts before the first scored "
                    f"row {first_row}"
                )

    true_rows = sum(end - start + 1 for start, end in true_ranges)
    alarm_rows = sum(end - start + 1 for start, end in pred_ranges)
    tp = sum(_shared_rows(t, p) for t in true_ranges for p in pred_ranges)
    fp = alarm_rows - tp
    fn = true_rows - tp
    tn = (n_rows - first_row) - tp - fp - fn
    return RowCounts(tp=tp, fp=fp, fn=fn, tn=tn)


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


def compute_row_scores(per_channel: Mapping[str, RowCounts]) -> RowScores:
    """Sum the row counts over channels, then compute the row-level metrics once.

    per_channel maps a channel name to its RowCounts, so flooded channels can be named.
    Each scored row counts once and no point adjustment is applied.
    precision = TP / (TP + FP): nan when no row is under alarm (shown as "n/a").
    recall    = TP / (TP + FN), F1 from the counts (0 when no row is under alarm).
    """
    if not isinstance(per_channel, Mapping):
        raise TypeError("per_channel must map channel names to RowCounts")
    if not per_channel:
        raise ValueError("no channel row counts to sum")
    total = RowCounts()
    for counts in per_channel.values():
        total = total + counts  # TypeError if an item is not RowCounts
    return RowScores(
        counts=total,
        alarm_pct=100 * _ratio(total.alarm, total.scored),
        precision=_ratio(total.tp, total.tp + total.fp),
        recall=_ratio(total.tp, total.tp + total.fn),
        f1=f_beta(total.tp, total.fp, total.fn, 1.0),
        flooded=tuple(chan for chan, counts in per_channel.items() if counts.flooded),
    )


# ---------------------------------------------------------------- chance test


@dataclass(frozen=True)
class ShiftTest:
    """The real row F1 next to the row F1 of the same alarms at random places."""

    row_f1: float
    shifted_row_f1: np.ndarray  # one value per shift
    percentile: float  # % of shifts with a row F1 strictly below the real one; nan without alarms

    @property
    def chance_row_f1(self) -> float:
        """Mean row F1 over the shifts: what this amount of alarm gets by luck."""
        return float(self.shifted_row_f1.mean())


def shift_test(
    channels: Mapping[str, tuple[Sequence[Event], Iterable[Sequence[int]], int]],
    first_row: int,
    n_shifts: int,
    seed: int,
) -> ShiftTest:
    """Compare the row F1 with that of the same alarms slid along each channel.

    channels maps a name to (events, predicted ranges, rows in the test file). In every shift
    each channel's alarms move together by one random offset of 1..n-1 rows, where n is the
    channel's number of scored rows. An alarm that leaves the end comes back at first_row, so
    the number, length and spacing of the alarms stay the same and only their place changes.
    Each channel gets its own offset, then rows are summed over channels as usual.

    The offsets depend only on the seed, the channel order and the channel lengths, so every
    detector is tested with the same ones. Ties count against the detector.
    """
    if isinstance(n_shifts, bool) or not isinstance(n_shifts, Integral) or n_shifts < 1:
        raise ValueError(f"n_shifts must be a positive int, got {n_shifts!r}")
    if not channels:
        raise ValueError("no channels to test")
    rng = np.random.default_rng(seed)
    real = RowCounts()
    shifted_tp = np.zeros(int(n_shifts), dtype=np.int64)
    for chan, (events, predicted, n_rows) in channels.items():
        predicted = list(predicted)
        real = real + count_rows(events, predicted, n_rows, first_row, chan=chan)  # checks every range
        n = n_rows - first_row
        offsets = rng.integers(1, n, size=int(n_shifts))
        is_event = np.zeros(n, dtype=np.int64)
        for ev in events:
            is_event[ev.start - first_row : ev.end - first_row + 1] = 1
        # Event rows before each position, over two copies of the channel, so a range that
        # passes the end continues at the start.
        total = np.concatenate(([0], np.cumsum(np.concatenate((is_event, is_event)))))
        for start, end in predicted:
            first = start - first_row + offsets
            shifted_tp += total[first + (end - start + 1)] - total[first]
    flagged_plus_true = real.alarm + real.tp + real.fn  # the same for every shift
    if flagged_plus_true == 0:
        raise ValueError("no events and no alarms: row F1 is undefined")
    percentile = 100.0 * float(np.mean(shifted_tp < real.tp)) if real.alarm else math.nan
    return ShiftTest(f_beta(real.tp, real.fp, real.fn, 1.0), 2.0 * shifted_tp / flagged_plus_true, percentile)


def format_metric(value: float, digits: int = 3) -> str:
    """Format a metric for a table: nan becomes "n/a"."""
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"
