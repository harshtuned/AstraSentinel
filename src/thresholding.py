"""Turn anomaly scores into predicted ranges of raw test-file rows.

Static method:
- threshold = max(99th percentile of the validation scores, 1e-6). Validation scores
  come from the last 20% of the training file, so the threshold sees neither labels
  nor test rows. NumPy's default (linear) percentile is used.
  The floor matters when every validation score is 0, for example PCA on a channel
  whose training rows never change. A threshold of 0 would then flag any test row
  with a score above 0, including float rounding noise.
- a test row is flagged when its score is strictly above the threshold;
- flagged rows at most join_gap rows apart (row numbers differ by at most join_gap)
  are joined into one range, and no padding is added. With join_gap 10, rows 300, 305,
  315 and 326 give the ranges (300, 315) and (326, 326).
  Padding or wide joining would merge scattered random alarms into a few long ranges,
  and a long range overlaps events by chance: in the extreme, one range over the whole
  file overlaps every event with no false alarm. The gap was fixed at 10 by looking at
  random scores only, before any model was run, and it is not tuned on results.

Score i belongs to raw row first_row + i. Every model's first score is for row W (the
window length), so first_row is W, and each function that returns rows or ranges takes
first_row as a required argument, so the shift can't be forgotten.

The same threshold is applied to every model, so a results table compares models, not
thresholds.
"""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np

Range = tuple[int, int]


def _check_scores(scores: np.ndarray, what: str) -> np.ndarray:
    """Return the scores as a 1-D float64 array, or raise if they are empty or not finite.

    A NaN score compares False with every threshold, so it would never be flagged and
    would hide a bug instead of raising.
    """
    arr = np.asarray(scores)
    if arr.ndim != 1:
        raise ValueError(f"{what} scores must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{what} scores are empty")
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(f"{what} scores must be real numbers, got dtype {arr.dtype}")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{what} scores hold {int((~np.isfinite(arr)).sum())} NaN or infinite value(s)")
    return arr


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an int of at least {minimum}, got {value!r}")
    return int(value)


def static_threshold(val_scores: np.ndarray, percentile: float, floor: float) -> float:
    """max(percentile of the validation scores, floor). Only validation scores go in."""
    if isinstance(percentile, bool) or not isinstance(percentile, Real) or not 0 <= percentile <= 100:
        raise ValueError(f"percentile must be between 0 and 100, got {percentile!r}")
    if isinstance(floor, bool) or not isinstance(floor, Real) or not floor > 0:
        raise ValueError(f"floor must be a positive number, got {floor!r}")
    val = _check_scores(val_scores, "validation")
    return max(float(np.percentile(val, percentile)), float(floor))


def flagged_rows(scores: np.ndarray, threshold: float, *, first_row: int) -> np.ndarray:
    """Raw rows whose score is strictly above the threshold, in increasing order."""
    test = _check_scores(scores, "test")
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not np.isfinite(threshold):
        raise ValueError(f"threshold must be a finite number, got {threshold!r}")
    first_row = _check_int(first_row, "first_row", 0)
    return np.flatnonzero(test > threshold) + first_row


def join_rows(rows: np.ndarray, join_gap: int) -> list[Range]:
    """Join increasing row numbers into inclusive ranges.

    A new range starts wherever the next row is more than join_gap rows after the last
    one. join_gap must be at least 1, so neighbouring rows are always joined.
    """
    join_gap = _check_int(join_gap, "join_gap", 1)
    rows = np.asarray(rows)
    if rows.ndim != 1:
        raise ValueError(f"rows must be 1-D, got shape {rows.shape}")
    if rows.size == 0:
        return []
    if not np.issubdtype(rows.dtype, np.integer):
        raise TypeError(f"rows must be integers, got dtype {rows.dtype}")
    if rows[0] < 0 or not (np.diff(rows) > 0).all():
        raise ValueError("rows must be non-negative and strictly increasing")
    breaks = np.flatnonzero(np.diff(rows) > join_gap)
    starts = np.concatenate(([rows[0]], rows[breaks + 1]))
    ends = np.concatenate((rows[breaks], [rows[-1]]))
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def static_ranges(
    test_scores: np.ndarray, threshold: float, *, first_row: int, join_gap: int
) -> list[Range]:
    """Predicted ranges of raw rows: flag scores above the threshold, then join them."""
    return join_rows(flagged_rows(test_scores, threshold, first_row=first_row), join_gap)
