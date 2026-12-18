"""Turn anomaly scores into predicted ranges of raw test-file rows.

Two methods. Both are applied to every model.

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

Both methods are applied to every model, so a results table compares models, not
thresholds.

Dynamic method (dynamic_ranges and the functions it calls): a port of the thresholding in
NASA JPL's telemanom, file telemanom/errors.py, https://github.com/khundman/telemanom,
commit 2e6c5b6c3558e7835601519b7bdef37c649bdbdc, described in Hundman et al., KDD 2018,
arXiv 1802.04431. The licence is below. For one channel:
1. Smooth the scores with an exponentially weighted mean of span 0.05 x 70 x 30 = 105.
   The first 250 smoothed scores are then replaced by the mean of the first 500.
2. Slide a window of 30 x 70 = 2100 smoothed scores along the file in steps of 70. The first
   window reports alarms for all its rows, each later one only for its last 70.
   With fewer than 2100 scores there is one window over everything (count_windows), and
   fewer rows are skipped at the start (rows_to_ignore).
3. In each window try the thresholds mean + z x std for z = 2.5, 3.0, ..., 11.5. Keep the
   one that lowers the mean and std of the remaining scores most, for the fewest alarm
   rows and ranges. At most 5 ranges and under half of the rows are allowed. If no z
   qualifies, z stays at 12.
4. Rows at or above the threshold are alarms, and so are the 100 rows on each side.
5. Do the same for unusually LOW scores, by flipping the scores around their mean.
6. Prune: sort the ranges by peak, and drop those whose peak is not at least 13% above the
   next one (the last is compared with the highest score that is not an alarm).
7. Optional: ignore errors that are tiny compared with the sensor's own spread in the window.
   This needs scores in sensor units.

Unlike the static threshold, this one is computed from the test scores themselves, with no
label. It is not causal: a row's alarm can depend on later rows of its batch, and in the
first window on all 2100 rows (see docs/phase_6.md).

Where this port differs from telemanom's file:
- It is written with boolean masks instead of index lists, without pandas and more_itertools.
  The smoothing repeats the pandas recursion.
- Telemanom skips the averaging in step 1 for channel C-2 by name, because it knows that
  channel's anomaly comes early. That is a setting chosen from a label, so here every
  channel is treated the same. average_start=False gives telemanom's C-2 case, and only the
  check against NASA's own run uses it.
- The sensor check (step 7) is optional, because PCA and Isolation Forest scores are not in
  sensor units. Telemanom always applies it.
- Telemanom forecasts 10 steps, and its sensor check uses all 10 targets of every row. Our
  models predict one row, so the check uses each row's sensor value once. (n, k) targets are
  accepted too, for the check against NASA's run.
- Our models score 10 more rows per file than telemanom (it leaves out the last 10), so the
  batches end 10 rows later. The short-file limits of 1800 and 2500 are still compared with
  telemanom's own count, the test rows minus 260, so every file skips the same number of rows
  as in telemanom. With our own count C-2 would not: it has 1801 scores here and 1791 there.
- A window whose smoothed scores are all equal raises no alarm. Telemanom gets there by
  pruning, except on a file under 1800 scores, where it stops with an error.
- Severity scores for each range are left out: nothing here uses them.
Checked against NASA's own run of 2018-05-19 (python -m src.compare nasa): the smoothed
errors and all 82 published range lists are identical. That run's log has other totals,
because a bug of that time, fixed in February 2019, looked up earlier alarms one batch too
early while pruning. offset_bug_2018=True repeats it, for that check only.
Kept as it is, although it looks unintended: when the file does not end on a batch border,
the up to 69 rows between the second-last window and the last 70 rows are reported by no
window, so they can never be alarms.
"""

# ---- Licence of telemanom, which the dynamic method below is ported from ----
#
# Copyright Assertion
#
# Copyright (c) 2018, California Institute of Technology ("Caltech").  U.S. Government sponsorship acknowledged.
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
#
# •	Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
# •	Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
# •	Neither the name of Caltech nor its operating division, the Jet Propulsion Laboratory, nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

from dataclasses import dataclass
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


# ---------------------------------------------------------------- dynamic threshold (telemanom)


@dataclass(frozen=True)
class DynamicSettings:
    """Telemanom's settings. The names in brackets are the ones its code uses."""

    batch_size: int  # rows per step of the window (batch_size)
    window_batches: int  # batches per window (window_size)
    smoothing: float  # EWMA span as a share of the rows in a full window (smoothing_perc)
    history: int  # rows of history: 250, the same as our window length (l_s)
    z_min: float  # candidate thresholds are z_min, z_min + z_step, ... below z_max
    z_max: float  # used when no candidate qualifies (sd_lim)
    z_step: float
    max_ranges: int  # a candidate giving more ranges than this in a window is rejected
    max_share: float  # ... or alarms on this share of the window's rows, or more
    error_buffer: int  # rows on each side of an alarm row that become alarms too (error_buffer)
    prune: float  # minimum relative step between peaks (p)
    forecast_steps: int  # rows telemanom forecasts at once (n_predictions); see rows_to_ignore
    short_below: int  # in a file shorter than this, skip `history` rows at the start, not 2 x history
    shorter_below: int  # in a file shorter than this, skip none
    sensor_share: float  # the sensor check's 0.05

    def __post_init__(self) -> None:
        for name in ("batch_size", "window_batches", "history", "max_ranges", "error_buffer",
                     "forecast_steps", "short_below", "shorter_below"):
            _check_int(getattr(self, name), name, 1)
        for name in ("smoothing", "z_min", "z_max", "z_step", "max_share", "prune", "sensor_share"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not value > 0:
                raise ValueError(f"{name} must be a positive number, got {value!r}")
        if not self.z_min < self.z_max:
            raise ValueError(f"z_min {self.z_min} must be below z_max {self.z_max}")
        if not self.shorter_below <= self.short_below:
            raise ValueError("shorter_below must not be above short_below")

    @property
    def span(self) -> int:
        return int(self.batch_size * self.window_batches * self.smoothing)


@dataclass(frozen=True)
class DynamicResult:
    """What the dynamic method did on one channel. Arrays have one value per score."""

    ranges: list[Range]  # raw rows, inclusive
    smoothed: np.ndarray
    upper: np.ndarray  # alarm when the smoothed score is at or above this; nan = never reported
    lower: np.ndarray  # alarm when the smoothed score is at or below this; nan = never reported
    last_used: np.ndarray  # index of the last score in the row's window; -1 = never reported
    crossed: int  # times a window had a range over its threshold (high and low side counted apart)
    kept: int  # how many of those still had a range after pruning
    largest_step: float  # biggest (peak - highest non-alarm score) / peak among them; nan if none


def dynamic_settings(cfg: dict) -> DynamicSettings:
    """The settings from config.yaml. `history` is the window length W, as in telemanom."""
    return DynamicSettings(history=cfg["data"]["window"], **cfg["threshold"]["dynamic"]["telemanom"])


def ewma(values: np.ndarray, span: int) -> np.ndarray:
    """Exponentially weighted mean, the same as pandas' ewm(span=span).mean().

    Value i is the weighted mean of values 0..i with weights (1 - a)^0, (1 - a)^1, ... going
    back in time, a = 2 / (span + 1). It uses no later value.
    """
    values = _check_scores(values, "smoothing")
    decay = 1.0 - 2.0 / (_check_int(span, "span", 1) + 1.0)
    out = np.empty(len(values))
    mean, weight = float(values[0]), 1.0
    out[0] = mean
    for i, x in enumerate(values[1:].tolist(), start=1):
        weight *= decay
        if mean != x:  # as in pandas: a constant stretch stays exactly constant
            mean = (weight * mean + x) / (weight + 1.0)
        weight += 1.0
        out[i] = mean
    return out


def smooth_scores(scores: np.ndarray, s: DynamicSettings, *, average_start: bool = True) -> np.ndarray:
    """EWMA of the scores, with the first `history` values replaced by the mean of the first
    2 x history smoothed values (average_start=False leaves them alone)."""
    smoothed = ewma(scores, s.span)
    if average_start:
        smoothed[: s.history] = smoothed[: 2 * s.history].mean()
    return smoothed


def count_windows(n_scores: int, batch_size: int, window_batches: int) -> int:
    """Number of error windows after the first one (telemanom's adjust_window_size).

    The window is shortened one batch at a time until at least the first window fits. A
    channel with fewer scores than one full window always ends at 0, so it gets one window
    over all its scores.
    """
    n_scores = _check_int(n_scores, "n_scores", 1)
    # int() cuts towards 0, as in telemanom: -0.5 becomes 0, not -1.
    n_windows = int((n_scores - batch_size * window_batches) / batch_size)
    while n_windows < 0:
        window_batches -= 1
        n_windows = int((n_scores - batch_size * window_batches) / batch_size)
    return n_windows


def window_layout(n_scores: int, n_rows: int, s: DynamicSettings) -> list[tuple[int, int, int]]:
    """(start, stop, first_new) of every error window, as score indices.

    The window's threshold is computed from scores start..stop-1 and decides about scores
    first_new..stop-1. The first window decides about everything after the skipped rows,
    each later one only about its last batch. n_rows: rows in the raw test file.
    """
    last = count_windows(n_scores, s.batch_size, s.window_batches)
    out = []
    for i in range(last + 1):
        start = i * s.batch_size
        stop = n_scores if i == last else start + s.batch_size * s.window_batches
        out.append((start, stop, rows_to_ignore(n_rows, s) if i == 0 else stop - s.batch_size))
    return out


def rows_to_ignore(n_rows: int, s: DynamicSettings) -> int:
    """Scores at the start that never raise an alarm (telemanom's num_to_ignore).

    n_rows: rows in the raw test file. Telemanom compares its limits with the number of rows it
    scores itself, n_rows - 260, so that number is used here whatever the model scores.
    """
    telemanom_scores = _check_int(n_rows, "n_rows", 1) - s.history - s.forecast_steps
    if telemanom_scores < s.shorter_below:
        return 0
    if telemanom_scores < s.short_below:
        return s.history
    return 2 * s.history


def _widen(mask: np.ndarray, radius: int) -> np.ndarray:
    """True for every position at most `radius` away from a True one."""
    n = len(mask)
    hits = np.flatnonzero(mask)
    opened = np.bincount(np.maximum(hits - radius, 0), minlength=n + 1)
    closed = np.bincount(np.minimum(hits + radius + 1, n), minlength=n + 1)
    return np.cumsum(opened - closed)[:n] > 0


def _runs(mask: np.ndarray) -> list[Range]:
    """Inclusive (start, end) of each run of True values. Runs of one row are dropped, as in telemanom."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a > 1]


def find_z(e_s: np.ndarray, mean: float, std: float, s: DynamicSettings) -> float:
    """The z whose threshold mean + z x std gives the best trade-off in one window."""
    best_value, best_z = -np.inf, s.z_max
    for z in np.arange(s.z_min, s.z_max, s.z_step):
        epsilon = mean + std * z
        above = e_s >= epsilon
        if not above.any():
            break  # a higher threshold has nothing above it either
        # Telemanom uses a buffer of 99 rows here and 100 in _alarms_above.
        alarm = _widen(above, s.error_buffer - 1)
        n_ranges, n_rows = len(_runs(alarm)), int(alarm.sum())
        rest = e_s[e_s < epsilon]
        drop = (mean - np.mean(rest)) / mean + (std - np.std(rest)) / std
        value = drop / (n_ranges**2 + n_rows)
        if value >= best_value and n_ranges <= s.max_ranges and n_rows < len(e_s) * s.max_share:
            best_value, best_z = value, float(z)
    return best_z


def _alarms_above(e_s: np.ndarray, epsilon: float, minimum: float, first_new: int, before: np.ndarray,
                  s: DynamicSettings) -> tuple[np.ndarray, float | None]:
    """Alarm rows of one window for scores at or above epsilon, after the buffer and pruning.

    Also returns how far the highest range stands out, (peak - highest non-alarm score) / peak,
    or None when there is no range. Pruning keeps nothing when that is below `prune`.

    minimum: scores must also be above this (the sensor check; -inf turns it off).
    first_new: only rows from here to the end of the window can become alarms.
    before: rows of this window that earlier windows already reported.
    """
    above = (e_s >= epsilon) & (e_s > minimum)
    if not above.any():
        return np.zeros(len(e_s), dtype=bool), None
    alarm = _widen(above, s.error_buffer)
    alarm[:first_new] = False
    rest = e_s[~(alarm | before)]
    if rest.size == 0:
        raise ValueError("every row of an error window is an alarm, so there is nothing to compare with")
    ranges = _runs(alarm)
    if not ranges:
        return alarm, None
    rest_max = float(rest.max())
    peak = max(float(e_s[start : end + 1].max()) for start, end in ranges)
    step = (peak - rest_max) / peak if peak > 0 else -np.inf
    kept = prune_ranges(ranges, e_s, rest_max, s.prune)
    out = np.zeros(len(e_s), dtype=bool)
    for start, end in kept:
        out[start : end + 1] = True
    return out, step


def prune_ranges(ranges: list[Range], e_s: np.ndarray, rest_max: float, prune: float) -> list[Range]:
    """Drop ranges whose peak does not stand out.

    Peaks are sorted from high to low, with rest_max (the highest score that is not an alarm)
    at the end. Going down, a range is marked when its peak is less than `prune` above the
    next one, relative to itself. A large enough step clears every mark made so far, so the
    ranges dropped are the ones after the last large step.
    """
    peaks = np.array([e_s[start : end + 1].max() for start, end in ranges])
    ordered = np.append(np.sort(peaks)[::-1], rest_max)
    remove: set[int] = set()
    # A flipped score can be 0 or negative. The division then gives inf or nan, as in telemanom.
    with np.errstate(divide="ignore", invalid="ignore"):
        for high, low in zip(ordered, ordered[1:]):
            if (high - low) / high < prune:
                remove.update(np.flatnonzero(peaks == high).tolist())
            else:
                remove.clear()
    return [r for i, r in enumerate(ranges) if i not in remove]


def dynamic_ranges(
    test_scores: np.ndarray,
    s: DynamicSettings,
    *,
    first_row: int,
    n_rows: int,
    sensor: np.ndarray | None = None,
    average_start: bool = True,
    offset_bug_2018: bool = False,
) -> DynamicResult:
    """Predicted ranges of raw rows with telemanom's dynamic threshold.

    Score i belongs to raw row first_row + i, in a test file of n_rows rows. sensor: the actual
    sensor value of each scored row, to turn on telemanom's sensor check, or None to leave it out
    (scores that are not in sensor units). average_start=False and offset_bug_2018=True exist only to repeat NASA's
    own run.
    """
    scores = _check_scores(test_scores, "test")
    first_row = _check_int(first_row, "first_row", 0)
    n = len(scores)
    if _check_int(n_rows, "n_rows", 1) < first_row + n:
        raise ValueError(f"{n} scores from row {first_row} on do not fit in a file of {n_rows} rows")
    if sensor is not None:
        sensor = np.asarray(sensor, dtype=np.float64)
        if sensor.ndim not in (1, 2) or len(sensor) != n:
            raise ValueError(f"sensor must have one row per score ({n}), got shape {sensor.shape}")
        if not np.isfinite(sensor).all():
            raise ValueError("sensor holds NaN or infinite values")
    smoothed = smooth_scores(scores, s, average_start=average_start)

    alarms = np.zeros(n, dtype=bool)
    upper, lower = np.full(n, np.nan), np.full(n, np.nan)
    last_used = np.full(n, -1, dtype=np.int64)
    crossed, kept, largest_step = 0, 0, np.nan
    for start, stop, first_new in window_layout(n, n_rows, s):
        e_s = smoothed[start:stop]
        last_used[first_new:stop] = stop - 1
        mean, std = float(np.mean(e_s)), float(np.std(e_s))
        if std == 0:
            continue
        flipped = mean + (mean - e_s)  # unusually low scores become high ones
        high = mean + find_z(e_s, mean, std, s) * std
        low = mean + find_z(flipped, mean, std, s) * std
        upper[first_new:stop] = high
        lower[first_new:stop] = mean + (mean - low)

        minimum = -np.inf
        if sensor is not None:
            values = sensor[start:stop]
            p95, p5 = np.percentile(values, [95, 5])
            minimum = s.sensor_share * (p95 - p5)
            big = std > s.sensor_share * np.std(values) or e_s.max() > minimum
            if not big or not e_s.max() > s.sensor_share:
                continue
        before = alarms[start:stop].copy()
        if offset_bug_2018 and start > 0:
            before = alarms[start - s.batch_size : stop - s.batch_size].copy()
        for values, epsilon in ((e_s, high), (flipped, low)):
            found, step = _alarms_above(values, epsilon, minimum, first_new - start, before, s)
            alarms[start:stop] |= found
            if step is not None:
                crossed += 1
                kept += bool(found.any())
                largest_step = float(np.fmax(largest_step, step))

    ranges = [(a + first_row, b + first_row) for a, b in _runs(alarms)]
    return DynamicResult(ranges, smoothed, upper, lower, last_used, crossed, kept, largest_step)
