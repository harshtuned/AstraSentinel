"""Tests for src/thresholding.py: the static threshold and turning flagged rows into ranges."""

import numpy as np
import pytest

from src.dataset import Event
from src.evaluate import count_channel
from src.thresholding import flagged_rows, join_rows, static_ranges, static_threshold
from src.utils import load_config


@pytest.fixture(scope="module")
def static_cfg():
    return load_config()["threshold"]["static"]


# ---------------------------------------------------------------- threshold


def test_threshold_is_the_99th_percentile_of_validation_scores():
    val = np.arange(101, dtype=float)  # 0..100: the 99th percentile is exactly 99
    assert static_threshold(val, 99, 1e-6) == 99.0
    # NumPy's default linear interpolation between neighbouring values.
    assert static_threshold(np.arange(11, dtype=float), 99, 1e-6) == pytest.approx(9.9)


def test_threshold_floor_when_every_validation_score_is_zero():
    assert static_threshold(np.zeros(488), 99, 1e-6) == 1e-6
    assert static_threshold(np.full(10, 5e-7), 99, 1e-6) == 1e-6
    assert static_threshold(np.full(10, 2e-6), 99, 1e-6) == 2e-6


def test_threshold_uses_config_values(static_cfg):
    assert (static_cfg["percentile"], static_cfg["floor"], static_cfg["join_gap"]) == (99, 1e-6, 10)


@pytest.mark.parametrize(
    "val, error",
    [
        (np.array([]), ValueError),
        (np.array([1.0, np.nan]), ValueError),
        (np.array([1.0, np.inf]), ValueError),
        (np.ones((3, 2)), ValueError),
        (np.array(["a", "b"]), TypeError),
    ],
)
def test_bad_validation_scores_raise(val, error):
    with pytest.raises(error):
        static_threshold(val, 99, 1e-6)


@pytest.mark.parametrize("percentile, floor", [(-1, 1e-6), (101, 1e-6), (99, 0.0), (99, -1e-6), (True, 1e-6)])
def test_bad_threshold_settings_raise(percentile, floor):
    with pytest.raises(ValueError):
        static_threshold(np.arange(10.0), percentile, floor)


# ---------------------------------------------------------------- flagging and joining


def test_rows_are_flagged_strictly_above_the_threshold():
    scores = np.array([0.5, 1.0, 1.0000001, 2.0])
    assert flagged_rows(scores, 1.0, first_row=0).tolist() == [2, 3]


def test_score_i_belongs_to_row_first_row_plus_i():
    # With W = 250 the first score is for raw row 250, not row 0.
    scores = np.zeros(100)
    scores[[0, 7]] = 5.0
    assert flagged_rows(scores, 1.0, first_row=250).tolist() == [250, 257]
    assert static_ranges(scores, 1.0, first_row=250, join_gap=10) == [(250, 257)]


def test_first_row_is_required_and_checked():
    with pytest.raises(TypeError):
        flagged_rows(np.ones(3), 0.5)  # no default: forgetting the shift is an error
    for bad in (-1, 2.5, True, None):
        with pytest.raises(ValueError, match="first_row"):
            flagged_rows(np.ones(3), 0.5, first_row=bad)


def test_nan_test_score_raises():
    with pytest.raises(ValueError, match="NaN"):
        flagged_rows(np.array([0.1, np.nan]), 0.5, first_row=0)
    with pytest.raises(ValueError, match="threshold"):
        flagged_rows(np.array([0.1]), np.nan, first_row=0)


def test_join_example():
    # Gaps 5 and 10 are joined, 11 is not. No padding: ranges start and end on flagged rows.
    assert join_rows(np.array([300, 305, 315, 326]), 10) == [(300, 315), (326, 326)]


def test_join_edge_cases():
    assert join_rows(np.array([], dtype=np.int64), 10) == []
    assert join_rows(np.array([7]), 10) == [(7, 7)]
    assert join_rows(np.array([1, 2, 3]), 1) == [(1, 3)]  # neighbours always join
    assert join_rows(np.array([1, 3]), 1) == [(1, 1), (3, 3)]
    assert join_rows(np.array([0, 10, 21, 31]), 10) == [(0, 10), (21, 31)]
    out = join_rows(np.array([0, 10]), 10)
    assert all(type(v) is int for pair in out for v in pair)  # plain ints, not NumPy


@pytest.mark.parametrize(
    "rows, gap, error",
    [
        (np.array([1, 5]), 0, ValueError),  # join_gap below 1
        (np.array([1, 5]), 2.0, ValueError),
        (np.array([5, 1]), 10, ValueError),  # not increasing
        (np.array([1, 1]), 10, ValueError),  # repeated
        (np.array([-1, 3]), 10, ValueError),  # negative row
        (np.array([1.0, 2.0]), 10, TypeError),  # not integers
        (np.array([[1, 2]]), 10, ValueError),  # not 1-D
    ],
)
def test_bad_join_input_raises(rows, gap, error):
    with pytest.raises(error):
        join_rows(rows, gap)


def test_no_flag_gives_no_range():
    assert static_ranges(np.zeros(50), 1e-6, first_row=250, join_gap=10) == []


def test_ranges_pass_the_scoring_checks():
    # Many random alarms: the ranges are sorted, inside the file and never overlap,
    # so src/evaluate.py accepts them as they are.
    rng = np.random.default_rng(1)
    n_rows, first_row = 5000, 250
    test = rng.random(n_rows - first_row)
    threshold = static_threshold(rng.random(1000), 99, 1e-6)
    ranges = static_ranges(test, threshold, first_row=first_row, join_gap=10)
    assert ranges == sorted(ranges)
    assert all(first_row <= s <= e < n_rows for s, e in ranges)
    assert all(b[0] - a[1] > 10 for a, b in zip(ranges, ranges[1:]))
    count_channel([Event(1000, 1100, "point")], ranges, n_rows)  # raises on a bad range
