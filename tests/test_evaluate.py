"""Tests for src/evaluate.py: event-level scoring.

The small cases are worked out by hand. The reference tests feed NASA's published
detections (telemanom run 2018-05-19_15.00.10, a copy in tests/fixtures/ with its
licence) through our scoring and must give the totals stated below. If one of these
fails, the code is wrong, not the number.

The labels file is found through config.yaml. The fixture sits next to this file.
No test reads the data folder.
"""

import ast
import csv
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from src.dataset import Event, parse_labels
from src.evaluate import (
    Counts,
    compute_scores,
    count_channel,
    f_beta,
    format_metric,
    sum_counts,
)
from src.utils import load_config

FIXTURES = Path(__file__).resolve().parent / "fixtures"
NASA_RESULTS = FIXTURES / "2018-05-19_15.00.10.csv"
NASA_LICENCE = FIXTURES / "telemanom_LICENSE.txt"
N_ROWS = 1000  # test-file length for the hand-made cases


def ev(start, end, cls="point"):
    return Event(start, end, cls)


def counts_of(true, predicted, n_rows=N_ROWS):
    c = count_channel([ev(s, e) for s, e in true], predicted, n_rows)
    return c.tp, c.fp, c.fn


# ---------------------------------------------------------------- small cases

# (true events, predicted ranges, (TP, FP, FN)). Ranges include both end rows.
SMALL_CASES = [
    ([(100, 200)], [(110, 120), (150, 160)], (1, 0, 0)),  # two hits on one event: one TP
    ([(100, 200), (300, 400)], [(190, 310)], (2, 0, 0)),  # one range covers two events
    ([(100, 200)], [(200, 210)], (1, 0, 0)),  # shares row 200 only
    ([(100, 200)], [(201, 210)], (0, 1, 1)),  # starts one row after the event ends
    ([(100, 200)], [], (0, 0, 1)),  # no predictions
    ([(100, 200), (300, 400)], [(150, 160), (500, 510)], (1, 1, 1)),
]


@pytest.mark.parametrize(
    "true, predicted, expected",
    SMALL_CASES,
    ids=["two-hits-one-event", "one-range-two-events", "touch-last-row", "one-row-after",
         "no-predictions", "one-hit-one-miss-one-false"],
)
def test_small_cases(true, predicted, expected):
    assert counts_of(true, predicted) == expected
    # The order of either list must not matter.
    assert counts_of(true[::-1], predicted[::-1]) == expected


def test_touching_from_the_left_counts_too():
    assert counts_of([(100, 200)], [(90, 100)]) == (1, 0, 0)
    assert counts_of([(100, 200)], [(90, 99)]) == (0, 1, 1)


def test_one_row_ranges():
    assert counts_of([(100, 100)], [(100, 100)]) == (1, 0, 0)
    assert counts_of([(100, 100)], [(101, 101)]) == (0, 1, 1)


def test_one_range_over_two_classes_counts_each_class():
    c = count_channel([ev(100, 200, "point"), ev(300, 400, "contextual")], [(150, 350)], N_ROWS)
    assert (c.tp_point, c.fn_point, c.tp_contextual, c.fn_contextual, c.fp) == (1, 0, 1, 0, 0)


# ---------------------------------------------------------------- metrics and pooling


def test_no_predictions_gives_na_precision_and_zero_scores():
    s = compute_scores([count_channel([ev(100, 200)], [], N_ROWS)])
    assert math.isnan(s.precision)
    assert format_metric(s.precision) == "n/a"
    assert (s.recall, s.f1, s.f0_5) == (0.0, 0.0, 0.0)
    assert s.recall_point == 0.0

    # Same over several channels, none of which predicts anything.
    s = compute_scores(
        [
            count_channel([ev(100, 200)], [], N_ROWS),
            count_channel([ev(10, 20, "contextual"), ev(500, 600)], [], N_ROWS),
        ]
    )
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (0, 0, 3)
    assert math.isnan(s.precision)
    assert (s.recall, s.f1, s.f0_5, s.recall_point, s.recall_contextual) == (0, 0, 0, 0, 0)


def test_totals_are_summed_over_channels_before_f1():
    perfect = count_channel([ev(100, 200)], [(150, 160)], N_ROWS)  # TP 1, FP 0, FN 0
    poor = count_channel([ev(100, 200)], [(300, 310), (400, 410), (500, 510)], N_ROWS)  # 0, 3, 1
    assert compute_scores([perfect]).f1 == 1.0
    assert compute_scores([poor]).f1 == 0.0

    pooled = compute_scores([perfect, poor])  # TP 1, FP 3, FN 1
    assert (pooled.counts.tp, pooled.counts.fp, pooled.counts.fn) == (1, 3, 1)
    assert pooled.f1 == pytest.approx(1 / 3)  # 2*1 / (2*1 + 1 + 3)
    assert pooled.precision == pytest.approx(1 / 4)
    assert pooled.recall == pytest.approx(1 / 2)
    # Averaging per-channel F1 would give 0.5. That is not what compute_scores does.
    assert pooled.f1 != pytest.approx((1.0 + 0.0) / 2)


def test_sum_counts_adds_every_field():
    a = Counts(fp=1, tp_point=2, fn_point=3, tp_contextual=4, fn_contextual=5)
    b = Counts(fp=10, tp_point=20, fn_point=30, tp_contextual=40, fn_contextual=50)
    assert sum_counts([a, b]) == Counts(11, 22, 33, 44, 55)
    assert (sum_counts([a, b]).tp, sum_counts([a, b]).fn) == (66, 88)


def test_scoring_nothing_raises():
    with pytest.raises(ValueError, match="no channel counts"):
        compute_scores([])
    with pytest.raises(TypeError):
        compute_scores([Counts(), (1, 0, 0)])


@pytest.mark.parametrize("field", ["fp", "tp_point", "fn_point", "tp_contextual", "fn_contextual"])
@pytest.mark.parametrize("bad", [-1, 1.0, True])
def test_counts_reject_bad_values(field, bad):
    with pytest.raises(ValueError):
        Counts(**{field: bad})


def test_f_beta_formula():
    assert f_beta(87, 13, 18, 1.0) == pytest.approx(174 / 205, rel=1e-12)
    assert f_beta(87, 13, 18, 0.5) == pytest.approx(108.75 / 126.25, rel=1e-12)
    # Same as the usual form from precision and recall when both exist.
    p, r = 87 / 100, 87 / 105
    assert f_beta(87, 13, 18, 1.0) == pytest.approx(2 * p * r / (p + r), rel=1e-12)
    assert f_beta(87, 13, 18, 0.5) == pytest.approx(1.25 * p * r / (0.25 * p + r), rel=1e-12)
    assert f_beta(0, 0, 5, 1.0) == 0.0  # no predictions
    assert f_beta(0, 4, 0, 1.0) == 0.0  # only false alarms
    assert math.isnan(f_beta(0, 0, 0, 1.0))  # nothing at all: 0/0
    with pytest.raises(ValueError):
        f_beta(1, 1, 1, 0)


def test_no_events_of_a_class_gives_na_recall_for_it():
    s = compute_scores([count_channel([ev(100, 200, "point")], [(150, 160)], N_ROWS)])
    assert s.recall_point == 1.0
    assert math.isnan(s.recall_contextual)
    assert format_metric(s.recall_contextual) == "n/a"


def test_no_events_and_no_predictions_is_all_na():
    s = compute_scores([count_channel([], [], N_ROWS)])
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (0, 0, 0)
    assert all(math.isnan(v) for v in (s.precision, s.recall, s.f1, s.f0_5))


def test_false_alarms_only():
    s = compute_scores([count_channel([], [(10, 20), (30, 40)], N_ROWS)])
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (0, 2, 0)
    assert (s.precision, s.f1, s.f0_5) == (0.0, 0.0, 0.0)
    assert math.isnan(s.recall)


def test_format_metric():
    assert format_metric(0.8700000001) == "0.870"
    assert format_metric(1 / 3, digits=4) == "0.3333"
    assert format_metric(math.nan) == "n/a"


# ---------------------------------------------------------------- bad input


@pytest.mark.parametrize("bad", [(-1, 10), (990, 1000), (1000, 1000), (0, 5000)])
def test_predicted_range_outside_the_file_raises(bad):
    with pytest.raises(ValueError, match="does not fit rows 0..999"):
        count_channel([ev(100, 200)], [bad], N_ROWS)


def test_true_event_outside_the_file_raises():
    with pytest.raises(ValueError, match="true range"):
        count_channel([ev(900, 1000)], [], N_ROWS)


def test_first_and_last_row_are_inside_the_file():
    assert counts_of([(0, 0)], [(0, 0), (999, 999)]) == (1, 1, 0)


def test_start_after_end_raises():
    with pytest.raises(ValueError, match="start after end"):
        count_channel([ev(100, 200)], [(210, 200)], N_ROWS)
    with pytest.raises(ValueError, match="start after end"):
        count_channel([ev(200, 100)], [], N_ROWS)


@pytest.mark.parametrize(
    "predicted",
    [
        [(100, 150), (150, 200)],  # share row 150
        [(100, 200), (120, 130)],  # one inside the other
        [(100, 200), (100, 200)],  # the same range twice
        [(300, 400), (100, 200), (390, 450)],  # overlap hidden by the order
    ],
)
def test_overlapping_predicted_ranges_raise(predicted):
    with pytest.raises(ValueError, match="overlap"):
        count_channel([ev(100, 200)], predicted, N_ROWS)


def test_overlapping_true_events_raise():
    with pytest.raises(ValueError, match="true ranges .* overlap"):
        count_channel([ev(100, 200), ev(200, 300)], [], N_ROWS)


def test_touching_ranges_that_do_not_share_a_row_are_allowed():
    assert counts_of([(100, 200), (201, 300)], [(150, 160), (161, 170)]) == (1, 0, 1)


def test_unmerged_p2_raises_and_merged_p2_counts(cfg):
    # P-2's two label rows overlap. Our own results merge them into one event.
    unmerged = parse_labels(cfg["paths"]["labels_csv"], merge_p2=False)["P-2"]
    merged = parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)["P-2"]
    with pytest.raises(ValueError, match="P-2: true ranges .* overlap"):
        count_channel(unmerged.events, [], unmerged.num_values, chan="P-2")
    c = count_channel(merged.events, [(5290, 5709)], merged.num_values, chan="P-2")
    assert (c.tp, c.fp, c.fn) == (1, 0, 0)


@pytest.mark.parametrize(
    "bad, error",
    [
        ((100.0, 120), TypeError),
        ((True, 120), TypeError),
        (("100", 120), TypeError),
        ((100,), ValueError),
        ((100, 120, 130), ValueError),
        (100, ValueError),
    ],
)
def test_predicted_range_must_be_a_pair_of_ints(bad, error):
    with pytest.raises(error):
        count_channel([ev(100, 200)], [bad], N_ROWS)


def test_numpy_integers_are_accepted():
    predicted = np.array([[110, 120], [500, 510]], dtype=np.int64)
    c = count_channel([ev(np.int64(100), np.int64(200))], predicted, np.int64(N_ROWS))
    assert (c.tp, c.fp, c.fn) == (1, 1, 0)


@pytest.mark.parametrize("bad", [0, -5, 10.5, True, None])
def test_bad_n_rows_raises(bad):
    with pytest.raises(ValueError, match="n_rows"):
        count_channel([ev(1, 2)], [], bad)


def test_true_events_must_be_events_with_a_known_class():
    with pytest.raises(TypeError, match="Event"):
        count_channel([(100, 200)], [], N_ROWS)
    with pytest.raises(ValueError, match="unknown event class"):
        count_channel([Event(100, 200, "collective")], [], N_ROWS)


def test_inputs_are_not_changed():
    # P-1 lists its events out of time order. Scoring must not sort the caller's lists.
    events = [ev(2149, 2349, "contextual"), ev(4536, 4844, "contextual"), ev(3539, 3779, "contextual")]
    predicted = [(4520, 4589), (2130, 2349)]
    events_before, predicted_before = list(events), list(predicted)
    c = count_channel(events, predicted, 8505)
    assert (c.tp, c.fp, c.fn) == (2, 0, 1)
    assert events == events_before and predicted == predicted_before


def test_error_messages_name_the_channel():
    with pytest.raises(ValueError, match="^A-4: predicted range"):
        count_channel([ev(100, 200)], [(5, 2)], N_ROWS, chan="A-4")


# ---------------------------------------------------------------- NASA's published detections


@dataclass(frozen=True)
class NasaRow:
    chan: str
    spacecraft: str
    events: list
    predicted: list
    counts: tuple  # NASA's own (true_positives, false_positives, false_negatives) columns


def parse_class_column(raw):
    """'[point, contextual]' has no quotes, so ast.literal_eval cannot read it."""
    text = raw.strip()
    assert text.startswith("[") and text.endswith("]"), raw
    return [part.strip() for part in text[1:-1].split(",")]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def labels(cfg):
    return parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)


@pytest.fixture(scope="module")
def nasa_rows():
    """The 82 rows of NASA's results file, as they are (P-2 stays as two rows).

    The predictions for a row are its tp_sequences plus its fp_sequences.
    """
    with NASA_RESULTS.open(newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    rows = []
    for r in raw:
        ranges = ast.literal_eval(r["anomaly_sequences"])
        classes = parse_class_column(r["class"])
        events = [Event(s, e, c) for (s, e), c in zip(ranges, classes, strict=True)]
        predicted = ast.literal_eval(r["tp_sequences"]) + ast.literal_eval(r["fp_sequences"])
        nasa = (int(r["true_positives"]), int(r["false_positives"]), int(r["false_negatives"]))
        rows.append(NasaRow(r["chan_id"], r["spacecraft"], events, predicted, nasa))
    return rows


@pytest.fixture(scope="module")
def nasa_counts(nasa_rows, labels):
    """Our counts for each of the 82 rows. n_rows is the test-file length from our labels."""
    return [
        count_channel(row.events, row.predicted, labels[row.chan].num_values, chan=row.chan)
        for row in nasa_rows
    ]


def test_fixture_and_licence_are_present():
    assert NASA_RESULTS.is_file()
    licence = NASA_LICENCE.read_text(encoding="utf-8")
    assert "Copyright (c) 2018, California Institute of Technology" in licence


def test_fixture_uses_our_labels(cfg, nasa_rows):
    # Same 82 rows in the same order, with the same ranges and classes as our label file.
    with open(cfg["paths"]["labels_csv"], newline="", encoding="utf-8") as f:
        ours = list(csv.DictReader(f))
    with NASA_RESULTS.open(newline="", encoding="utf-8") as f:
        theirs = list(csv.DictReader(f))
    assert len(theirs) == 82 and len({r["chan_id"] for r in theirs}) == 81
    for a, b in zip(ours, theirs, strict=True):
        for col in ("chan_id", "spacecraft", "anomaly_sequences", "class"):
            assert a[col] == b[col], (a["chan_id"], col)


def test_nasa_totals(nasa_counts):
    s = compute_scores(nasa_counts)
    c = s.counts
    assert (c.tp, c.fp, c.fn) == (87, 13, 18)
    assert round(s.precision, 3) == 0.870
    assert round(s.recall, 3) == 0.829
    assert round(s.f1, 3) == 0.849
    assert round(s.f0_5, 3) == 0.861
    # The exact values behind the rounded ones.
    assert s.precision == pytest.approx(float(Fraction(87, 100)), rel=1e-12)
    assert s.recall == pytest.approx(float(Fraction(87, 105)), rel=1e-12)
    assert s.f1 == pytest.approx(float(Fraction(174, 205)), rel=1e-12)
    assert s.f0_5 == pytest.approx(float(Fraction(435, 505)), rel=1e-12)  # 108.75 / 126.25


def test_nasa_recall_by_class(nasa_counts):
    c = sum_counts(nasa_counts)
    assert (c.tp_point, c.tp_point + c.fn_point) == (56, 62)
    assert (c.tp_contextual, c.tp_contextual + c.fn_contextual) == (31, 43)
    s = compute_scores(nasa_counts)
    assert s.recall_point == pytest.approx(56 / 62)
    assert s.recall_contextual == pytest.approx(31 / 43)


def test_nasa_by_spacecraft(nasa_rows, nasa_counts):
    expected = {"SMAP": (62, 12, 7), "MSL": (25, 1, 11)}
    for craft, want in expected.items():
        c = sum_counts(cnt for row, cnt in zip(nasa_rows, nasa_counts) if row.spacecraft == craft)
        assert (c.tp, c.fp, c.fn) == want, craft


def test_nasa_starter_channels(cfg, nasa_rows, nasa_counts):
    # The reference row for our own results table.
    starters = set(cfg["starter_channels"])
    picked = [cnt for row, cnt in zip(nasa_rows, nasa_counts) if row.chan in starters]
    assert len(picked) == 5
    c = sum_counts(picked)
    assert (c.tp, c.fp, c.fn) == (7, 3, 3)


def test_every_row_matches_nasa_own_counts(nasa_rows, nasa_counts):
    # Not only the totals: each row agrees with the counts NASA wrote next to it.
    for row, c in zip(nasa_rows, nasa_counts, strict=True):
        assert (c.tp, c.fp, c.fn) == row.counts, row.chan
