"""Tests for src/reference.py: reading NASA's published detections.

tests/test_evaluate.py parses the same file with its own code. These tests check that
src/reference.py, which the results tables use, gives exactly the same numbers.
"""

import numpy as np
import pytest

from src.dataset import parse_labels
from src.evaluate import compute_row_scores, compute_scores, count_channel, count_rows, sum_counts
from src.reference import (
    NASA_UNSCORED_ROWS,
    load_nasa_run,
    load_reference_rows,
    merge_ranges,
    parse_run_log,
    reference_predictions,
)
from src.utils import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def labels(cfg):
    return parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)


@pytest.fixture(scope="module")
def rows(cfg):
    return load_reference_rows(cfg["paths"]["nasa_results"])


@pytest.fixture(scope="module")
def predictions(cfg, labels):
    return reference_predictions(cfg["paths"]["nasa_results"], labels)


def test_rows_as_they_are(rows):
    assert len(rows) == 82
    assert len({r.chan for r in rows}) == 81
    assert [r.chan for r in rows].count("P-2") == 2
    p1 = next(r for r in rows if r.chan == "P-1")
    # tp_sequences first, then fp_sequences, in file order; events in CSV order with their class.
    assert p1.predicted == ((2130, 2349), (3540, 3679), (4520, 4589), (3190, 3329))
    assert [(e.start, e.end, e.cls) for e in p1.events] == [
        (2149, 2349, "contextual"), (4536, 4844, "contextual"), (3539, 3779, "contextual")
    ]
    assert p1.nasa_counts == (3, 1, 0)


def test_rows_reproduce_nasa_counts(rows, labels):
    # Each row's events are the row's own; n_rows is the real test-file length.
    counts = [count_channel(r.events, r.predicted, labels[r.chan].num_values, chan=r.chan) for r in rows]
    s = compute_scores(counts)
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (87, 13, 18)
    for r, c in zip(rows, counts, strict=True):
        assert (c.tp, c.fp, c.fn) == r.nasa_counts, r.chan


def test_num_test_values_is_the_test_length_minus_260(rows, labels):
    assert NASA_UNSCORED_ROWS == 260
    assert all(labels[r.chan].num_values - r.num_scored == 260 for r in rows)


def test_one_entry_per_channel_with_p2_merged(predictions, labels):
    assert list(predictions) == list(labels)  # same channels, same order
    assert len(predictions) == 81
    assert predictions["P-2"] == [(5290, 5709)]  # the same range listed in both P-2 rows
    (event,) = labels["P-2"].events
    assert (event.start, event.end) == (5300, 6575)


def test_reference_row_for_the_starters(cfg, labels, predictions):
    window = cfg["data"]["window"]
    events, row_counts = [], {}
    for chan in cfg["starter_channels"]:
        info = labels[chan]
        events.append(count_channel(info.events, predictions[chan], info.num_values, chan=chan))
        row_counts[chan] = count_rows(info.events, predictions[chan], info.num_values, window, chan=chan)
    c = sum_counts(events)
    assert (c.tp, c.fp, c.fn) == (7, 3, 3)
    r = compute_row_scores(row_counts).counts
    assert (r.tp, r.fp, r.fn, r.scored) == (1237, 657, 1695, 28836)


def test_row_level_over_all_channels(cfg, labels, predictions):
    window = cfg["data"]["window"]
    s = compute_row_scores(
        {
            chan: count_rows(labels[chan].events, ranges, labels[chan].num_values, window, chan=chan)
            for chan, ranges in predictions.items()
        }
    )
    assert (s.counts.tp, s.counts.fp, s.counts.fn, s.counts.scored) == (15706, 10625, 48032, 489305)


def test_merge_ranges():
    assert merge_ranges([]) == []
    assert merge_ranges([(5, 9), (1, 3)]) == [(1, 3), (5, 9)]  # sorted
    assert merge_ranges([(1, 5), (5, 9)]) == [(1, 9)]  # share row 5
    assert merge_ranges([(1, 5), (6, 9)]) == [(1, 5), (6, 9)]  # touch only: stay apart
    assert merge_ranges([(1, 10), (3, 4), (8, 12)]) == [(1, 12)]
    assert merge_ranges([(4, 6), (4, 6)]) == [(4, 6)]
    with pytest.raises(ValueError, match="start after end"):
        merge_ranges([(5, 1)])


# ---------------------------------------------------------------- bad files

HEADER = (
    "chan_id,spacecraft,num_test_values,anomaly_sequences,class,"
    "tp_sequences,fp_sequences,true_positives,false_positives,false_negatives"
)


def write(tmp_path, *lines):
    path = tmp_path / "results.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_reference_rows(tmp_path / "nope.csv")


def test_missing_column_raises(tmp_path):
    path = write(tmp_path, "chan_id,spacecraft", "A-1,SMAP")
    with pytest.raises(ValueError, match="missing column"):
        load_reference_rows(path)


@pytest.mark.parametrize(
    "tp, fp, match",
    [
        ('"[(10, 5)]"', "[]", "start after end"),
        ('"[(1.5, 5)]"', "[]", "bad range"),
        ('"[(1, 2, 3)]"', "[]", "bad range"),
        ("[]", '"(1, 2)"', "not a list"),
    ],
)
def test_bad_predicted_ranges_raise(tmp_path, tp, fp, match):
    path = write(tmp_path, HEADER, f'A-1,SMAP,100,"[[10, 20]]",[point],{tp},{fp},0,0,1')
    with pytest.raises(ValueError, match=match):
        load_reference_rows(path)


def test_file_must_match_the_labels(tmp_path, labels):
    one = {"A-1": labels["A-1"]}
    n = labels["A-1"].num_values - 260
    ok = f'A-1,SMAP,{n},"[[4690, 4774]]",[point],[],[],0,0,1'
    assert reference_predictions(write(tmp_path, HEADER, ok), one) == {"A-1": []}
    with pytest.raises(ValueError, match="no label row"):
        reference_predictions(write(tmp_path, HEADER, ok), {"A-2": labels["A-2"]})
    with pytest.raises(ValueError, match="No NASA results"):
        reference_predictions(write(tmp_path, HEADER, ok), {"A-1": labels["A-1"], "A-2": labels["A-2"]})
    with pytest.raises(ValueError, match="the labels say SMAP"):
        reference_predictions(write(tmp_path, HEADER, ok.replace("SMAP", "MSL")), one)
    with pytest.raises(ValueError, match="NASA scored"):
        reference_predictions(write(tmp_path, HEADER, ok.replace(f",{n},", f",{n + 1},")), one)


# ---------------------------------------------------------------- NASA's own run


def test_run_log_totals_are_the_sum_of_its_channels(cfg, rows):
    log, totals = parse_run_log(cfg["paths"]["nasa_run"] / "params.log")
    assert totals == (84, 11, 21)
    assert [c for c, _ in log] == [r.chan for r in rows]  # 82 label rows, P-2 twice
    assert log[0] == ("P-1", (2, 1, 1))


def test_bad_run_logs_raise(tmp_path):
    one = "INFO Stream # 1: A-1\nINFO TP: 1  FP: 0  FN: 2\n"
    end = "INFO True Positives: {} \nINFO False Positives: 0 \nINFO False Negatives: 2\n"
    path = tmp_path / "params.log"
    path.write_text(one + end.format(1), encoding="utf-8")
    assert parse_run_log(path) == ([("A-1", (1, 0, 2))], (1, 0, 2))
    for text, match in (
        (one + end.format(5), "not the sum"),
        (one, "final totals"),
        (one + "INFO Stream # 2: A-2\n" + end.format(1), "every channel"),
        ("", "every channel"),
    ):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            parse_run_log(path)


def test_nasa_run_is_aligned_with_raw_rows(tmp_path):
    for name in ("y_hat", "smoothed_errors"):
        (tmp_path / name).mkdir()
        np.save(tmp_path / name / "X.npy", np.zeros(40))
    sensor = np.arange(300.0)  # 300 test rows: 40 scored, 250 before and 10 after
    run = load_nasa_run(tmp_path, "X", sensor)
    assert (run.errors[0], run.errors[-1]) == (250, 289)  # y_hat[i] belongs to raw row 250 + i
    assert run.targets.shape == (40, 10)
    assert (run.targets[0, 9], run.targets[-1, 9]) == (259, 298)
    with pytest.raises(ValueError, match="does not fit"):
        load_nasa_run(tmp_path, "X", np.arange(301.0))
    with pytest.raises(FileNotFoundError):
        load_nasa_run(tmp_path, "Y", sensor)
