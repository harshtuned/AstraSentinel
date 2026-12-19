"""Tests for src/export_replay.py and the committed files in results/replay/.

The committed files are checked against the labels, the per-channel results file and a second run of the
thresholds, which needs no model and no data folder. The export itself runs on the small made-up
channels of test_full_run.py, in tmp_path.
"""

import copy

import numpy as np
import pytest

from src import export_replay
from src.baselines import score_ranges
from src.compare import SAVED_METHODS, THRESHOLDS
from src.dataset import parse_labels
from src.export_replay import (
    NEVER,
    REPLAY_DIR,
    dynamic_alarm_known_at,
    export,
    folder_bytes,
    replay_channels,
    smoothed_known_at,
    static_alarm_known_at,
)
from src.full_run import build_report, full_config, write_report
from src.model import MODELS
from src.thresholding import (
    dynamic_ranges,
    dynamic_settings,
    flagged_rows,
    join_rows,
    smooth_scores,
    static_ranges,
)
from src.train import load_saved_scores, read_rows, write_rows
from src.utils import load_config
from tests.test_full_run import full, laptop, small  # noqa: F401 (fixtures)
from tests.test_train import quiet

W = 250
CHANNELS = ["A-4", "P-1", "T-1", "C-1", "D-14", "A-9", "E-13", "D-5"]


@pytest.fixture(scope="module")
def cfg():
    return full_config(load_config())


@pytest.fixture(scope="module")
def folder(cfg):
    return cfg["outputs"]["results_dir"] / REPLAY_DIR


@pytest.fixture(scope="module")
def packs(folder):
    out = {}
    for chan in CHANNELS:
        with np.load(folder / f"{chan}.npz") as z:
            out[chan] = {k: z[k] for k in z.files}
    return out


@pytest.fixture(scope="module")
def labels(cfg):
    return parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)


@pytest.fixture(scope="module")
def report(cfg):
    rows = read_rows(cfg["outputs"]["results_dir"] / "phase7_per_channel.csv")
    return {(r["method"], r["threshold"], r["chan"]): r for r in rows}


def pairs(array):
    return [tuple(int(x) for x in pair) for pair in array]


def float32_limit(pack, method):
    """The static threshold, rounded like the replay scores.

    On D-14 hundreds of test rows score exactly the threshold, so they raise no alarm. Rounding only the
    scores would move some of these ties over it. With both sides rounded, a tie stays a tie."""
    return float(np.float32(pack[f"{method}_static_threshold"]))


def sensor_for_check(cfg, pack, method):
    return pack["sensor"][W:] if method in cfg["threshold"]["dynamic"]["sensor_check"] else None


# ---------------------------------------------------------------- the committed files


def test_the_folder_holds_the_five_starters_and_the_three_failure_cases_under_5_mb(cfg, folder):
    assert replay_channels(cfg) == CHANNELS
    assert sorted(p.name for p in folder.iterdir()) == sorted(f"{c}.npz" for c in CHANNELS)
    assert folder_bytes(folder) < 5_000_000


@pytest.mark.parametrize("chan", CHANNELS)
def test_every_array_has_one_value_per_scored_row(packs, labels, chan):
    pack, n = packs[chan], labels[chan].num_values - W
    assert int(pack["window"]) == W and len(pack["sensor"]) == n + W
    assert pairs(pack["events"]) == [(ev.start, ev.end) for ev in labels[chan].events]
    per_row = ["dynamic_threshold_known_at", "smoothed_known_at"]
    for m in SAVED_METHODS:
        per_row += [f"{m}_{k}" for k in ("scores", "smoothed", "dynamic_threshold", "dynamic_threshold_low",
                                         "static_alarm_known_at", "dynamic_alarm_known_at")]
        assert pack[f"{m}_static_threshold"].dtype == np.float64  # exactly the value of the results file
    assert all(pack[k].shape == (n,) for k in per_row)
    floats = [k for k in pack if pack[k].dtype.kind == "f" and not k.endswith("static_threshold")]
    assert {pack[k].dtype for k in floats} == {np.dtype("float32")}


@pytest.mark.parametrize("chan", CHANNELS)
def test_replay_scores_are_the_scores_of_the_full_run(cfg, packs, chan):
    """Equal to the last bit, after rounding the full run's scores to float32.

    The sensor is rounded to float32 in the same way. The next test checks it."""
    if not cfg["outputs"]["scores_dir"].is_dir():
        pytest.skip("the full run's scores are too large for the repo, so a fresh clone does not have them")
    for method in SAVED_METHODS:
        saved = load_saved_scores(cfg, method, chan)
        assert int(saved["test_first_row"]) == W
        assert np.array_equal(packs[chan][f"{method}_scores"], saved["test_scores"].astype(np.float32))


@pytest.mark.parametrize("chan", CHANNELS)
def test_the_sensor_is_column_0_of_the_test_file(cfg, packs, chan):
    raw = np.load(cfg["paths"]["data_dir"] / "test" / f"{chan}.npy")[:, 0]
    assert np.array_equal(packs[chan]["sensor"], raw.astype(np.float32))


@pytest.mark.parametrize("chan", CHANNELS)
def test_replay_ranges_give_the_counts_of_the_results_file(packs, labels, report, chan):
    for method in SAVED_METHODS:
        for threshold in THRESHOLDS:
            row = report[method, threshold, chan]
            ranges = pairs(packs[chan][f"{method}_{threshold}_ranges"])
            ev, rw = score_ranges(labels[chan], ranges, W)
            here = (len(ranges), ev.tp, ev.fp, ev.fn, rw.tp, rw.fp, rw.fn, rw.tn)
            assert here == tuple(row[k] for k in ("n_ranges", "tp", "fp", "fn", "row_tp", "row_fp", "row_fn", "row_tn"))
        assert float(packs[chan][f"{method}_static_threshold"]) == report[method, "static", chan]["threshold_value"]


@pytest.mark.parametrize("chan", CHANNELS)
def test_replay_scores_give_the_replay_ranges_again(cfg, packs, chan):
    """Works in a fresh clone too, and ties the committed scores to the committed results."""
    pack = packs[chan]
    for method in SAVED_METHODS:
        scores, limit = pack[f"{method}_scores"], float32_limit(pack, method)
        assert static_ranges(scores, limit, first_row=W, join_gap=10) == pairs(pack[f"{method}_static_ranges"])
        again = dynamic_ranges(scores, dynamic_settings(cfg), first_row=W, n_rows=len(pack["sensor"]),
                               sensor=sensor_for_check(cfg, pack, method))
        assert again.ranges == pairs(pack[f"{method}_dynamic_ranges"])
        assert np.allclose(again.smoothed, pack[f"{method}_smoothed"], rtol=1e-5, atol=1e-7)
        assert np.allclose(again.upper, pack[f"{method}_dynamic_threshold"], rtol=1e-4, atol=1e-6, equal_nan=True)
        assert np.allclose(again.lower, pack[f"{method}_dynamic_threshold_low"], rtol=1e-4, atol=1e-6, equal_nan=True)


def test_the_failure_cases_of_the_report_are_in_the_files(cfg, packs):
    rows = read_rows(cfg["outputs"]["results_dir"] / "phase7_failure_cases.csv")
    value = {(r["chan"], r["measure"]): r["value"] for r in rows}
    alarm = (value["E-13", "alarm_start"], value["E-13", "alarm_end"])
    assert alarm == (1315, 1683) and alarm in pairs(packs["E-13"]["lstm_dynamic_ranges"])
    event = (value["A-9", "event_start"], value["A-9", "event_end"])
    assert event in pairs(packs["A-9"]["events"])
    assert not any(a <= event[1] and event[0] <= b for a, b in pairs(packs["A-9"]["lstm_dynamic_ranges"]))
    assert pairs(packs["D-5"]["lstm_static_ranges"]) == [(250, 7627)]  # the whole scored file


# ---------------------------------------------------------------- known at


def test_rows_between_two_flagged_rows_are_known_at_the_second_one():
    flagged = np.array([300, 305, 315, 326])
    ranges = join_rows(flagged, 10)
    assert ranges == [(300, 315), (326, 326)]
    known = static_alarm_known_at(flagged, ranges, 250, 100)
    assert known[50] == 300  # row 300: at once
    assert set(known[51:56]) == {305} and set(known[56:66]) == {315}
    assert known[76] == 326
    assert (np.delete(known, [*range(50, 66), 76]) == NEVER).all()


def test_dynamic_alarm_rows_are_known_at_the_last_row_their_decision_used():
    last_used = np.array([-1, 4, 4, 4, 4, 9, 9, 9, 9, 9])
    known = dynamic_alarm_known_at(last_used, [(103, 106)], 100)
    assert known.tolist() == [NEVER] * 3 + [104, 104, 109, 109] + [NEVER] * 3
    with pytest.raises(ValueError, match="no window decided"):
        dynamic_alarm_known_at(last_used, [(100, 101)], 100)


def batch_end(row: int, n_scores: int) -> int:
    """Last raw row of the batch that decides about `row`, worked out here without the code's own windows.

    The first window is 2100 scores long, or the whole file if that is shorter. After it come batches of
    70. The last batch is the last 70 scores of the file."""
    last = W + n_scores - 1
    if n_scores < 2100 + 70 or row > last - 70:
        return last
    return max(W + 2100 - 1, W + ((row - W) // 70 + 1) * 70 - 1)


@pytest.mark.parametrize("chan", CHANNELS)
def test_a_static_range_is_known_at_its_first_row_and_a_dynamic_one_after_its_batch(packs, chan):
    pack = packs[chan]
    n = len(pack["sensor"]) - W
    for method in SAVED_METHODS:
        static = pack[f"{method}_static_ranges"]
        assert np.array_equal(pack[f"{method}_static_known_at"], static[:, 0])
        dynamic, known = pairs(pack[f"{method}_dynamic_ranges"]), pack[f"{method}_dynamic_known_at"]
        assert known.tolist() == [batch_end(start, n) for start, _ in dynamic]
        per_row = pack[f"{method}_dynamic_alarm_known_at"]
        alarm_rows = {r for start, end in dynamic for r in range(start, end + 1)}
        assert {W + int(i) for i in np.flatnonzero(per_row != NEVER)} == alarm_rows
        assert all(per_row[r - W] == batch_end(r, n) for r in alarm_rows)


def alarms_known_by(pack, name, cursor):
    known = pack[f"{name}_alarm_known_at"]
    return set((W + np.flatnonzero((known != NEVER) & (known <= cursor))).tolist())


def rows_of(ranges):
    return {r for start, end in ranges for r in range(start, end + 1)}


@pytest.mark.parametrize("chan", ["T-1", "C-1", "D-14"])
def test_static_alarms_known_at_a_row_are_those_of_the_file_cut_off_there(packs, chan):
    """The real question: what would a monitor have shown if the file had ended at this row?"""
    pack = packs[chan]
    for method in SAVED_METHODS:
        scores, limit = pack[f"{method}_scores"], float32_limit(pack, method)
        for cursor in range(W, len(pack["sensor"]), 97):
            cut = static_ranges(scores[: cursor - W + 1], limit, first_row=W, join_gap=10)
            assert alarms_known_by(pack, f"{method}_static", cursor) == rows_of(cut)


@pytest.mark.parametrize("chan", ["T-1", "E-13", "D-14"])
def test_dynamic_alarms_known_at_a_row_do_not_depend_on_later_rows(cfg, packs, chan):
    """Everything after a batch is replaced by high scores. What was known by then must stay the same."""
    pack, s = packs[chan], dynamic_settings(cfg)
    n_rows = len(pack["sensor"])
    for method in SAVED_METHODS:
        for at in sorted(set(pack[f"{method}_dynamic_known_at"].tolist())):
            scores = pack[f"{method}_scores"].astype(np.float64)
            sensor = sensor_for_check(cfg, pack, method)
            scores[at - W + 1 :] = 3 * scores.max() + 1 - scores[at - W + 1 :]
            if sensor is not None:
                sensor = sensor.copy()
                sensor[at - W + 1 :] *= -5
            found = rows_of(dynamic_ranges(scores, s, first_row=W, n_rows=n_rows, sensor=sensor).ranges)
            decided = W + np.flatnonzero((pack["dynamic_threshold_known_at"] != NEVER)
                                         & (pack["dynamic_threshold_known_at"] <= at))
            assert found & set(decided.tolist()) == alarms_known_by(pack, f"{method}_dynamic", at)


def test_a_smoothed_score_is_known_when_no_later_score_can_change_it(cfg):
    s = dynamic_settings(cfg)
    x = np.random.default_rng(0).random(1200)
    known = smoothed_known_at(len(x), s, W)
    base = smooth_scores(x, s)
    for at in (W + 498, W + 499, W + 800):
        later = x.copy()
        later[at - W + 1 :] += 1.0
        same = smooth_scores(later, s) == base
        assert np.array_equal(same, known <= at)
    assert (smoothed_known_at(300, s, W)[:250] == W + 299).all()  # a file shorter than 2 x 250 scores


# ---------------------------------------------------------------- the export, on made-up channels


@pytest.fixture
def finished(full):  # noqa: F811
    """A finished run with its report, so that the export has everything it needs."""
    cfg, channels = full
    write_report(cfg, build_report(cfg, channels))
    return cfg, channels


def test_export_copies_the_full_run_and_not_the_laptop_scores(finished, laptop):  # noqa: F811
    cfg, channels = finished
    out = export(cfg, channels, quiet)
    assert sorted(p.name for p in out.iterdir()) == ["X-1.npz", "X-2.npz"]
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    checked, n_dynamic = cfg["threshold"]["dynamic"]["sensor_check"], 0
    for chan in channels:
        with np.load(out / f"{chan}.npz") as z:
            pack = {k: z[k] for k in z.files}
        assert int(pack["window"]) == 50 and len(pack["sensor"]) == len(pack["lstm_scores"]) + 50
        for method in SAVED_METHODS:
            full_scores = load_saved_scores(cfg, method, chan)["test_scores"]
            assert np.array_equal(pack[f"{method}_scores"], full_scores.astype(np.float32))
            limit = float(pack[f"{method}_static_threshold"])
            flagged = flagged_rows(full_scores, limit, first_row=50)
            assert pairs(pack[f"{method}_static_ranges"]) == join_rows(flagged, 10)
            d = dynamic_ranges(full_scores, dynamic_settings(cfg), first_row=50, n_rows=len(pack["sensor"]),
                               sensor=pack["sensor"][50:] if method in checked else None)
            for name, array in (("smoothed", d.smoothed), ("dynamic_threshold", d.upper),
                                ("dynamic_threshold_low", d.lower)):
                assert np.array_equal(pack[f"{method}_{name}"], array.astype(np.float32), equal_nan=True), name
            assert pairs(pack[f"{method}_dynamic_ranges"]) == d.ranges
            assert pack[f"{method}_dynamic_known_at"].tolist() == [50 + d.last_used[a - 50] for a, _ in d.ranges]
            n_dynamic += len(d.ranges)
            if method in MODELS and chan == "X-1":  # the laptop trained this channel too
                theirs = load_saved_scores(laptop, method, chan)["test_scores"]
                assert not np.array_equal(pack[f"{method}_scores"], theirs.astype(np.float32))
    assert n_dynamic > 0  # or the dynamic part was never tested
    export(cfg, channels, quiet)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first  # a second run changes nothing


def test_export_stops_when_the_results_file_says_something_else(finished):
    cfg, channels = finished
    path = cfg["outputs"]["results_dir"] / "phase7_per_channel.csv"
    rows = read_rows(path)
    for method, threshold, field in (("lstm", "static", "n_ranges"), ("pca", "dynamic", "row_fp"),
                                     ("cnn", "static", "threshold_value")):
        wrong = copy.deepcopy(rows)
        (row,) = [r for r in wrong if (r["method"], r["threshold"], r["chan"]) == (method, threshold, "X-2")]
        row[field] += 1
        write_rows(path, wrong)
        with pytest.raises(ValueError, match=rf"{method} {threshold} X-2 differs from .* in \['{field}'\]"):
            export(cfg, channels, quiet)
    write_rows(path, [r for r in rows if r["chan"] != "X-2"])
    with pytest.raises(ValueError, match="0 rows for isolation_forest static X-2"):
        export(cfg, channels, quiet)
    assert not (cfg["outputs"]["results_dir"] / REPLAY_DIR).exists()  # nothing half-written


def test_export_refuses_models_that_are_not_from_the_gpu_run(finished, laptop):  # noqa: F811
    _, channels = finished
    with pytest.raises(ValueError, match="none from the laptop"):
        export(laptop | {"outputs": laptop["outputs"] | {"full_run_dir": laptop["outputs"]["results_dir"]}},
               ["X-1"], quiet)


def test_export_stops_at_5_mb_and_at_files_of_other_channels(finished, monkeypatch):
    cfg, channels = finished
    monkeypatch.setattr(export_replay, "MAX_BYTES", 10_000)
    with pytest.raises(ValueError, match="must stay under"):
        export(cfg, channels, quiet)
    with pytest.raises(ValueError, match=r"files of no replay channel: \['X-2.npz'\]"):
        export(cfg, ["X-1"], quiet)
