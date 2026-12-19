"""Tests for scripts/failure_cases.py: the rule that picks the three failures, and what is measured on them.

They use made-up alarms and scores."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.failure_cases import (
    FIELDS,
    METHOD,
    alarm_without,
    check_against_report,
    errors_around_jumps,
    normal_rows_under_alarm,
    pick_cases,
)
from src.dataset import ChannelLabels, Event
from src.thresholding import dynamic_ranges, dynamic_settings
from src.utils import load_config


def labels(**events):
    return {c: ChannelLabels(c, "SMAP", 1000, tuple(Event(a, b, "point") for a, b in e)) for c, e in events.items()}


LABELS = labels(A=[(300, 699)], B=[(300, 349), (500, 509)], C=[(400, 499)])


def test_the_longest_miss_the_longest_false_alarm_and_the_worst_flood_are_picked():
    dynamic = {"A": [(700, 720)], "B": [(345, 360), (600, 649)], "C": [(400, 410), (900, 909)]}
    static = {"A": [], "B": [(250, 260)], "C": [(250, 999)]}
    # A's event ends one row before the alarm, so it is missed. B's first event is touched.
    assert pick_cases(LABELS, dynamic, static) == [
        ("missed event", "A", (300, 699)), ("false alarm", "B", (600, 649)), ("flood", "C", None)]


def test_a_channel_is_used_only_once():
    dynamic = {"A": [(750, 999)], "B": [(300, 301), (500, 501), (600, 649)], "C": [(400, 410)]}
    static = {"A": [(250, 999)], "B": [(250, 800)], "C": [(250, 400)]}
    # A has the longest false alarm and the worst flood too, and B has the next worst flood.
    assert [(case, chan) for case, chan, _ in pick_cases(LABELS, dynamic, static)] == [
        ("missed event", "A"), ("false alarm", "B"), ("flood", "C")]


def test_no_failure_of_one_kind_is_an_error_and_not_a_made_up_case():
    nothing_missed = {"A": [(300, 300)], "B": [(300, 300), (500, 500)], "C": [(400, 400)]}
    with pytest.raises(ValueError, match="no missed event"):
        pick_cases(LABELS, nothing_missed, {c: [] for c in LABELS})


def test_only_rows_outside_every_event_count_as_normal():
    assert normal_rows_under_alarm(LABELS["B"], [(340, 359), (500, 519)]) == 10 + 10


def test_errors_are_placed_before_on_or_after_a_jump():
    # Score i belongs to sensor[i + 1]. The sensor jumps up at score 10 and down at score 20.
    sensor = np.zeros(31)
    sensor[11:21] = 1.0
    sensor[25:] = 0.1  # a change of 0.1 at score 24: neither a jump nor flat
    scores = np.full(30, 0.01)
    scores[[6, 7, 9, 10, 11, 20]] = 0.9
    at = {name: list(np.flatnonzero(mask)) for name, mask in errors_around_jumps(sensor, scores, 0.5).items()}
    assert at["jump"] == [10, 20]
    assert at["near_jump"] == [7, 8, 9, 10, 17, 18, 19, 20]
    assert at["flat"] == [i for i in range(30) if i not in (10, 20, 24)]
    assert at["big_on_jump"] == [10, 20]
    assert at["big_just_before"] == [7, 9]  # 1 to 3 rows before
    assert at["big_elsewhere"] == [6, 11]  # 4 rows before, and 1 row after
    assert at["big"] == [6, 7, 9, 10, 11, 20]


def test_a_row_between_two_jumps_is_counted_once():
    sensor = np.array([0.0, 1.0, 0.0, 0.0])  # jumps at scores 0 and 1
    at = errors_around_jumps(sensor, np.ones(3), 0.5)
    assert [int(at[k].sum()) for k in ("big_on_jump", "big_just_before", "big_elsewhere")] == [2, 0, 1]


def test_a_sensor_without_the_row_before_the_first_score_is_an_error():
    with pytest.raises(ValueError, match="need 6 sensor values"):
        errors_around_jumps(np.zeros(5), np.zeros(5), 0.5)


def test_alarms_that_differ_from_the_report_are_an_error(tmp_path):
    path = tmp_path / "per_channel.csv"
    path.write_text(f"method,threshold,chan,n_ranges,row_fp\n{METHOD},static,C,1,10\n", encoding="utf-8")
    assert check_against_report(path, "C", "static", LABELS["C"], [(490, 509)])["row_fp"] == "10"
    with pytest.raises(ValueError, match="differ"):
        check_against_report(path, "C", "static", LABELS["C"], [(490, 510)])
    with pytest.raises(ValueError, match="0 rows"):
        check_against_report(path, "C", "dynamic", LABELS["C"], [(490, 509)])


def test_the_saved_cases_agree_with_the_report():
    """The committed case file and the committed per-channel file belong to the same run."""
    results = load_config()["outputs"]["results_dir"]
    with (results / "phase7_failure_cases.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == FIELDS
    value = {(r["case"], r["measure"]): float(r["value"]) for r in rows}
    chan = {r["case"]: r["chan"] for r in rows}
    assert list(chan) == ["missed event", "false alarm", "flood"] and len(set(chan.values())) == 3
    with (results / "phase7_per_channel.csv").open(newline="", encoding="utf-8") as f:
        report = {(r["threshold"], r["chan"]): r for r in csv.DictReader(f) if r["method"] == METHOD}
    assert int(report["dynamic", chan["missed event"]]["fn"]) >= 1
    assert int(report["dynamic", chan["false alarm"]]["row_fp"]) >= value["false alarm", "alarm_rows"]
    worst = max((r for (threshold, _), r in report.items() if threshold == "static"), key=lambda r: int(r["row_fp"]))
    assert worst["chan"] == chan["flood"]
    assert int(worst["row_fp"]) == value["flood", "normal_rows_under_alarm"]
    f = {measure: v for (case, measure), v in value.items() if case == "false alarm"}
    # The alarm is its rows over the threshold, the rows between them, and the buffer on both sides.
    assert f["alarm_rows"] == f["rows_over_threshold"] + f["rows_below_threshold_between"] + 2 * f["error_buffer"]
    # Without the errors near the jumps there is no alarm, so they are what causes it.
    assert f["without_near_jumps_alarms"] == 0
    assert f["without_near_jumps_smoothed_peak"] < f["dynamic_threshold"] <= f["smoothed_peak"]
    for name in ("big_errors", "big_errors_in_alarm"):
        assert f[name] == f[f"{name}_on_jump"] + f[f"{name}_just_before"] + f[f"{name}_elsewhere"]
    for case in chan:
        assert value[case, "static_threshold"] == float(report["static", chan[case]]["threshold_value"])


# ---------------------------------------------------------------- what if some scores had been ordinary?


@pytest.fixture(scope="module")
def burst():
    """3000 low scores with one burst, the alarm it raises, and a sensor that keeps the sensor check on."""
    cfg = load_config()
    n, window = 3000, cfg["data"]["window"]
    rng = np.random.default_rng(0)
    test = 0.1 + 0.01 * rng.random(n)
    is_burst = np.zeros(n, dtype=bool)
    is_burst[2300:2340] = True
    test[is_burst] = 1.0
    sensor = rng.uniform(-1, 1, n)
    inp = SimpleNamespace(window=window, labels={"X": ChannelLabels("X", "SMAP", n + window, ())},
                          sensor=lambda chan: {"X": sensor}[chan])
    result = dynamic_ranges(test, dynamic_settings(cfg), first_row=window, n_rows=n + window, sensor=sensor)
    (alarm,) = result.ranges
    assert alarm[0] - window <= 2300 and 2340 <= alarm[1] - window  # the burst is what raises it
    return cfg, inp, test, is_burst, alarm, result


def test_without_the_scores_that_cause_it_the_alarm_is_gone(burst):
    cfg, inp, test, is_burst, alarm, result = burst
    peak, still = alarm_without(cfg, inp, "X", test, is_burst, alarm)
    assert still == 0
    assert 0.1 < peak < 0.11  # only ordinary scores are left
    assert result.smoothed.max() > 0.4  # before that the peak was far higher


def test_leaving_out_other_scores_keeps_the_alarm(burst):
    cfg, inp, test, is_burst, alarm, result = burst
    after = np.zeros(len(test), dtype=bool)
    after[alarm[1] - inp.window + 1 :] = True
    for left_out in (np.zeros(len(test), dtype=bool), after):  # nothing, or only scores after the alarm
        peak, still = alarm_without(cfg, inp, "X", test, left_out, alarm)
        assert still == 1
        assert peak == result.smoothed.max()  # smoothing looks back only, so later scores cannot change it


def test_only_alarms_that_touch_the_range_are_counted(burst):
    cfg, inp, test, is_burst, alarm, _ = burst
    peak, still = alarm_without(cfg, inp, "X", test, np.zeros(len(test), dtype=bool), (1000, 1100))
    assert still == 0 and peak < 0.11  # the alarm is elsewhere, and so is its peak
