"""Tests for scripts/failure_cases.py: the rule that picks the three failures, on made-up alarms."""

import csv

import pytest

from scripts.failure_cases import FIELDS, METHOD, check_against_report, normal_rows_under_alarm, pick_cases
from src.dataset import ChannelLabels, Event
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
    for case in chan:
        assert value[case, "static_threshold"] == float(report["static", chan[case]]["threshold_value"])
