"""Tests for scripts/rescore_starters.py and its saved result."""

import csv

from scripts.rescore_starters import SETTINGS, changed_alarms
from src.model import MODELS
from src.utils import load_config


def test_changed_alarms_counts_ranges_that_only_one_side_has():
    assert changed_alarms([(1, 5), (9, 9)], [(1, 5), (9, 9)]) == 0
    assert changed_alarms([(1, 5)], []) == 1
    assert changed_alarms([(1, 5), (9, 9)], [(1, 6), (9, 9)]) == 2  # the moved one, once per side


def test_the_saved_result_covers_all_ten_models_and_the_alarms_of_the_report():
    cfg = load_config()
    results = cfg["outputs"]["results_dir"]
    with (results / "phase7_starters_rescored.csv").open(newline="", encoding="utf-8") as f:
        rows = {(r["model"], r["chan"]): r for r in csv.DictReader(f)}
    assert set(rows) == {(m, c) for m in MODELS for c in cfg["starter_channels"]}
    assert {(r["trained_on"], r["scored_again_on"]) for r in rows.values()} == {("cuda", "cpu")}
    with (results / "phase7_per_channel.csv").open(newline="", encoding="utf-8") as f:
        report = {(r["method"], r["threshold"], r["chan"]): r for r in csv.DictReader(f)}
    for (model, chan), row in rows.items():
        for threshold in ("static", "dynamic"):
            assert threshold in SETTINGS
            assert row[f"{threshold}_alarms"] == report[model, threshold, chan]["n_ranges"]
        assert row["test_rows"] == report[model, "static", chan]["rows_scored"]
