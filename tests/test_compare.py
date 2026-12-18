"""Tests for src/compare.py: every detector goes through both thresholds in the same way.

They use made-up scores on the real starter channels, so they need neither saved scores nor
checkpoints, and nothing is written.
"""

import copy

import numpy as np
import pytest

from src.baselines import markdown_table, score_ranges, static_detect
from src.compare import (
    CHANCE_COLUMNS,
    Inputs,
    check_static_is_unchanged,
    load_inputs,
    random_detector_scores,
    run_detector,
)
from src.thresholding import dynamic_ranges, dynamic_settings
from src.utils import load_config


@pytest.fixture(scope="module")
def cfg():
    cfg = load_config()
    cfg["starter_channels"] = ["T-1", "C-1"]
    cfg["chance_test"]["n_shifts"] = 50
    return cfg


@pytest.fixture(scope="module")
def inp(cfg) -> Inputs:
    return load_inputs(cfg)


@pytest.fixture(scope="module")
def scores(inp):
    """Small noise, plus a burst inside the first labelled event of each channel."""
    out = {}
    for k, chan in enumerate(inp.channels):
        rng = np.random.default_rng(k)
        val, test = (0.01 * rng.random(len(part)) for part in (inp.rows[chan].val, inp.rows[chan].test))
        first = inp.labels[chan].events[0].start + 20 - inp.window
        test[first : first + 60] = 1.0
        out[chan] = (val, test)
    return out


def test_config_uses_the_sensor_check_for_the_deep_models_only(cfg):
    assert cfg["threshold"]["dynamic"]["sensor_check"] == ["lstm", "cnn"]
    assert load_config()["chance_test"] == {"n_shifts": 1000, "seed": 42}


def test_sensor_is_column_0_of_the_scored_rows(cfg, inp):
    raw = np.load(cfg["paths"]["data_dir"] / "test" / "T-1.npy")[:, 0]
    assert np.allclose(inp.sensor("T-1"), raw[250:], atol=1e-6)


@pytest.mark.parametrize("method, checked", [("pca", False), ("last_value", False), ("lstm", True), ("cnn", True)])
def test_detectors_get_the_thresholds_of_the_config(cfg, inp, scores, method, checked):
    _, static = run_detector(cfg, inp, method, "static", scores)
    _, dynamic = run_detector(cfg, inp, method, "dynamic", scores)
    for chan, st, dy in zip(inp.channels, static, dynamic, strict=True):
        val, test = scores[chan]
        value, ranges = static_detect(cfg, val, test, 250)
        assert st["threshold_value"] == value
        ev, rw = score_ranges(inp.labels[chan], ranges, 250)
        assert (st["tp"], st["fp"], st["row_tp"], st["row_fp"]) == (ev.tp, ev.fp, rw.tp, rw.fp)
        sensor = inp.sensor(chan) if checked else None
        expected = dynamic_ranges(test, dynamic_settings(cfg), first_row=250, sensor=sensor)
        ev, rw = score_ranges(inp.labels[chan], expected.ranges, 250)
        assert (dy["n_ranges"], dy["tp"], dy["row_tp"]) == (len(expected.ranges), ev.tp, rw.tp)
        assert dy["tp"] >= 1  # the burst is found


def test_sensor_check_can_change_the_result(cfg, inp, scores):
    tiny = {c: (val * 0.04, test * 0.04) for c, (val, test) in scores.items()}  # errors up to 0.04
    assert run_detector(cfg, inp, "last_value", "dynamic", tiny)[0]["tp"] >= 1
    assert run_detector(cfg, inp, "lstm", "dynamic", tiny)[0]["tp"] == 0
    assert run_detector(cfg, inp, "lstm", "dynamic", tiny, sensor_check=False)[0]["tp"] >= 1


def test_dynamic_threshold_ignores_validation_scores_and_labels(cfg, inp, scores):
    other = {c: (np.full_like(val, 9.0), test) for c, (val, test) in scores.items()}
    assert run_detector(cfg, inp, "pca", "dynamic", other) == run_detector(cfg, inp, "pca", "dynamic", scores)


def test_unknown_threshold_raises(cfg, inp, scores):
    with pytest.raises(ValueError, match="threshold must be one of"):
        run_detector(cfg, inp, "pca", "both", scores)


def test_random_scores_are_the_ones_of_phase_4(inp):
    a = random_detector_scores(inp, 3)
    rng = np.random.default_rng(3)  # one generator per seed, channels in order, validation first
    for chan in inp.channels:
        assert np.array_equal(a[chan][0], rng.random(len(inp.rows[chan].val)))
        assert np.array_equal(a[chan][1], rng.random(len(inp.rows[chan].test)))


def test_static_rows_must_match_the_earlier_table(cfg, inp, scores):
    row, _ = run_detector(cfg, inp, "pca", "static", scores)
    check_static_is_unchanged([row], [copy.deepcopy(row)])
    with pytest.raises(ValueError, match="differ from Phase 5 in .*'fp'"):
        check_static_is_unchanged([row], [{**row, "fp": row["fp"] + 1}])
    with pytest.raises(ValueError, match="no single Phase 5 row"):
        check_static_is_unchanged([row], [])


def test_table_has_the_chance_columns(cfg, inp, scores):
    row, _ = run_detector(cfg, inp, "pca", "dynamic", scores)
    header, line, body = markdown_table([row], CHANCE_COLUMNS).splitlines()
    assert "| Row F1 by chance | Chance percentile | Flooded channels |" in header
    assert header.count("|") == line.count("|") == body.count("|")
    assert f"{row['chance_percentile']:.1f}" in body
