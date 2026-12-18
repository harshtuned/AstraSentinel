"""Tests for the dynamic threshold in src/thresholding.py, the port of telemanom's method.

Small cases are worked out by hand. The last part feeds NASA's own predictions through the
port and compares it with the smoothed errors, ranges and counts NASA saved.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import src.thresholding as thresholding
from src.compare import check_nasa_run, first_score_that_can_alarm, look_ahead_row, measure_look_ahead
from src.dataset import parse_labels
from src.reference import load_reference_rows
from src.thresholding import (
    DynamicSettings,
    count_windows,
    dynamic_ranges,
    dynamic_settings,
    ewma,
    find_z,
    prune_ranges,
    _alarms_above,
    rows_to_ignore,
    smooth_scores,
    window_layout,
)
from src.utils import load_config

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def s(cfg):
    return dynamic_settings(cfg)


def noisy(n, seed=0, level=0.1):
    """Positive scores with a little noise and no anomaly."""
    return level + 0.01 * np.random.default_rng(seed).random(n)


def run(x, s, first_row=250, **options):
    """The dynamic threshold on scores that run from first_row to the end of the file."""
    return dynamic_ranges(x, s, first_row=first_row, n_rows=first_row + len(x), **options)


# ---------------------------------------------------------------- settings and licence


def test_settings_are_telemanoms(s):
    assert (s.batch_size, s.window_batches, s.smoothing, s.history) == (70, 30, 0.05, 250)
    assert (s.z_min, s.z_max, s.z_step, s.max_ranges, s.max_share) == (2.5, 12.0, 0.5, 5, 0.5)
    assert (s.error_buffer, s.prune, s.sensor_share) == (100, 0.13, 0.05)
    assert (s.forecast_steps, s.short_below, s.shorter_below) == (10, 2500, 1800)
    assert s.span == 105


def test_bad_settings_raise(s):
    good = s.__dict__
    for bad in ({"batch_size": 0}, {"prune": 0}, {"z_min": 12.0}, {"error_buffer": 1.5}, {"shorter_below": 3000}):
        with pytest.raises(ValueError):
            DynamicSettings(**{**good, **bad})


def test_telemanoms_licence_is_in_the_ported_file():
    source = Path(thresholding.__file__).read_text(encoding="utf-8")
    licence = (FIXTURES / "telemanom_LICENSE.txt").read_text(encoding="utf-8")
    for line in filter(None, (line.strip() for line in licence.splitlines())):
        assert line in source


# ---------------------------------------------------------------- smoothing


def test_ewma_is_a_weighted_mean_of_the_past():
    x = np.random.default_rng(0).random(60)
    a = 2 / (9 + 1)
    for i in (0, 1, 7, 59):
        weights = (1 - a) ** np.arange(i, -1, -1)
        assert ewma(x, 9)[i] == pytest.approx((weights * x[: i + 1]).sum() / weights.sum(), rel=1e-12)
    changed = x.copy()
    changed[30:] = 5
    assert np.array_equal(ewma(changed, 9)[:30], ewma(x, 9)[:30])  # no later value is used
    assert (ewma(np.full(500, 0.3), 105) == 0.3).all()  # a constant stays exactly constant


def test_start_is_replaced_by_the_mean_of_the_first_500(s):
    x = np.random.default_rng(1).random(1000)
    plain = ewma(x, 105)
    out = smooth_scores(x, s)
    assert (out[:250] == plain[:500].mean()).all()
    assert np.array_equal(out[250:], plain[250:])
    assert np.array_equal(smooth_scores(x, s, average_start=False), plain)


# ---------------------------------------------------------------- windows


@pytest.mark.parametrize("n, later", [(1, 0), (300, 0), (2014, 0), (2100, 0), (2169, 0), (2170, 1), (7830, 81)])
def test_number_of_windows(n, later):
    assert count_windows(n, 70, 30) == later


def test_layout_of_a_long_and_a_short_channel(s):
    long = window_layout(7830, 8080, s)
    assert long[:2] == [(0, 2100, 500), (70, 2170, 2100)]
    # The last window runs to the end of the file but decides about 70 rows only, so the 60
    # rows between it and the window before are decided by none.
    assert long[-2:] == [(5600, 7700, 7630), (5670, 7830, 7760)]
    assert window_layout(2014, 2264, s) == [(0, 2014, 250)]


@pytest.mark.parametrize("n_rows, ignored", [(2059, 0), (2060, 250), (2759, 250), (2760, 500)])
def test_rows_ignored_at_the_start(s, n_rows, ignored):
    # The limits are 1800 and 2500 rows that telemanom scores, which is the file length minus 260.
    assert rows_to_ignore(n_rows, s) == ignored


def test_every_file_skips_as_many_rows_as_in_telemanom(cfg, s):
    # num_scored is NASA's own count, read from the published results.
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)
    for ref in load_reference_rows(cfg["paths"]["nasa_results"]):
        expected = 0 if ref.num_scored < 1800 else 250 if ref.num_scored < 2500 else 500
        n_rows = labels[ref.chan].num_values
        assert rows_to_ignore(n_rows, s) == expected, ref.chan
        assert window_layout(n_rows - 250, n_rows, s)[0][2] == expected, ref.chan


def test_c2_skips_no_rows_although_we_score_1801(cfg, s):
    n_rows = parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)["C-2"].num_values
    assert (n_rows - 250, n_rows - 260) == (1801, 1791)  # our count and telemanom's: on either side of 1800
    x = noisy(1801)
    assert (run(x, s).last_used == 1800).all()  # every score is decided, from the first one on
    x[300:360] = 1.0  # raw rows 550 to 609, with a buffer that reaches back before row 500
    ((start, end),) = run(x, s).ranges
    assert start < 500 and end > 609


def test_sixteen_labelled_channels_get_one_window(cfg, s):
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)
    short = [c for c, info in labels.items() if info.num_values - 250 < 2100]
    assert len(short) == 16 and "C-1" in short
    assert all(len(window_layout(labels[c].num_values - 250, labels[c].num_values, s)) == 1 for c in short)


# ---------------------------------------------------------------- one window


def test_find_z_takes_the_highest_z_on_a_tie(s):
    # One clear spike: every z up to the spike removes the same rows, and telemanom's ">="
    # moves on to the later candidate. The spike is 31.6 std above the mean, so that is 11.5.
    e = np.full(1000, 0.1)
    e[500] = 10.0
    assert find_z(e, e.mean(), e.std(), s) == 11.5


def test_find_z_falls_back_to_12_when_no_candidate_is_allowed(s):
    flat = noisy(1000)
    assert flat.max() < flat.mean() + 2.5 * flat.std()
    assert find_z(flat, flat.mean(), flat.std(), s) == 12.0
    many = np.full(2100, 0.1)  # six ranges at every threshold: more than the 5 allowed
    many[[100, 450, 800, 1150, 1500, 1850]] = 1.0
    assert find_z(many, many.mean(), many.std(), s) == 12.0


@pytest.mark.parametrize("gap, z", [(199, 11.5), (200, 12.0)])
def test_find_z_counts_ranges_with_99_rows_on_each_side(s, gap, z):
    # Six spikes. 199 rows apart, 99 rows on each side just touch: one range, so it is allowed.
    # 200 rows apart, one row is left between them: six ranges, more than the 5 allowed.
    e = np.full(3000, 0.1)
    e[500 + gap * np.arange(6)] = 1.0
    assert find_z(e, e.mean(), e.std(), s) == z


def raised(k, n=3000):
    """n scores of 0.1, with k neighbours raised to 1.0. Those are sqrt((n - k) / k) std above the mean."""
    e = np.full(n, 0.1)
    e[1000 : 1000 + k] = 1.0
    return e


@pytest.mark.parametrize("k, height, z", [
    (420, 2.478, 12.0),  # below the lowest candidate, so none qualifies
    (411, 2.510, 2.5),
    (305, 2.973, 2.5),
    (290, 3.057, 3.0),
    (230, 3.470, 3.0),
    (220, 3.555, 3.5),
])
def test_z_candidates_start_at_2_5_and_go_up_in_steps_of_0_5(s, k, height, z):
    # Every z below the height removes the same rows, so the highest candidate below it wins.
    e = raised(k)
    assert (1.0 - e.mean()) / e.std() == pytest.approx(height, abs=5e-4)
    assert find_z(e, e.mean(), e.std(), s) == z


@pytest.mark.parametrize("k, change, z", [(420, {"z_min": 2.0}, 2.0), (411, {"z_min": 2.6}, 12.0),
                                          (230, {"z_step": 0.25}, 3.25)])
def test_z_candidates_follow_the_settings(s, k, change, z):
    e = raised(k)
    assert find_z(e, e.mean(), e.std(), replace(s, **change)) == z


def test_alarms_reach_100_rows_to_each_side(s):
    e = np.full(1000, 0.1)
    e[500:503] = 1.0
    nothing_before = np.zeros(1000, dtype=bool)
    alarm, _ = _alarms_above(e, 0.5, -np.inf, 0, nothing_before, s)
    assert np.flatnonzero(alarm).tolist() == list(range(400, 603))
    alarm, _ = _alarms_above(e, 0.5, -np.inf, 0, nothing_before, replace(s, error_buffer=30))
    assert np.flatnonzero(alarm).tolist() == list(range(470, 533))
    alarm, _ = _alarms_above(e, 0.5, -np.inf, 450, nothing_before, s)  # rows before 450 are already decided
    assert np.flatnonzero(alarm).tolist() == list(range(450, 603))


def test_the_buffer_in_a_whole_file(s):
    # 1500 scores: one window over the whole file, so no batch border cuts the buffer.
    x = noisy(1500)
    x[900:930] = 1.0
    out = run(x, s)
    over = np.flatnonzero(out.smoothed >= out.upper)
    assert out.ranges == [(250 + over[0] - 100, 250 + over[-1] + 100)]


@pytest.mark.parametrize("rest_max, kept", [(0.86, True), (0.88, False)])
def test_a_peak_must_stand_13_percent_above_the_rest(s, rest_max, kept):
    # A peak of 1.0: the step to 0.86 is 14% and to 0.88 it is 12%.
    e = np.zeros(50)
    e[20] = 1.0
    assert prune_ranges([(18, 22)], e, rest_max, s.prune) == ([(18, 22)] if kept else [])


def test_the_prune_setting_decides_about_a_whole_file(s):
    x = noisy(1500, level=1.0)
    x[900:930] = 1.6
    step = run(x, s).largest_step
    assert 0 < step < 1
    assert run(x, replace(s, prune=step * 0.99)).ranges
    assert run(x, replace(s, prune=step)).ranges  # a step of exactly p is enough
    assert run(x, replace(s, prune=step * 1.01)).ranges == []


def test_pruning_by_hand():
    e = np.zeros(50)
    e[5], e[15], e[25] = 1.0, 0.6, 0.55
    ranges = [(4, 6), (14, 16), (24, 26)]
    # 1.0 -> 0.6 is a 40% step. 0.6 -> 0.55 is 8% and 0.55 -> 0.5 is 9%: both too small.
    assert prune_ranges(ranges, e, 0.5, 0.13) == [(4, 6)]
    # A large last step clears the earlier marks, so everything stays.
    assert prune_ranges(ranges, e, 0.1, 0.13) == ranges
    # No step is large enough: everything goes.
    e[5] = 0.62
    assert prune_ranges(ranges, e, 0.5, 0.13) == []


# ---------------------------------------------------------------- whole channel


def test_a_burst_and_a_dip_are_found_at_the_right_rows(s):
    for level in (0.5, 0.0):  # unusually high, then unusually low scores
        x = noisy(6000)
        x[3000:3100] = level
        ranges = run(x, s).ranges
        assert any(a <= 3250 + 99 and b >= 3250 for a, b in ranges)
        assert all(a >= 3250 - 100 for a, _ in ranges)
        shifted = run(x, s, first_row=0).ranges
        assert [(a + 250, b + 250) for a, b in shifted] == ranges


def test_no_alarm_without_an_anomaly_or_in_rows_it_never_decides(s):
    assert run(noisy(6000), s).ranges == []
    x = noisy(6000)
    x[100:150] = 1.0  # inside the 500 skipped rows
    assert all(a >= 250 + 500 for a, _ in run(x, s).ranges)


def test_later_alarms_start_on_a_batch_border(s):
    x = noisy(6000)
    x[3030:3060] = 1.0  # the batch of scores 3010..3079 starts 20 rows before the burst
    ((start, _),) = run(x, s, first_row=0).ranges
    assert start == 3010


def test_flat_scores_raise_no_alarm(s):
    for n in (1000, 2014, 6000):
        for value in (0.0, 0.7):
            assert run(np.full(n, value), s).ranges == []


def test_sensor_check_ignores_errors_that_are_small_for_the_sensor(s):
    x = noisy(6000, level=0.001) * 0.1
    x[3000:3100] = 0.04
    sensor = np.sin(np.arange(6000) / 20)
    assert run(x, s).ranges  # found without the check
    assert run(x, s, sensor=sensor).ranges == []  # max error below 0.05
    # Ten times larger errors pass it.
    assert run(10 * x, s, sensor=sensor).ranges


def test_pruning_depends_on_the_level_of_the_scores(s):
    # The same burst on scores that start near 0 and on scores that start near 1. Pruning
    # compares peaks relative to their own size, so the second one is removed. This is why
    # Isolation Forest, whose scores start near 0.4, can end with no dynamic alarm.
    x = noisy(6000, level=0.0)
    x[3000:3100] = 0.1
    low, high = (run(x + base, s) for base in (0.0, 1.0))
    assert low.ranges and low.kept > 0 and low.largest_step > s.prune
    assert high.ranges == [] and high.crossed > 0 and high.kept == 0 and high.largest_step < s.prune


def test_bad_input_raises(s):
    with pytest.raises(ValueError, match="NaN"):
        run(np.array([0.1, np.nan]), s)
    for missing in ({"first_row": 250}, {"n_rows": 350}):  # neither has a default
        with pytest.raises(TypeError):
            dynamic_ranges(noisy(100), s, **missing)
    with pytest.raises(ValueError, match="do not fit in a file of 349 rows"):
        dynamic_ranges(noisy(100), s, first_row=250, n_rows=349)
    with pytest.raises(ValueError, match="one row per score"):
        run(noisy(100), s, sensor=np.zeros(99))
    with pytest.raises(ValueError, match="sensor holds NaN"):
        run(noisy(100), s, sensor=np.full(100, np.nan))


# ---------------------------------------------------------------- look-ahead


def test_look_ahead_ends_exactly_at_the_end_of_the_window(s):
    x = noisy(2400)
    sensor = np.sin(np.arange(2400) / 20)
    assert measure_look_ahead(x, None, 250, s) == 5
    assert measure_look_ahead(x, sensor, 250, s) == 5
    used = run(x, s).last_used
    assert used[250] - 250 == 1849  # first decided row of the first window
    assert used[2100] - 2100 == 69 and used[2169] == 2169
    assert (used[:250] == -1).all() and (used[2310:2330] == -1).all()  # never decided


def test_look_ahead_numbers(cfg, s):
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)
    a4 = look_ahead_row(labels["A-4"], 250, s)
    assert (a4["rows_never_decided_at_start"], a4["rows_never_decided_near_end"]) == (500, 60)
    assert (a4["first_window_max_rows_ahead"], a4["later_max_rows_ahead"]) == (1599, 69)
    rows = {c: look_ahead_row(info, 250, s) for c, info in labels.items()}
    first = {c: rows[c]["first_raw_row_that_can_alarm"] for c in ("A-4", "D-14", "C-2")}
    assert first == {"A-4": 750, "D-14": 500, "C-2": 400}
    assert [c for c, r in rows.items() if r["events_it_can_never_find"]] == ["C-2"]


def test_the_averaged_start_hides_the_early_event_of_c2(s):
    # C-2 skips no rows, but its first 250 smoothed scores are all replaced by one average. 250
    # equal values among 1801 are at most sqrt(1551 / 250) = 2.49 std from the mean, and the
    # lowest threshold is 2.5 std. The event at raw rows 290 to 390 ends before the 100-row
    # buffer of the next score, so no score can make it an alarm, however large.
    assert first_score_that_can_alarm([(0, 1801, 0)], s) == 150
    assert first_score_that_can_alarm([(0, 1813, 0)], s) == 0  # from here on, 2.5 std is possible
    for level in (0.0, 1.0, 1e6):
        x = noisy(1801)
        x[40:141] = level
        assert all(start >= 400 for start, _ in run(x, s).ranges)
    # Telemanom leaves the average out for C-2 by name. Only then is the event found.
    assert any(a <= 390 and b >= 290 for a, b in run(x, s, average_start=False).ranges)


# ---------------------------------------------------------------- against NASA's own run


@pytest.fixture(scope="module")
def nasa_check(cfg):
    return check_nasa_run(cfg)


def test_smoothed_errors_equal_nasas(nasa_check):
    rows, _ = nasa_check
    assert len(rows) == 82
    assert max(r["max_smoothed_difference"] for r in rows) < 1e-12


def test_ranges_equal_the_published_ones(nasa_check):
    rows, _ = nasa_check
    assert [r["chan"] for r in rows if not r["same_as_published"]] == []


def test_totals_and_the_2018_log(nasa_check):
    rows, totals = nasa_check
    by_source = {t["source"]: (t["tp"], t["fp"], t["fn"]) for t in totals}
    assert by_source["NASA's log of the 2018 run (params.log)"] == (84, 11, 21)
    assert by_source["our port, telemanom's current rules"] == (87, 13, 18)
    assert by_source["our port with the 2018 pruning bug"] == (84, 11, 21)
    # Every difference from the log comes from that one bug.
    assert [r["chan"] for r in rows if not r["port_same_as_log"]] == ["P-1", "E-12", "E-13", "G-3", "T-1"]
    assert all(r["port_2018_bug_same_as_log"] for r in rows)
