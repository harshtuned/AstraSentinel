"""Tests for src/baselines.py: Isolation Forest, PCA and the random detector.

Small cases use made-up arrays, so the expected numbers can be worked out by hand.
Real-data tests read the data folder named in config.yaml (read-only).
"""

import dataclasses
import math
from collections import Counter

import numpy as np
import pytest
from sklearn.decomposition import PCA

from src.baselines import (
    ChannelRows,
    IsolationForestBaseline,
    PCABaseline,
    last_value_scores,
    load_channel_rows,
    make_baseline,
    markdown_table,
    mean_and_std,
    n_components_for,
    random_scores,
    save_scores,
    score_baseline,
    static_detect,
)
from src.dataset import channel_feature_mask, load_channel
from src.thresholding import static_threshold
from src.utils import load_config

TOL = 1e-8


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def flags(rng, n, k):
    return rng.integers(0, 2, size=(n, k)).astype(np.float32)


def iforest(seed=0):
    return IsolationForestBaseline(n_estimators=100, max_samples="auto", max_features=1.0, seed=seed)


# ---------------------------------------------------------------- PCA, made-up data


def test_pca_on_a_line():
    t = np.linspace(-1, 1, 201)
    rows = np.c_[t, 2 * t]  # all variance along (1, 2)
    model = PCABaseline(0.95, TOL).fit(rows)
    assert model.n_components == 1
    scores = model.score(np.array([[0.5, 1.0], [0.5, -1.0]]))
    assert scores[0] == pytest.approx(0.0, abs=1e-12)  # on the line
    assert scores[1] == pytest.approx(0.8)  # residual (0.8, -0.4) off the line


def test_pca_keeps_the_smallest_number_of_components_for_95_percent():
    # Three uncorrelated columns with variances 90, 6 and 4: ratios 0.90, 0.06, 0.04.
    a = np.tile([1, 1, -1, -1], 100)
    b = np.tile([1, -1, 1, -1], 100)
    c = np.tile([1, -1, -1, 1], 100)
    rows = np.c_[math.sqrt(90) * a, math.sqrt(6) * b, 2 * c]
    assert PCABaseline(0.95, TOL).fit(rows).n_components == 2  # 0.90 < 0.95 <= 0.96
    assert PCABaseline(0.97, TOL).fit(rows).n_components == 3
    assert PCABaseline(0.50, TOL).fit(rows).n_components == 1
    assert PCABaseline(1.0, TOL).fit(rows).n_components == 3


def test_component_count_rule_is_at_least_not_more_than():
    ratios = [0.5, 0.25, 0.125, 0.125]  # exact in binary, so the sums are exact too
    assert n_components_for(ratios, 0.5) == 1
    assert n_components_for(ratios, 0.75) == 2  # exactly reached: enough
    assert n_components_for(ratios, 0.76) == 3
    assert n_components_for(ratios, 1.0) == 4
    assert n_components_for([0.6, 0.3999999], 1.0) == 2  # total a hair under 1: keep all
    with pytest.raises(ValueError):
        n_components_for([], 0.95)


def test_pca_sees_a_change_in_a_sensor_that_was_constant_in_training():
    # Sensor stuck at -1 in training, flags vary. The sensor column gets no weight in any
    # kept component, so a sensor change of d adds exactly d^2 to the score.
    rng = np.random.default_rng(0)
    rows = np.c_[np.full(300, -1.0, dtype=np.float32), flags(rng, 300, 3)]
    model = PCABaseline(0.95, TOL).fit(rows)
    assert 1 <= model.n_components <= 3
    assert np.abs(model.components_[:, 0]).max() < 1e-12
    same = rows[:5].copy()
    moved = same.copy()
    moved[:, 0] = 0.5
    assert model.score(moved) - model.score(same) == pytest.approx(np.full(5, 2.25))


def test_pca_with_every_column_constant_uses_distance_from_the_mean():
    rows = np.tile(np.array([[-1.0, 0.0, 1.0]], dtype=np.float32), (100, 1))
    model = PCABaseline(0.95, TOL).fit(rows)
    assert model.n_components == 0
    test = np.array([[-1.0, 0.0, 1.0], [0.5, 0.0, 1.0], [-1.0, 1.0, 1.0]], dtype=np.float32)
    assert model.score(test) == pytest.approx([0.0, 2.25, 1.0])


def test_pca_constant_check_uses_max_minus_min_not_std():
    # Rounding noise below the tolerance still counts as constant (like A-1 and R-1).
    rows = np.full((300, 1), 0.999, dtype=np.float64)
    rows[::7, 0] += 1e-10
    assert PCABaseline(0.95, TOL).fit(rows).n_components == 0


def test_sklearn_pca_alone_would_miss_everything_on_a_constant_sensor():
    # Why the zero-variance case has its own branch: with only a constant sensor (D-12,
    # D-13), scikit-learn's PCA keeps one component and reconstructs every row exactly.
    rows = np.full((299, 1), -1.0)
    test = np.array([[-1.0], [0.5], [3.0]])
    with pytest.warns(RuntimeWarning):
        pca = PCA(n_components=0.95, svd_solver="full").fit(rows)
    assert np.square(test - pca.inverse_transform(pca.transform(test))).sum(axis=1) == pytest.approx([0, 0, 0])
    ours = PCABaseline(0.95, TOL).fit(rows).score(test)
    assert ours == pytest.approx([0.0, 2.25, 16.0])


# ---------------------------------------------------------------- Isolation Forest, made-up data


def test_iforest_scores_an_outlier_higher_and_repeats_with_the_seed():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(500, 2)).astype(np.float32)
    test = np.array([[0.0, 0.0], [8.0, 8.0]], dtype=np.float32)
    a = iforest(0).fit(rows).score(test)
    assert a[1] > a[0]
    assert np.all((a > 0) & (a <= 1))
    assert np.array_equal(a, iforest(0).fit(rows).score(test))


def test_iforest_is_blind_to_a_sensor_that_was_constant_in_training():
    # A known limit, reported, not fixed: it never splits on a constant column.
    rng = np.random.default_rng(1)
    rows = np.c_[np.full(300, -1.0, dtype=np.float32), flags(rng, 300, 3)]
    model = iforest().fit(rows)
    same = rows[:20].copy()
    moved = same.copy()
    moved[:, 0] = 0.9
    assert np.array_equal(model.score(same), model.score(moved))


def test_iforest_with_every_column_constant_flags_nothing():
    rows = np.tile(np.array([[-1.0, 0.0]], dtype=np.float32), (299, 1))
    model = iforest().fit(rows)
    val = model.score(rows[:13])
    test = model.score(np.array([[-1.0, 0.0], [5.0, 1.0], [100.0, -3.0]], dtype=np.float32))
    assert np.unique(np.r_[val, test]).size == 1  # one score for every row
    cfg = load_config()
    _, ranges = static_detect(cfg, val, test, first_row=250)
    assert ranges == []  # nothing is strictly above the threshold


# ---------------------------------------------------------------- shared checks


@pytest.mark.parametrize("make", [lambda: PCABaseline(0.95, TOL), lambda: iforest()])
def test_bad_rows_raise(make):
    good = np.random.default_rng(0).normal(size=(50, 3))
    with pytest.raises(RuntimeError, match="not fitted"):
        make().score(good)
    with pytest.raises(ValueError, match="2-D"):
        make().fit(good[:, 0])
    with pytest.raises(ValueError, match="empty"):
        make().fit(good[:0])
    bad = good.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        make().fit(bad)
    model = make().fit(good)
    with pytest.raises(ValueError, match="expected 3 columns"):
        model.score(good[:, :2])
    with pytest.raises(ValueError, match="NaN"):
        model.score(bad)


def test_bad_settings_raise(cfg):
    with pytest.raises(ValueError):
        PCABaseline(0.0, TOL)
    with pytest.raises(ValueError):
        PCABaseline(1.5, TOL)
    with pytest.raises(ValueError):
        PCABaseline(0.95, 0.0)
    with pytest.raises(ValueError, match="method"):
        make_baseline(cfg, "lstm")


def test_validation_scores_do_not_depend_on_test_rows(cfg):
    # The threshold comes from validation scores; changing every test row must not move it.
    rng = np.random.default_rng(2)
    fit, val = rng.normal(size=(300, 3)), rng.normal(size=(60, 3))

    def rows_with(test):
        return ChannelRows("X-1", "SMAP", np.ones(3, bool), fit, val, test, 300, 250, 250 + len(test), False)

    for method in ("pca", "isolation_forest"):
        a = score_baseline(cfg, rows_with(rng.normal(size=(100, 3))), method)
        b = score_baseline(cfg, rows_with(100 + rng.normal(size=(100, 3))), method)
        assert np.array_equal(a.val, b.val)
        assert not np.array_equal(a.test, b.test)


def test_static_detect_takes_its_threshold_from_validation_scores_only(cfg):
    # Validation scores lie in 0..1 and test scores in 100..599, so a threshold taken from
    # the wrong set is easy to see: the 99th percentile is 0.99 for one and 594.01 for the other.
    st = cfg["threshold"]["static"]
    val = np.linspace(0.0, 1.0, 101)
    test = 100.0 + np.arange(500.0)
    threshold, ranges = static_detect(cfg, val, test, first_row=250)
    assert threshold == pytest.approx(0.99)
    assert threshold == static_threshold(val, st["percentile"], st["floor"])
    assert ranges == [(250, 749)]  # every test score is above the validation threshold
    # Changing only the test scores (values, order or length) never moves the threshold.
    rng = np.random.default_rng(3)
    for other in (10 * test, test[::-1].copy(), rng.random(500), np.zeros(500), 1e6 * rng.random(37)):
        assert static_detect(cfg, val, other, first_row=250)[0] == threshold


@pytest.mark.parametrize("method", ["pca", "isolation_forest"])
def test_test_scores_do_not_depend_on_validation_rows(cfg, method):
    # The model is fitted on the fit rows only; validation rows are only scored. So moving
    # every validation row far away must leave every test score exactly as it was.
    rng = np.random.default_rng(4)
    fit, val, test = rng.normal(size=(300, 3)), rng.normal(size=(60, 3)), rng.normal(size=(100, 3))
    rows = ChannelRows("X-1", "SMAP", np.ones(3, bool), fit, val, test, 300, 250, 250 + len(test), False)
    moved = dataclasses.replace(rows, val=100 + rng.normal(size=(60, 3)))
    a = score_baseline(cfg, rows, method)
    b = score_baseline(cfg, moved, method)
    assert np.array_equal(a.test, b.test)
    assert a.n_components == b.n_components
    assert not np.array_equal(a.val, b.val)  # the change did reach the validation scores


# ---------------------------------------------------------------- random detector


def test_random_scores_repeat_with_the_seed():
    a = random_scores(np.random.default_rng(7), 488, 7830)
    b = random_scores(np.random.default_rng(7), 488, 7830)
    assert [len(x) for x in a] == [488, 7830]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert all(((x >= 0) & (x < 1)).all() for x in a)
    with pytest.raises(ValueError):
        random_scores(np.random.default_rng(7), 0, 10)


def test_mean_and_std_over_seeds():
    per_seed = [
        {"channels": 5, **{f: v for f in ("tp", "fp", "fn", "precision", "recall", "f1", "f0_5",
                                         "recall_point", "recall_contextual", "rows_scored", "row_tp",
                                         "row_fp", "row_fn", "alarm_pct", "row_precision",
                                         "row_recall", "row_f1")}}
        for v in (1.0, 2.0, 3.0)
    ]
    mean, std = mean_and_std("random", "static", per_seed, Counter({"C-1": 2}))
    assert mean["tp"] == 2.0 and std["tp"] == 1.0  # sample standard deviation (ddof=1)
    assert mean["stat"] == "mean of 3 seeds" and std["stat"] == "std of 3 seeds"
    assert mean["flooded_channels"] == "C-1 2/3"
    with pytest.raises(ValueError):
        mean_and_std("random", "static", per_seed[:1], Counter())
    text = markdown_table([mean, std])
    assert "Random scores (3 seeds, mean ± std)" in text
    assert "2.0 ± 1.0" in text


# ---------------------------------------------------------------- real data


def test_a4_rows_match_the_baseline_split(cfg):
    rows = load_channel_rows(cfg, "A-4")
    mask = channel_feature_mask(cfg, "A-4")
    assert int(mask.sum()) == 18  # the sensor and 17 of 24 flags
    assert rows.fit.shape == (2202, 18)
    assert rows.val.shape == (488, 18)
    assert rows.test.shape == (8080 - 250, 18)
    assert (rows.val_first_row, rows.test_first_row, rows.n_test_rows) == (2202, 250, 8080)
    assert rows.sensor_constant is False
    # The test rows start at raw row W: no model is scored on rows 0..W-1.
    test = load_channel(chan="A-4", split="test", data_dir=cfg["paths"]["data_dir"], n_features=25)
    assert np.array_equal(rows.test[0], test[250, mask])
    assert np.array_equal(rows.test[-1], test[-1, mask])


@pytest.mark.parametrize("method", ["pca", "isolation_forest"])
def test_a4_scores_have_one_value_per_row(cfg, method):
    rows = load_channel_rows(cfg, "A-4")
    s = score_baseline(cfg, rows, method)
    assert (len(s.val), len(s.test)) == (488, 7830)
    assert (s.val_first_row, s.test_first_row) == (2202, 250)
    assert np.isfinite(s.val).all() and np.isfinite(s.test).all()
    assert (s.val >= 0).all() and (s.test >= 0).all()
    again = score_baseline(cfg, rows, method)
    assert np.array_equal(s.test, again.test)  # same seed, same scores


def test_d14_constant_sensor_starter(cfg):
    rows = load_channel_rows(cfg, "D-14")
    assert rows.sensor_constant is True
    assert rows.fit.shape[1] == 1 + 17  # the constant sensor is kept, with 17 of 54 flags
    pca = PCABaseline(cfg["baselines"]["pca"]["variance"], cfg["data"]["constant_tol"]).fit(rows.fit)
    assert np.abs(pca.components_[:, 0]).max() < 1e-6  # no kept component uses the sensor


@pytest.mark.parametrize("chan", ["D-12", "D-13"])
def test_every_column_constant_in_training(cfg, chan):
    rows = load_channel_rows(cfg, chan)
    assert rows.fit.shape[1] == 1  # only the sensor is left, and it is constant
    assert rows.sensor_constant is True
    pca = score_baseline(cfg, rows, "pca")
    assert pca.n_components == 0
    mean = rows.fit[:, 0].astype(np.float64).mean()
    assert pca.test == pytest.approx((rows.test[:, 0].astype(np.float64) - mean) ** 2)
    forest = score_baseline(cfg, rows, "isolation_forest")
    assert np.unique(np.r_[forest.val, forest.test]).size == 1  # blind: one score for every row


def test_save_scores(tmp_path, cfg):
    rows = load_channel_rows(cfg, "D-12")
    s = score_baseline(cfg, rows, "pca")
    path = save_scores(tmp_path, s, rows.mask)
    assert path == tmp_path / "pca" / "D-12.npz"
    with np.load(path) as saved:
        assert np.array_equal(saved["test_scores"], s.test)
        assert np.array_equal(saved["val_scores"], s.val)
        assert int(saved["test_first_row"]) == 250 and int(saved["val_first_row"]) == 299
        assert np.array_equal(saved["mask"], rows.mask)


# ---------------------------------------------------------------- last-value check


def test_last_value_scores_by_hand():
    train = np.array([0.0, 1.0, 3.0, 2.0, 2.0])
    test = np.array([5.0, 4.0, 4.5, 1.0])
    val, tst = last_value_scores(train, test, val_first_row=3, test_first_row=2)
    assert val.tolist() == [1.0, 0.0]  # rows 3 and 4: |2 - 3|, |2 - 2|
    assert tst.tolist() == [0.5, 3.5]  # rows 2 and 3: |4.5 - 4|, |1 - 4.5|


def test_last_value_scores_cover_the_same_rows_as_every_model(cfg):
    rows = load_channel_rows(cfg, "A-4")
    train = load_channel("A-4", "train", cfg["paths"]["data_dir"], 25)
    test = load_channel("A-4", "test", cfg["paths"]["data_dir"], 25)
    val, tst = last_value_scores(train[:, 0], test[:, 0], rows.val_first_row, rows.test_first_row)
    assert len(val) == len(rows.val) == 488 and len(tst) == len(rows.test) == 7830
    assert tst[0] == abs(float(test[250, 0]) - float(test[249, 0]))
    assert val[-1] == abs(float(train[-1, 0]) - float(train[-2, 0]))


def test_last_value_scores_reject_bad_input():
    x = np.zeros(10)
    with pytest.raises(ValueError):
        last_value_scores(x, x, val_first_row=0, test_first_row=5)  # row 0 has no earlier row
    with pytest.raises(ValueError):
        last_value_scores(x, x, val_first_row=5, test_first_row=10)
    with pytest.raises(ValueError):
        last_value_scores(np.zeros((10, 2)), x, val_first_row=5, test_first_row=5)
