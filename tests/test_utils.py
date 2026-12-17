"""Tests for src/utils.py: config loading and seeding."""

import random

import numpy as np
import pytest
import torch

from src.utils import load_config, set_seed


def test_config_values():
    cfg = load_config()
    assert cfg["data"]["window"] == 250
    assert cfg["data"]["val_fraction"] == 0.2
    assert cfg["data"]["merge_p2"] is True
    # PyYAML reads "1e-8" as a string, so check these really are floats.
    assert isinstance(cfg["data"]["constant_tol"], float) and cfg["data"]["constant_tol"] == 1e-8
    assert isinstance(cfg["data"]["scale_tol"], float) and cfg["data"]["scale_tol"] == 1e-6
    assert cfg["data"]["n_features"] == {"SMAP": 25, "MSL": 55}
    assert cfg["starter_channels"] == ["A-4", "P-1", "T-1", "C-1", "D-14"]
    assert isinstance(cfg["seed"], int)


def test_config_paths_resolve_against_the_config_folder(tmp_path):
    # A config anywhere on disk: relative paths start from its own folder,
    # absolute paths stay as they are. No repo location is assumed.
    folder = tmp_path / "project"
    folder.mkdir()
    elsewhere = tmp_path / "kaggle" / "input" / "data"
    config_file = folder / "config.yaml"
    config_file.write_text(
        "seed: 1\n"
        "paths:\n"
        "  data_dir: ../shared/data\n"
        "  labels_csv: labeled_anomalies.csv\n"
        f"  other_dir: '{elsewhere.as_posix()}'\n",
        encoding="utf-8",
    )
    cfg = load_config(config_file)
    assert cfg["paths"]["data_dir"] == (tmp_path / "shared" / "data").resolve()
    assert cfg["paths"]["labels_csv"] == (folder / "labeled_anomalies.csv").resolve()
    assert cfg["paths"]["other_dir"] == elsewhere.resolve()
    assert all(path.is_absolute() for path in cfg["paths"].values())
    assert "outputs" not in cfg  # optional section


def test_config_outputs_resolve_against_the_config_folder(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    config_file = folder / "config.yaml"
    config_file.write_text(
        "paths:\n  data_dir: data\noutputs:\n  results_dir: results\n  scores_dir: results/scores\n",
        encoding="utf-8",
    )
    cfg = load_config(config_file)
    assert cfg["outputs"]["results_dir"] == (folder / "results").resolve()
    assert cfg["outputs"]["scores_dir"] == (folder / "results" / "scores").resolve()
    config_file.write_text("paths:\n  data_dir: data\noutputs: results\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'outputs' must be a mapping"):
        load_config(config_file)


def test_phase4_settings():
    cfg = load_config()
    assert cfg["threshold"]["static"] == {"percentile": 99, "floor": 1e-6, "join_gap": 10}
    assert isinstance(cfg["threshold"]["static"]["floor"], float)
    assert cfg["baselines"]["pca"]["variance"] == 0.95
    seeds = cfg["random_detector"]["seeds"]
    assert len(seeds) == 20 and len(set(seeds)) == 20
    assert all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)


def test_real_config_points_at_existing_files():
    # Wherever the data lives (this laptop or Kaggle), the config must point at it.
    for path in load_config()["paths"].values():
        assert path.is_absolute()
        assert path.exists(), path


def test_missing_config_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "no_such_config.yaml")


def test_set_seed_repeats_random_numbers():
    def draw():
        return random.random(), float(np.random.rand()), torch.rand(1).item()

    set_seed(123)
    first = draw()
    set_seed(123)
    second = draw()
    set_seed(124)
    third = draw()
    assert first == second
    assert first != third


def test_set_seed_rejects_non_int():
    with pytest.raises(TypeError):
        set_seed(1.5)
