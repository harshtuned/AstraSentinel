"""Shared helpers: load config.yaml and set random seeds.

Every script calls load_config() once, then set_seed(cfg["seed"]) before doing
anything random, so a run can be repeated exactly.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Read the YAML config and make every entry under `paths` an absolute Path.

    Relative paths are resolved against the config file's own folder, so the
    result is the same whichever folder a script is started from.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} must hold a YAML mapping, got {type(cfg).__name__}")
    if not isinstance(cfg.get("paths"), dict):
        raise ValueError(f"{path} has no 'paths' section")
    base = path.resolve().parent
    cfg["paths"] = {name: (base / value).resolve() for name, value in cfg["paths"].items()}
    return cfg


def set_seed(seed: int) -> None:
    """Seed Python's `random`, NumPy and torch (torch.manual_seed covers CPU and every GPU)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {seed!r}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
