"""Score the starter models of the GPU run again on the CPU, from their saved weights.

    python -m scripts.rescore_starters

The saved scores were computed on the GPU that trained the models. The same weights on a CPU should
give the same scores up to rounding, and the same alarms. If they did not, the results table would
depend on where a model was scored. Nothing is trained and no saved score is changed.

Writes results/phase7_starters_rescored.csv, one row per model and channel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.baselines import write_csv
from src.compare import Inputs, find_alarms, load_inputs, saved_scores
from src.full_run import full_config
from src.model import MODELS, WINDOW_MODE
from src.thresholding import Range
from src.train import load_channel_data, make_datasets, model_from_checkpoint, require_finished, score_dataset
from src.utils import load_config

# column name -> (threshold, sensor check). These are the three settings of the results tables.
SETTINGS = {"static": ("static", False), "dynamic": ("dynamic", True), "dynamic_no_check": ("dynamic", False)}


def changed_alarms(a: list[Range], b: list[Range]) -> int:
    """Alarms that are in only one of the two lists. A moved start or end counts for both lists."""
    return len(set(a) ^ set(b))


def rescore(cfg: dict, name: str, chan: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Validation and test scores from the checkpoint's weights on the CPU, and where it was trained."""
    data = load_channel_data(cfg, chan)
    ckpt = require_finished(cfg, name, data)
    _, val, test = make_datasets(data, cfg["data"]["window"], WINDOW_MODE[name])
    cpu = torch.device("cpu")
    model = model_from_checkpoint(cfg, ckpt, cpu)
    val_scores, test_scores = (score_dataset(model, d, cfg["deep"]["score_batch_size"], cpu) for d in (val, test))
    return val_scores, test_scores, ckpt["device"]


def compare(cfg: dict, inp: Inputs, name: str) -> list[dict]:
    """One row per channel: how far the two sets of scores are apart, and the alarms they give."""
    saved, again, trained_on = saved_scores(cfg, inp, name), {}, {}
    for chan in inp.channels:
        val, test, trained_on[chan] = rescore(cfg, name, chan)
        again[chan] = (val, test)
    alarms = {key: [find_alarms(cfg, inp, name, threshold, s, sensor_check=check).ranges for s in (saved, again)]
              for key, (threshold, check) in SETTINGS.items()}
    rows = []
    for chan in inp.channels:
        val, test = (np.abs(a - b) for a, b in zip(saved[chan], again[chan]))
        row = {
            "model": name, "chan": chan, "trained_on": trained_on[chan], "scored_again_on": "cpu",
            "val_rows": len(val), "val_max_difference": float(val.max()),
            "test_rows": len(test), "test_rows_different": int(np.count_nonzero(test)),
            "test_max_difference": float(test.max()),
        }
        for key, (before, after) in alarms.items():
            row[f"{key}_alarms"] = len(before[chan])
            row[f"{key}_alarms_changed"] = changed_alarms(before[chan], after[chan])
        rows.append(row)
    return rows


def main() -> None:
    cfg = full_config(load_config())
    inp = load_inputs(cfg)  # the starter channels
    rows = [row for name in MODELS for row in compare(cfg, inp, name)]
    if any(row["trained_on"] != "cuda" for row in rows):
        raise ValueError("a checkpoint was not trained on a GPU: these are not the models of the full run")
    write_csv(Path(cfg["outputs"]["results_dir"]) / "phase7_starters_rescored.csv", list(rows[0]), rows)
    for row in rows:
        counts = ", ".join(f"{k} {row[f'{k}_alarms_changed']} of {row[f'{k}_alarms']}" for k in SETTINGS)
        print(f"{row['model']:4} {row['chan']:5} largest test difference {row['test_max_difference']:.2e}, "
              f"validation {row['val_max_difference']:.2e}; changed alarms: {counts}")


if __name__ == "__main__":
    main()
