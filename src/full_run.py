"""Run every detector on every labelled channel (81) and build the final comparison tables.

The deep models are trained on a Kaggle GPU with notebooks/02_kaggle_full_run.ipynb, which calls
this script. Everything else runs on a laptop CPU in a few minutes. Run from the repo root:

  python -m src.full_run plan       # laptop: write down the 162 models (2 x 81) to train
                                    # and the laptop's scores of the starter channels
  python -m src.full_run baselines  # laptop: Isolation Forest, PCA and last-value scores
  python -m src.full_run smoke      # Kaggle: one batch through both models, before the long run
  python -m src.full_run train      # Kaggle: train LSTM and CNN, save after each one, resume
  python -m src.full_run status     # which models are finished; exit code 3 if some are not
  python -m src.full_run starters   # are the starter scores the same as the laptop's?
  python -m src.full_run report     # laptop: the tables, from saved scores

How the results stay comparable:
- All 81 channels are trained in the GPU run, the five starter channels too, so every deep-model
  number in the tables comes from one kind of machine. The earlier laptop results of the starters
  stay where they are, and the report shows both next to each other. Which of the two goes into
  the tables was fixed before the run. `train` doesn't continue models of another GPU, and `report`
  refuses models of more than one GPU or of a CPU.
- The outputs go to their own folder (full_run_dir), never to the folders of the earlier steps.
- The plan holds a fingerprint per model: a hash of the settings, the training code and the
  channel's data files. `train` compares it with its own before it starts, so a different copy
  of the data or of the code is found before any GPU time is used. `report` checks it again.
- PyTorch's deterministic options are on, so the same GPU should give the same numbers twice. They
  do not make a GPU equal to a CPU: rounding differs, and the LSTM's dropout masks come from the
  GPU's own random generator. `starters` measures how big that difference is.
- The table is shown twice: for all channels, and without the channels whose released test sensor
  does not span [-1, 1]. NASA says it scaled each sensor with the test file's own minimum and
  maximum, so those channels were scaled in some other way.

Training code and settings are the ones of src/train.py and config.yaml. Nothing is tuned here,
and labels are used only by `report`, for scoring.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import platform
import subprocess
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.baselines import (
    BASELINES,
    METHOD_NAMES,
    ChannelScores,
    last_value_scores,
    load_channel_rows,
    markdown_table,
    save_scores,
    score_baseline,
    write_csv,
)
from src.compare import (
    CHANCE_COLUMNS,
    PHASE6_PER_CHANNEL_FIELDS,
    PHASE6_SUMMARY_FIELDS,
    PRUNING_FIELDS,
    SAVED_METHODS,
    Alarms,
    Inputs,
    all_alarms,
    load_inputs,
    saved_scores,
    score_all,
)
from src.dataset import count_events, list_channels, load_channel, parse_labels
from src.model import MODELS, WINDOW_MODE, build_model, count_parameters
from src.reference import reference_predictions
from src.train import (
    ChannelData,
    ChannelRun,
    _is_finished,
    _same_value,
    fingerprint,
    get_device,
    last_value_comparison,
    load_channel_data,
    load_checkpoint,
    load_saved_scores,
    make_datasets,
    output_paths,
    read_rows,
    require_finished,
    run_settings,
    score_dataset,
    train_channel,
    train_one_epoch,
    training_summary,
    write_rows,
)
from src.utils import REPO_ROOT, load_config, set_seed

PLAN_FILE = "phase7_training_plan.csv"
LAPTOP_SCORES_FILE = "phase7_laptop_starter_scores.npz"
MATCH_FILE = "starter_scores_match.csv"
RUN_INFO_FILE = "run_info.json"
STATUS_FILE = "status.json"
NOT_FINISHED = 3  # exit code of `status` when models are missing. An error gives 1 or 2.
NO_GPU, UNKNOWN_GPU = "CPU", "a GPU that run_info.json does not name"
SUMMARY_FIELDS = ["group", *PHASE6_SUMMARY_FIELDS]
PER_CHANNEL_FIELDS = [*PHASE6_PER_CHANNEL_FIELDS, "test_sensor_spans_minus1_to_1"]
COUNT_FIELDS = ("threshold_value", "n_ranges", "tp", "fp", "fn", "row_tp", "row_fp", "row_fn", "row_tn",
                *PRUNING_FIELDS)
SAME_AS_STARTER_RUN = ("isolation_forest", "pca", "last_value", "nasa_reference")  # no GPU, no seed order


# ---------------------------------------------------------------- settings and channels


def full_config(cfg: dict, data_dir: str | Path | None = None, out_dir: str | Path | None = None) -> dict:
    """The same settings, with scores, checkpoints and loss histories under the full-run folder."""
    cfg = copy.deepcopy(cfg)
    if data_dir is not None:
        cfg["paths"]["data_dir"] = Path(data_dir).resolve()
    out = Path(out_dir).resolve() if out_dir is not None else Path(cfg["outputs"]["full_run_dir"])
    cfg["outputs"] |= {"full_run_dir": out, "scores_dir": out / "scores", "checkpoints_dir": out / "checkpoints",
                       "loss_history_dir": out / "loss_history"}
    return cfg


def full_channels(cfg: dict) -> list[str]:
    """Every labelled channel, in the order of the label file. Raises if a data file is missing."""
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    with_data = set(list_channels(cfg["paths"]["data_dir"], labels))
    return [chan for chan in labels if chan in with_data]


def spans_unit_range(test_sensor: np.ndarray, tol: float) -> bool:
    """True when the sensor runs from -1 to 1 (within tol), as scaling by the test file's own
    minimum and maximum gives. Needs the whole test column, from row 0."""
    return bool(abs(test_sensor.min() + 1) <= tol and abs(test_sensor.max() - 1) <= tol)


def channels_with_other_scaling(cfg: dict, inp: Inputs) -> list[str]:
    out = []
    for chan in inp.channels:
        n_features = cfg["data"]["n_features"][inp.labels[chan].spacecraft]
        sensor = load_channel(chan, "test", cfg["paths"]["data_dir"], n_features)[:, 0]
        if not spans_unit_range(sensor, cfg["data"]["scale_tol"]):
            out.append(chan)
    return out


# ---------------------------------------------------------------- plan


def training_plan(cfg: dict, channels: list[str]) -> list[dict]:
    """One row per model to train, with the fingerprint its checkpoint must have."""
    data = {chan: load_channel_data(cfg, chan) for chan in channels}
    rows = []
    for name in MODELS:
        for chan, d in data.items():
            rows.append({
                "model": name, "chan": chan, "spacecraft": d.spacecraft, "n_features": d.n_features,
                "n_parameters": count_parameters(build_model(cfg, name, d.n_features)),
                "n_train_windows": len(d.train_targets), "n_val_windows": len(d.val_targets),
                "n_test_windows": len(d.test) - cfg["data"]["window"],
                "train_sha256": d.train_sha256, "test_sha256": d.test_sha256,
                "fingerprint": fingerprint(run_settings(cfg, name, d)),
            })
    return rows


def check_plan(cfg: dict, channels: list[str]) -> list[dict]:
    """Raise unless this machine's data, settings and code give exactly the committed plan."""
    path = Path(cfg["outputs"]["results_dir"]) / PLAN_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Training plan not found: {path}. Run `python -m src.full_run plan` first.")
    with path.open(newline="", encoding="utf-8") as f:  # as text: a hash must not be read as a number
        planned = {(r["model"], r["chan"]): r for r in csv.DictReader(f)}
    here = training_plan(cfg, channels)
    keys = [(r["model"], r["chan"]) for r in here]
    if sorted(planned) != sorted(keys):
        raise ValueError(f"the plan and this machine list different models: {sorted(set(planned) ^ set(keys))}")
    other_data, other_rest = [], []
    for key, row in zip(keys, here):
        if any(row[k] != planned[key][k] for k in ("train_sha256", "test_sha256")):
            other_data.append(" ".join(key))
        elif any(str(v) != planned[key][k] for k, v in row.items()):
            other_rest.append(" ".join(key))
    if other_data or other_rest:
        raise ValueError(
            f"this machine does not match {path.name}. Data files differ for: {other_data or 'none'}. "
            f"Settings, code or layers (torch {torch.__version__}) differ for: {other_rest or 'none'}. "
            "If the change is intended, run `python -m src.full_run plan` again and commit the file."
        )
    return here


# ---------------------------------------------------------------- training


def make_deterministic() -> None:
    """PyTorch's options for repeatable results on a GPU. Call it before the GPU is first used.

    With use_deterministic_algorithms(True), PyTorch picks the repeatable version of an operation,
    and raises an error if there is none, so a run can't be non-repeatable without notice."""
    if torch.cuda.is_initialized():
        raise RuntimeError("the GPU is already in use: CUBLAS_WORKSPACE_CONFIG would come too late")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # needed for repeatable LSTMs and matrix products
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_device(allow_cpu: bool) -> torch.device:
    """Deterministic options first, then the GPU. Without a GPU it stops, unless allow_cpu is set."""
    make_deterministic()
    device = get_device()
    if device.type != "cuda" and not allow_cpu:
        raise SystemExit("No GPU found. On Kaggle, set the accelerator to GPU T4 x2. To use the CPU for a "
                         "trial anyway, add --cpu.")
    return device


def device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else NO_GPU


def try_one_batch(cfg: dict, name: str, data: ChannelData, device: torch.device) -> tuple[float, dict, np.ndarray]:
    """One training step on one batch, then the validation scores: (loss, weights, scores)."""
    set_seed(cfg["seed"])
    model = build_model(cfg, name, data.n_features).to(device)
    train_ds, val_ds, _ = make_datasets(data, cfg["data"]["window"], WINDOW_MODE[name])
    size = cfg["deep"]["batch_size"]
    batch = DataLoader(Subset(train_ds, range(min(size, len(train_ds)))), batch_size=size)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["deep"]["learning_rate"])
    loss = train_one_epoch(model, batch, optimizer, device)  # forward, loss, backward, step
    scores = score_dataset(model, val_ds, cfg["deep"]["score_batch_size"], device)
    return loss, {k: v.detach().cpu() for k, v in model.state_dict().items()}, scores


def smoke_test(cfg: dict, device: torch.device, log=print) -> None:
    """Both models on one batch of the first starter channel, with the functions the real training uses.

    An operation without a repeatable version raises here, in the first minutes, and not hours into
    the run. Each model does it twice from the same seed: the second result must be equal to the last
    bit, or the results would depend on what was trained before. Nothing is saved."""
    data = load_channel_data(cfg, cfg["starter_channels"][0])
    for name in MODELS:
        log(repr(build_model(cfg, name, data.n_features)))  # to compare, if the plan check finds other layers
        loss, weights, scores = try_one_batch(cfg, name, data, device)
        if not math.isfinite(loss):
            raise ValueError(f"{name} {data.chan}: the loss of one batch is {loss}")
        loss_2, weights_2, scores_2 = try_one_batch(cfg, name, data, device)
        same = loss == loss_2 and np.array_equal(scores, scores_2)
        if not same or any(not torch.equal(weights[k], weights_2[k]) for k in weights):
            raise RuntimeError(f"{name} {data.chan}: the same training step gave two different results on "
                               f"{device_name(device)}, although the deterministic options are on")
        log(f"{name} {data.chan}: one batch forward and backward on {device_name(device)}, loss {loss:.6f}, "
            "twice the same result")


def unfinished_models(cfg: dict, channels: list[str], log=lambda _line: None) -> list[tuple[str, str]]:
    """(model, channel) pairs without a checkpoint that fits the current settings, code and data."""
    out = []
    for chan in channels:
        data = load_channel_data(cfg, chan)
        for name in MODELS:
            if not _is_finished(output_paths(cfg, name, chan), fingerprint(run_settings(cfg, name, data)), log):
                out.append((name, chan))
    return sorted(out, key=lambda pair: (MODELS.index(pair[0]), channels.index(pair[1])))


def without_epoch_lines(log):
    """A log that leaves out the line per epoch. The loss history files hold the same numbers."""
    def short(line: str) -> None:
        if not (line.startswith("  ") and " epoch " in line):
            log(line)
    return short


def train_everything(cfg: dict, channels: list[str], device: torch.device, max_hours: float, log=print,
                     clock=time.monotonic) -> list[ChannelRun]:
    """Train the LSTM, then the CNN, on every channel. Each model is saved as soon as it is done,
    and finished ones are skipped, so an interrupted run continues where it stopped.

    No new model is started after max_hours: the run then ends normally, with everything so far
    saved, instead of being cut off. Finished models of another device stop the run at the start."""
    start = clock()
    todo = [(name, chan) for name in MODELS for chan in channels]
    unfinished = set(unfinished_models(cfg, channels))
    check_same_device(cfg, [pair for pair in todo if pair not in unfinished], device)
    log(f"Session added to {add_run_info(cfg, device)}")
    runs = []
    for i, (name, chan) in enumerate(todo, start=1):
        hours = (clock() - start) / 3600
        if hours >= max_hours:
            log(f"TIME LIMIT: {hours:.2f} h used, limit {max_hours} h. Stopped before {name} {chan}, "
                f"{len(todo) - len(runs)} of {len(todo)} models not reached. Run again to continue.")
            break
        log(f"[{i}/{len(todo)}, {hours:.2f} h]")
        if (name, chan) in unfinished:
            add_started_model(cfg, name, chan)
        runs.append(train_channel(cfg, name, chan, device, without_epoch_lines(log)))
    return runs


def read_run_info(cfg: dict) -> list[dict]:
    """The sessions of this run so far, oldest first."""
    path = Path(cfg["outputs"]["full_run_dir"]) / RUN_INFO_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def write_json(path: Path, content: object) -> Path:
    """Write to a temporary file, then rename: an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def add_run_info(cfg: dict, device: torch.device) -> Path:
    """Add this session to run_info.json: when, which commit, which versions, which GPU."""
    sessions = read_run_info(cfg)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    sessions.append({
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit.stdout.strip(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": str(device),
        "gpu": device_name(device) if device.type == "cuda" else "none",
        "cuda": torch.version.cuda or "none",
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else "none",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG", "not set"),
        "models": [],  # filled by add_started_model
    })
    return write_json(Path(cfg["outputs"]["full_run_dir"]) / RUN_INFO_FILE, sessions)


def add_started_model(cfg: dict, name: str, chan: str) -> None:
    """Note in run_info.json that the current session trains this model. Done before the training: a
    finished checkpoint is then always the work of the last session that started it, even after a crash."""
    sessions = read_run_info(cfg)
    sessions[-1]["models"].append(f"{name} {chan}")
    write_json(Path(cfg["outputs"]["full_run_dir"]) / RUN_INFO_FILE, sessions)


def model_devices(cfg: dict, pairs: list[tuple[str, str]]) -> dict[str, list[str]]:
    """{GPU name, NO_GPU or UNKNOWN_GPU: the finished models trained on it}.

    The checkpoint says whether a GPU was used, and run_info.json says which one."""
    gpu = {model: s["gpu"] for s in read_run_info(cfg) for model in s["models"]}  # the last session wins
    out: dict[str, list[str]] = {}
    for name, chan in pairs:
        key = f"{name} {chan}"
        if not load_checkpoint(output_paths(cfg, name, chan)["checkpoint"])["device"].startswith("cuda"):
            where = NO_GPU
        else:
            where = gpu.get(key, "none")
            where = UNKNOWN_GPU if where == "none" else where
        out.setdefault(where, []).append(key)
    return out


def describe_devices(devices: dict[str, list[str]]) -> str:
    return "; ".join(f"{where}: {len(models)} ({', '.join(models[:10])}{', ...' if len(models) > 10 else ''})"
                     for where, models in devices.items())


def check_same_device(cfg: dict, finished: list[tuple[str, str]], device: torch.device) -> None:
    """Raise if finished models come from another device than this one, because `report` refuses a mix."""
    other = {where: models for where, models in model_devices(cfg, finished).items() if where != device_name(device)}
    if other:
        raise ValueError(f"this session runs on {device_name(device)}, but finished models come from "
                         f"{describe_devices(other)}. Choose the same accelerator as before, or start from zero.")


def check_one_gpu(cfg: dict, pairs: list[tuple[str, str]]) -> str:
    """The name of the one GPU that trained every model. Raises for a mix, a CPU or an unknown GPU."""
    devices = model_devices(cfg, pairs)
    if len(devices) != 1 or NO_GPU in devices or UNKNOWN_GPU in devices:
        raise ValueError("all deep models in the tables must come from one GPU, and none from the laptop. "
                         f"Found {describe_devices(devices)}")
    return next(iter(devices))


def save_status(cfg: dict, channels: list[str], log=print) -> dict:
    """Count the finished models and write the result to status.json, for the notebook.

    Finished means verified: unfinished_models checks the settings, code and data of every checkpoint
    and that its saved scores are the ones it recorded. A file that merely exists does not count."""
    missing = unfinished_models(cfg, channels, log)
    total = len(MODELS) * len(channels)
    status = {"finished": total - len(missing), "total": total, "unfinished": [" ".join(pair) for pair in missing]}
    write_json(Path(cfg["outputs"]["full_run_dir"]) / STATUS_FILE, status)
    return status


# ---------------------------------------------------------------- starters: laptop against this run


def save_laptop_scores(cfg: dict) -> Path:
    """Put the deep models' starter scores into one small file that can be committed.

    cfg: the config with the laptop's own output folders. The full scores folder is not in git, and
    the comparison has to run on Kaggle too."""
    arrays = {}
    for name in MODELS:
        for chan in cfg["starter_channels"]:
            ckpt = require_finished(cfg, name, load_channel_data(cfg, chan))
            s = load_saved_scores(cfg, name, chan)
            arrays |= {f"{name}_{chan}_val": s["val_scores"], f"{name}_{chan}_test": s["test_scores"],
                       f"{name}_{chan}_fingerprint": np.array(ckpt["fingerprint"]),
                       f"{name}_{chan}_best_epoch": np.array(ckpt["best_epoch"])}
    path = Path(cfg["outputs"]["results_dir"]) / LAPTOP_SCORES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def compare_starters(cfg: dict) -> tuple[list[dict], list[str]]:
    """Every starter score of this run next to the laptop's, row by row.

    Returns one row per finished model, and the names of those not finished yet. "Identical" means
    every validation and test score is equal to the last bit. Differences are absolute, in sensor units."""
    path = Path(cfg["outputs"]["results_dir"]) / LAPTOP_SCORES_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Laptop scores not found: {path}. Run `python -m src.full_run plan` first.")
    with np.load(path) as z:
        laptop = {k: z[k] for k in z.files}
    rows, missing = [], []
    for name in MODELS:
        for chan in cfg["starter_channels"]:
            key = f"{name}_{chan}"
            fp = fingerprint(run_settings(cfg, name, load_channel_data(cfg, chan)))
            if str(laptop[f"{key}_fingerprint"]) != fp:
                raise ValueError(f"{path.name}: {name} {chan} was trained with other settings, code or data")
            paths = output_paths(cfg, name, chan)
            if not _is_finished(paths, fp, lambda _line: None):
                missing.append(f"{name} {chan}")
                continue
            ckpt, here = load_checkpoint(paths["checkpoint"]), load_saved_scores(cfg, name, chan)
            val = np.abs(here["val_scores"] - laptop[f"{key}_val"])
            test = np.abs(here["test_scores"] - laptop[f"{key}_test"])
            mean_score = float(laptop[f"{key}_test"].mean())
            rows.append({
                "model": name, "chan": chan, "identical": not val.any() and not test.any(),
                "val_rows": len(val), "val_rows_different": int(np.count_nonzero(val)),
                "val_mean_difference": float(val.mean()), "val_max_difference": float(val.max()),
                "test_rows": len(test), "test_rows_different": int(np.count_nonzero(test)),
                "test_mean_difference": float(test.mean()), "test_max_difference": float(test.max()),
                "laptop_test_mean_score": mean_score,
                "test_mean_difference_pct": 100 * float(test.mean()) / mean_score if mean_score > 0 else math.nan,
                "laptop_best_epoch": int(laptop[f"{key}_best_epoch"]), "this_run_best_epoch": ckpt["best_epoch"],
                "device": ckpt["device"],
            })
    return rows, missing


def match_markdown(rows: list[dict], missing: list[str]) -> str:
    same = sum(r["identical"] for r in rows)
    lines = [f"{same} of {len(rows)} models give exactly the laptop's scores."
             + (f" Not finished yet: {', '.join(missing)}." if missing else "")]
    if rows:
        lines += ["", "| Model | Channel | Identical | Test rows that differ | Mean difference | Largest difference | "
                  "Laptop mean score | Mean difference / mean score | Best epoch, laptop / this run |",
                  "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        pct = r["test_mean_difference_pct"]
        share = "n/a" if math.isnan(pct) else f"{pct:.3g}%"  # nan: the laptop's scores are all 0
        lines.append(
            f"| {METHOD_NAMES[r['model']]} | {r['chan']} | {'yes' if r['identical'] else '**no**'} | "
            f"{r['test_rows_different']} of {r['test_rows']} | {r['test_mean_difference']:.3g} | "
            f"{r['test_max_difference']:.3g} | {r['laptop_test_mean_score']:.3g} | "
            f"{share} | {r['laptop_best_epoch']} / {r['this_run_best_epoch']} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- baselines


def score_baselines(cfg: dict, channels: list[str], log=print) -> None:
    """Fit Isolation Forest and PCA on every channel and save their scores, and the last-value scores."""
    for i, chan in enumerate(channels, start=1):
        rows = load_channel_rows(cfg, chan)
        data = load_channel_data(cfg, chan)
        scores = [score_baseline(cfg, rows, method) for method in BASELINES]
        val, test = last_value_scores(data.train[:, 0], data.test[:, 0], rows.val_first_row, rows.test_first_row)
        scores.append(ChannelScores(chan, "last_value", val, rows.val_first_row, test, rows.test_first_row, None))
        for s in scores:
            save_scores(cfg["outputs"]["scores_dir"], s, rows.mask)
        log(f"[{i}/{len(channels)}] {chan}: {', '.join(s.method for s in scores)}")


# ---------------------------------------------------------------- report


def check_starters(per_channel: list[dict], earlier: list[dict], starters: list[str]) -> int:
    """Detectors without a GPU or a seed order must give the same counts as in the starter tables.

    Returns the number of rows compared, and raises on the first difference."""
    n = 0
    for row in per_channel:
        if row["method"] not in SAME_AS_STARTER_RUN or row["chan"] not in starters:
            continue
        key = (row["method"], row["threshold"], row["chan"])
        match = [o for o in earlier if (o["method"], o["threshold"], o["chan"]) == key]
        if len(match) != 1:
            raise ValueError(f"no single row for {key} in the starter results")
        bad = [f for f in COUNT_FIELDS if not _same_value(row[f], match[0][f])]
        if bad:
            raise ValueError(f"{key} differs from the starter results in {bad}")
        n += 1
    if n == 0:
        raise ValueError("no starter rows to compare")
    return n


def starters_twice(summary: list[dict], earlier: list[dict]) -> list[dict]:
    """The deep models on the starter channels: trained on the laptop and in the full run."""
    fields = ("tp", "fp", "fn", "f1", "alarm_pct", "row_f1")
    out = []
    for row in (r for r in summary if r["method"] in MODELS):
        (old,) = [o for o in earlier if (o["method"], o["threshold"]) == (row["method"], row["threshold"])]
        out.append({"method": row["method"], "threshold": row["threshold"],
                    **{f"laptop_{f}": old[f] for f in fields}, **{f"full_run_{f}": row[f] for f in fields}})
    return out


def build_report(cfg: dict, channels: list[str], *, baselines_only: bool = False) -> dict:
    """Every table of the full run. With baselines_only the deep models are left out.

    It stops if the data, settings or code differ from the plan, if a deep model is missing or outdated,
    or if the deep models do not all come from one GPU."""
    check_plan(cfg, channels)
    missing = [] if baselines_only else unfinished_models(cfg, channels)
    if missing:
        shown = ", ".join(" ".join(pair) for pair in missing[:10]) + (", ..." if len(missing) > 10 else "")
        raise ValueError(
            f"{len(missing)} of {len(MODELS) * len(channels)} deep models are not trained with the current "
            f"settings, code and data in {cfg['outputs']['full_run_dir']}: {shown}"
        )
    gpu = None if baselines_only else check_one_gpu(cfg, [(m, c) for m in MODELS for c in channels])
    inp = load_inputs(cfg, channels)
    methods = [m for m in SAVED_METHODS if not (baselines_only and m in MODELS)]
    alarms = all_alarms(cfg, inp, {m: saved_scores(cfg, inp, m) for m in methods})
    nasa = reference_predictions(cfg["paths"]["nasa_results"], inp.labels)
    alarms.append(Alarms("nasa_reference", "telemanom dynamic (published)", "", nasa, {c: {} for c in channels}))

    other_scaling = channels_with_other_scaling(cfg, inp)
    groups = {"all": channels, "without_other_scaling": [c for c in channels if c not in other_scaling]}
    summary, unchecked = {}, {}
    for group, chans in groups.items():
        table, rows, unchecked[group] = score_all(cfg, replace(inp, channels=chans), alarms)
        summary[group] = [{"group": group, **r} for r in table]
        if group == "all":
            # 20 seeds x 81 channels of random rows would hide the rest. The summary has their mean and std.
            per_channel = [{**r, "test_sensor_spans_minus1_to_1": r["chan"] not in other_scaling}
                           for r in rows if r["method"] != "random"]

    results_dir = Path(cfg["outputs"]["results_dir"])
    starters = list(cfg["starter_channels"])
    n_same = check_starters(per_channel, read_rows(results_dir / "phase6_starters_per_channel.csv"), starters)
    rep = {"inputs": inp, "groups": groups, "other_scaling": other_scaling, "summary": summary,
           "unchecked": unchecked, "per_channel": per_channel, "n_same_as_starters": n_same,
           "baselines_only": baselines_only, "gpu": gpu}
    if not baselines_only:
        data = {c: load_channel_data(cfg, c) for c in channels}
        ckpts = {(m, c): load_checkpoint(output_paths(cfg, m, c)["checkpoint"]) for m in MODELS for c in channels}
        table, _, _ = score_all(cfg, replace(inp, channels=starters), [a for a in alarms if a.method in MODELS])
        rep |= {"training": training_summary(cfg, data, ckpts), "comparison": last_value_comparison(cfg, inp.rows),
                "starters_match": compare_starters(cfg)[0],
                "starters_twice": starters_twice(table, read_rows(results_dir / "phase6_starters_summary.csv"))}
    return rep


def group_heading(rep: dict, group: str) -> str:
    chans = rep["groups"][group]
    events = count_events(rep["inputs"].labels, chans)
    title = ("All labelled channels" if group == "all"
             else "Without the channels whose test sensor does not span [-1, 1]")
    return (f"## {title}\n\n{len(chans)} channels, {sum(events.values())} events ({events['point']} point, "
            f"{events['contextual']} contextual).")


def last_value_markdown(comparison: list[dict]) -> str:
    """How often the LSTM's validation error is below the last-value error."""
    exact = [r for r in comparison if r["last_value_val_mse"] == 0]
    rest = [r for r in comparison if r["last_value_val_mse"] > 0]
    lost = [r["chan"] for r in rest if not r["lstm_beats_last_value"]]
    return (
        f"- On {len(exact)} channels the sensor does not change in the validation rows. Last value makes no error "
        f"there, so the LSTM cannot beat it: {', '.join(r['chan'] for r in exact) or 'none'}.\n"
        f"- On the other {len(rest)}, the LSTM has the lower validation MSE on {len(rest) - len(lost)}. "
        f"It does not beat last value on {len(lost)}: {', '.join(lost) or 'none'}.\n\n"
        "Both errors of every channel are in `phase7_lstm_vs_last_value.csv`."
    )


def starters_markdown(rows: list[dict]) -> str:
    lines = ["| Method | Threshold | Laptop TP/FP/FN | Laptop rows under alarm | Laptop row F1 | "
             "Full run TP/FP/FN | Full run rows under alarm | Full run row F1 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cells = [f"{r[f'{side}_tp']}/{r[f'{side}_fp']}/{r[f'{side}_fn']} | {r[f'{side}_alarm_pct']:.3f}% | "
                 f"{r[f'{side}_row_f1']:.3f}" for side in ("laptop", "full_run")]
        lines.append(f"| {METHOD_NAMES[r['method']]} | {r['threshold']} | {' | '.join(cells)} |")
    return "\n".join(lines)


def write_report(cfg: dict, rep: dict) -> Path:
    results_dir = Path(cfg["outputs"]["results_dir"])
    inp = rep["inputs"]
    write_csv(results_dir / "phase7_summary.csv", SUMMARY_FIELDS, [r for t in rep["summary"].values() for r in t])
    write_csv(results_dir / "phase7_per_channel.csv", PER_CHANNEL_FIELDS, rep["per_channel"])
    still = [c for c in inp.channels if inp.rows[c].sensor_constant]
    parts = [
        "# Phase 7 results: every labelled channel, static and dynamic threshold",
        f"Scored rows: W = {inp.window} to the end of each test file. Written by `python -m src.full_run report`; "
        "every number comes from `phase7_summary.csv`, `phase7_per_channel.csv`"
        + (". " if rep["baselines_only"] else ", `phase7_training_summary.csv`, `phase7_lstm_vs_last_value.csv`, "
           "`phase7_starters_twice.csv` and `phase7_starter_scores_match.csv`. ")
        + "The per-channel file leaves out the random detector, whose 20 seeds are summed up in the table. "
        "No point adjustment. The columns are explained in `phase6_starters_table.md`.",
    ]
    if rep["baselines_only"]:
        parts.append("**LSTM forecaster and 1D-CNN autoencoder: not run yet on all channels.**")
    for group, table in rep["summary"].items():
        parts += [group_heading(rep, group), markdown_table(table, CHANCE_COLUMNS)]
    parts.append(
        f"Left out of the second table ({len(rep['other_scaling'])}): {', '.join(rep['other_scaling'])}. NASA says the "
        "sensor was scaled with the test file's minimum and maximum. That gives a range of exactly [-1, 1], which "
        "these channels do not have.\n\n"
        f"The training sensor never changes in {len(still)} channels: {', '.join(still)}. They are in both tables "
        "unless listed above, and marked in `phase7_per_channel.csv`.\n\n"
        f"Check: {rep['n_same_as_starters']} rows of the starter channels (Isolation Forest, PCA, last value, NASA) "
        "are identical to `phase6_starters_per_channel.csv`."
    )
    if not rep["baselines_only"]:
        write_rows(results_dir / "phase7_training_summary.csv", rep["training"])
        write_rows(results_dir / "phase7_lstm_vs_last_value.csv", rep["comparison"])
        write_rows(results_dir / "phase7_starters_twice.csv", rep["starters_twice"])
        write_rows(results_dir / f"phase7_{MATCH_FILE}", rep["starters_match"])
        cnn = [r for rows in rep["unchecked"].values() for r in rows if r["method"] == "cnn"]
        hours = sum(r["train_seconds"] for r in rep["training"]) / 3600
        early = sum(r["stopped_early"] for r in rep["training"])
        parts += [
            "## The CNN without the sensor check\n\nAll channels first, then without the channels listed above.",
            markdown_table(cnn, CHANCE_COLUMNS),
            "## LSTM against the last-value forecast (validation rows)",
            last_value_markdown(rep["comparison"]),
            "## The starter channels, trained twice\n\nThe tables above use the full run. The laptop results are "
            "those of `phase6_starters_table.md`: same settings and code, but other hardware and another PyTorch "
            "version (2.11.0 on Kaggle, 2.15.0 on the laptop). The two causes can't be told apart here.",
            starters_markdown(rep["starters_twice"]),
            "The scores themselves, row by row. The LSTM can't match exactly, because its dropout masks come from "
            "the GPU's own random generator. The CNN has no dropout. Its differences start as rounding, from the "
            "other hardware and the other PyTorch version, and grow during training.",
            match_markdown(rep["starters_match"], []),
            f"## Training\n\n{len(rep['training'])} models, all trained on one kind of GPU ({rep['gpu']}), {hours:.2f} "
            f"hours of training in total. {early} stopped early, the others ran all {cfg['deep']['max_epochs']} "
            f"epochs. Sessions, versions and GPU: `full_run/{RUN_INFO_FILE}`.",
        ]
    path = results_dir / "phase7_table.md"
    path.write_text("\n\n".join(p.strip("\n") for p in parts) + "\n", encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Every detector on every labelled channel.")
    parser.add_argument("command", choices=("plan", "baselines", "smoke", "train", "status", "starters", "report"))
    parser.add_argument("--data-dir", help="folder with train/ and test/ (default: the one in config.yaml)")
    parser.add_argument("--out-dir", help="folder for scores, checkpoints and loss histories (default: config.yaml)")
    parser.add_argument("--cpu", action="store_true", help="smoke, train: allow a trial without a GPU. "
                        "`report` refuses models trained that way")
    parser.add_argument("--baselines-only", action="store_true", help="report: without the deep models")
    args = parser.parse_args(argv)

    laptop_cfg = load_config()
    cfg = full_config(laptop_cfg, args.data_dir, args.out_dir)
    set_seed(cfg["seed"])
    channels = full_channels(cfg)
    results_dir = Path(cfg["outputs"]["results_dir"])

    if args.command == "plan":
        rows = training_plan(cfg, channels)
        write_rows(results_dir / PLAN_FILE, rows)
        print(f"{len(rows)} models on {len(channels)} channels, "
              f"{sum(r['n_train_windows'] for r in rows) // len(MODELS)} training windows per model type. "
              f"Wrote {results_dir / PLAN_FILE}")
        print(f"Wrote {save_laptop_scores(laptop_cfg)}")
    elif args.command == "baselines":
        score_baselines(cfg, channels)
        print(f"Saved scores in {cfg['outputs']['scores_dir']}")
    elif args.command == "smoke":
        smoke_test(cfg, prepare_device(args.cpu))
        check_plan(cfg, channels)
        print(f"Smoke test passed. Data, settings, code and layers match {PLAN_FILE}")
    elif args.command == "train":
        device = prepare_device(args.cpu)
        check_plan(cfg, channels)
        print(f"Data, settings and code match {PLAN_FILE}", flush=True)
        runs = train_everything(cfg, channels, device, cfg["full_run"]["max_hours"],
                                log=lambda line: print(line, flush=True))
        print(f"Trained {sum(r.status == 'trained' for r in runs)}, "
              f"skipped {sum(r.status == 'skipped' for r in runs)} finished earlier")
    elif args.command == "status":
        check_plan(cfg, channels)
        status = save_status(cfg, channels)
        print(f"Finished: {status['finished']} of {status['total']} models")
        if status["unfinished"]:
            print("Not finished: " + ", ".join(status["unfinished"]))
            raise SystemExit(NOT_FINISHED)
    elif args.command == "starters":
        rows, missing = compare_starters(cfg)
        print(match_markdown(rows, missing))
        if rows:
            write_rows(Path(cfg["outputs"]["full_run_dir"]) / MATCH_FILE, rows)
            print(f"\nWrote {Path(cfg['outputs']['full_run_dir']) / MATCH_FILE}")
    elif args.command == "report":
        rep = build_report(cfg, channels, baselines_only=args.baselines_only)
        path = write_report(cfg, rep)
        print(path.read_text(encoding="utf-8"))
        print(f"Wrote {path} and the phase7 CSV files next to it")


if __name__ == "__main__":
    main()
