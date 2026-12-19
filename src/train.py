"""Train the LSTM forecaster and the 1D-CNN autoencoder, one model per channel.

For each channel:
- the training file is cut by time (src.dataset.time_split): targets are rows W..T-1, the
  first 80% train the model, the last 20% are validation. Test rows are never used for
  training, early stopping or the threshold.
- the array is reduced to column 0 plus the flags that channel_feature_mask keeps (F
  columns), then windows are built lazily by src.dataset.WindowDataset;
- Adam, MSE loss, batches of 64, at most 100 epochs. Only training batches are shuffled.
  Early stopping: stop when the validation loss has not improved by at least 0.0003 for
  10 epochs, then restore the weights of the epoch with the lowest validation loss
  (which may be an epoch that improved by less than 0.0003);
- every seed is reset before each channel, so a channel's result does not depend on
  which channels were trained before it.

Validation loss is the mean squared error of the prediction for each validation target
row t, which is the square of the score that row gets. For the CNN that is the last window
position only. It is trained on the error over the whole window, so a validation loss over
the whole window would partly measure rows it was trained on.

Scores are |prediction for row t - sensor[t]|, computed in eval() mode without gradients.
Item i of the test scores belongs to raw test row W + i, item i of the validation scores to
training row cut + i (cut = W + number of training targets), the same format as the
baselines, so the same threshold code applies.

Resume: each channel saves its scores, its loss history and finally a checkpoint, whose
fingerprint covers every setting that affects training, a hash of the data files, and a hash
of the code that trains and scores (see _code_sha256). A channel whose checkpoint fingerprint
and saved scores still match is skipped; if anything changed, it is trained again from scratch.
Editing only the report or the plots does not change the fingerprint.

Run from the repo root:
  python -m src.train overfit   # step a: overfit 16 fixed A-4 windows, both models
  python -m src.train time      # step b: time one A-4 epoch, estimate the full run
  python -m src.train train     # step c: train both models on the starter channels
  python -m src.train report    # step d: results table, comparison and figures
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as nnf
from torch.utils.data import DataLoader

from src.baselines import (
    NUMERIC_FIELDS,
    PER_CHANNEL_FIELDS,
    SUMMARY_FIELDS,
    ChannelRows,
    ChannelScores,
    last_value_scores,
    load_channel_rows,
    markdown_table,
    per_channel_markdown,
    per_channel_row,
    save_scores,
    score_ranges,
    static_detect,
    summary_row,
    write_csv,
)
from src.dataset import (
    WindowDataset,
    channel_feature_mask,
    load_channel,
    parse_labels,
    sensor_is_constant,
    time_split,
)
from src.model import MODELS, WINDOW_MODE, build_model, count_parameters
from src.reference import reference_predictions
from src.utils import load_config, set_seed

CHECKPOINT_FORMAT = 1


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data


@dataclass(frozen=True)
class ChannelData:
    """One channel's arrays for the deep models, already reduced to the kept columns."""

    chan: str
    spacecraft: str
    mask: np.ndarray  # one bool per raw column; True = the models use it (column 0 always)
    train: np.ndarray  # whole training file, kept columns only, (T_train, F)
    test: np.ndarray  # whole test file, kept columns only, (T_test, F)
    train_targets: range  # training rows W..cut-1
    val_targets: range  # training rows cut..T_train-1
    sensor_constant: bool  # column 0 never changes in training rows 0..cut-1
    train_sha256: str  # hash of the raw training file as loaded
    test_sha256: str

    @property
    def n_features(self) -> int:
        return int(self.train.shape[1])


def _sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_channel_data(cfg: dict, chan: str) -> ChannelData:
    """Load one channel, check it against its label row, and apply the feature mask."""
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    if chan not in labels:
        raise KeyError(f"{chan} has no label row, so it is not modelled")
    info = labels[chan]
    n_features = cfg["data"]["n_features"][info.spacecraft]
    window = cfg["data"]["window"]
    data_dir = cfg["paths"]["data_dir"]
    train = load_channel(chan, "train", data_dir, n_features)
    test = load_channel(chan, "test", data_dir, n_features)
    if len(test) != info.num_values:
        raise ValueError(f"{chan}: the test file has {len(test)} rows, the labels say {info.num_values}")
    if len(test) <= window:
        raise ValueError(f"{chan}: the test file has {len(test)} rows, no more than W = {window}")
    train_targets, val_targets = time_split(len(train), window, cfg["data"]["val_fraction"])
    mask = channel_feature_mask(cfg, chan)  # built from training rows 0..cut-1 only
    if not mask[0]:
        raise AssertionError("the feature mask must always keep column 0")
    return ChannelData(
        chan=chan,
        spacecraft=info.spacecraft,
        mask=mask,
        train=np.ascontiguousarray(train[:, mask]),
        test=np.ascontiguousarray(test[:, mask]),
        train_targets=train_targets,
        val_targets=val_targets,
        sensor_constant=sensor_is_constant(train[: train_targets.stop], cfg["data"]["constant_tol"]),
        train_sha256=_sha256(train),
        test_sha256=_sha256(test),
    )


def make_datasets(data: ChannelData, window: int, mode: str) -> tuple[WindowDataset, WindowDataset, WindowDataset]:
    """Training, validation and test windows. Training and validation come from the
    training file only, test windows from the test file only."""
    return (
        WindowDataset(data.train, window, mode=mode, targets=data.train_targets),
        WindowDataset(data.train, window, mode=mode, targets=data.val_targets),
        WindowDataset(data.test, window, mode=mode),
    )


# ---------------------------------------------------------------- scoring


@torch.no_grad()
def predict(model: torch.nn.Module, dataset: WindowDataset, batch_size: int,
            device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """(prediction, actual sensor value) for each target row of the dataset, in eval() mode.

    eval() turns dropout off, so scoring the same windows twice gives the same numbers.
    The model is left in eval() mode; the training loop puts it back in train() mode.
    """
    if dataset.mode != model.window_mode:
        raise ValueError(f"the model needs {model.window_mode} windows, got {dataset.mode} windows")
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
    preds, actuals = [], []
    for x, y in loader:
        preds.append(model.predict_row(x.to(device)).float().cpu())
        actuals.append(y if dataset.mode == "forecast" else y[:, -1])  # sensor[t] in both modes
    pred = torch.cat(preds).numpy()
    actual = torch.cat(actuals).numpy()
    if pred.shape != (len(dataset),) or actual.shape != (len(dataset),):
        raise AssertionError(f"expected {len(dataset)} predictions, got {pred.shape} and {actual.shape}")
    return pred, actual


def row_scores(pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """|prediction - actual| in float64. Raises on NaN or infinite values."""
    scores = np.abs(pred.astype(np.float64) - actual.astype(np.float64))
    if not np.isfinite(scores).all():
        raise ValueError(f"{int((~np.isfinite(scores)).sum())} scores are NaN or infinite")
    return scores


def score_dataset(model: torch.nn.Module, dataset: WindowDataset, batch_size: int,
                  device: torch.device) -> np.ndarray:
    return row_scores(*predict(model, dataset, batch_size, device))


# ---------------------------------------------------------------- training


class EarlyStopping:
    """Patience counter and lowest-loss tracker. Call update(loss) once per epoch.

    Two separate rules:
    - stop: once the loss has not gone below (reference - min_delta) for `patience` epochs
      in a row. The reference is the last loss that did.
    - restore: the epoch with the lowest loss of all, even if it beat the one before it
      by less than min_delta. On a tie the earlier epoch is kept.
    """

    def __init__(self, patience: int, min_delta: float) -> None:
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
            raise ValueError(f"patience must be a positive int, got {patience!r}")
        if not min_delta >= 0:
            raise ValueError(f"min_delta must be at least 0, got {min_delta!r}")
        self.patience = patience
        self.min_delta = min_delta
        self.epoch = 0
        self.lowest = math.inf
        self.lowest_epoch = 0
        self.reference = math.inf
        self.wait = 0

    def update(self, loss: float) -> bool:
        """Record one epoch's validation loss. True when it is the lowest so far."""
        if not math.isfinite(loss):
            raise ValueError(f"epoch {self.epoch + 1}: validation loss is {loss}")
        self.epoch += 1
        is_lowest = loss < self.lowest
        if is_lowest:
            self.lowest, self.lowest_epoch = loss, self.epoch
        if loss < self.reference - self.min_delta:
            self.reference, self.wait = loss, 0
        else:
            self.wait += 1
        return is_lowest

    @property
    def stop(self) -> bool:
        return self.wait >= self.patience


@dataclass(frozen=True)
class EpochLog:
    epoch: int
    train_loss: float
    val_loss: float
    seconds: float


@dataclass(frozen=True)
class FitResult:
    best_epoch: int
    best_val_loss: float
    history: tuple[EpochLog, ...]

    @property
    def epochs_run(self) -> int:
        return len(self.history)


def train_one_epoch(model: torch.nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    device: torch.device) -> float:
    """One pass over the training windows. Returns the mean loss per window.

    The LSTM's target is sensor[t]; the CNN's target is column 0 of its whole window.
    """
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nnf.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)
        n += len(x)
    return total / n


def fit(cfg: dict, model: torch.nn.Module, train_ds: WindowDataset, val_ds: WindowDataset,
        device: torch.device, log=print, tag: str = "") -> FitResult:
    """Train with early stopping, then load the weights of the lowest-validation-loss epoch."""
    deep = cfg["deep"]
    generator = torch.Generator().manual_seed(cfg["seed"])  # shuffles training batches only
    loader = DataLoader(train_ds, batch_size=deep["batch_size"], shuffle=True, generator=generator,
                        num_workers=0, drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=deep["learning_rate"])
    stopper = EarlyStopping(deep["patience"], deep["min_delta"])
    best_state = None
    history = []
    for epoch in range(1, deep["max_epochs"] + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, loader, optimizer, device)
        val_scores = score_dataset(model, val_ds, deep["score_batch_size"], device)
        val_loss = float(np.mean(np.square(val_scores)))
        if stopper.update(val_loss):
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        seconds = time.perf_counter() - start
        history.append(EpochLog(epoch, train_loss, val_loss, seconds))
        log(f"{tag}epoch {epoch:2d}/{deep['max_epochs']}  train {train_loss:.6f}  val {val_loss:.6f}  "
            f"(lowest {stopper.lowest:.6f} at epoch {stopper.lowest_epoch}, wait {stopper.wait})  {seconds:.1f} s")
        if stopper.stop:
            break
    if best_state is None:
        raise AssertionError("no epoch was run")
    model.load_state_dict(best_state)
    return FitResult(stopper.lowest_epoch, stopper.lowest, tuple(history))


# ---------------------------------------------------------------- one channel, with resume


def run_settings(cfg: dict, name: str, data: ChannelData) -> dict:
    """Everything that changes a channel's trained model or its scores. Its hash is the
    checkpoint fingerprint; the overfit check settings are not part of it."""
    deep = cfg["deep"]
    return {
        "model": name,
        "chan": data.chan,
        "seed": cfg["seed"],
        "window": cfg["data"]["window"],
        "val_fraction": cfg["data"]["val_fraction"],
        "constant_tol": cfg["data"]["constant_tol"],
        "training": {k: deep[k] for k in ("learning_rate", "batch_size", "max_epochs", "patience",
                                          "min_delta", "score_batch_size")},
        "architecture": deep[name],
        "layers": repr(build_model(cfg, name, data.n_features)),  # readable in the checkpoint
        # The layers alone miss a change in what forward() or predict_row() does with them.
        "code_sha256": CODE_SHA256,
        "mask": [int(i) for i in np.flatnonzero(data.mask)],
        "train_sha256": data.train_sha256,
        "test_sha256": data.test_sha256,
    }


def fingerprint(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()


def scores_sha256(val: np.ndarray, val_first_row: int, test: np.ndarray, test_first_row: int) -> str:
    h = hashlib.sha256()
    for arr in (np.asarray(val, dtype=np.float64), np.asarray(test, dtype=np.float64)):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(f"{int(val_first_row)},{int(test_first_row)}".encode())
    return h.hexdigest()


def output_paths(cfg: dict, name: str, chan: str) -> dict[str, Path]:
    out = cfg["outputs"]
    return {
        "checkpoint": Path(out["checkpoints_dir"]) / name / f"{chan}.pt",
        "scores": Path(out["scores_dir"]) / name / f"{chan}.npz",
        "history": Path(out["loss_history_dir"]) / name / f"{chan}.csv",
    }


def load_checkpoint(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a checkpoint written by this code (format {CHECKPOINT_FORMAT})")
    return ckpt


def _is_finished(paths: dict[str, Path], fp: str, log) -> bool:
    """True when the checkpoint has this fingerprint and the saved scores are the ones it recorded."""
    if not paths["checkpoint"].is_file():
        return False
    ckpt = load_checkpoint(paths["checkpoint"])
    if ckpt["fingerprint"] != fp:
        log(f"  settings, code or data changed since {paths['checkpoint'].name} was saved: training again")
        return False
    if not paths["scores"].is_file():
        log(f"  {paths['scores']} is missing: training again")
        return False
    with np.load(paths["scores"]) as z:
        saved = scores_sha256(z["val_scores"], z["val_first_row"], z["test_scores"], z["test_first_row"])
    if saved != ckpt["scores_sha256"]:
        log(f"  {paths['scores']} does not match its checkpoint: training again")
        return False
    if not paths["history"].is_file():
        _write_history(paths["history"], ckpt["history"], ckpt["best_epoch"])
    return True


def require_finished(cfg: dict, name: str, data: ChannelData) -> dict:
    """The channel's checkpoint, or an error if it is missing or was trained with other settings,
    other code or other data, so a report can never mix old results with new settings or code."""
    paths = output_paths(cfg, name, data.chan)
    reasons: list[str] = []
    if not _is_finished(paths, fingerprint(run_settings(cfg, name, data)), reasons.append):
        raise ValueError(f"{name} {data.chan} is not trained with the current settings and code. "
                         f"Run `python -m src.train train` first. {' '.join(reasons).strip()}")
    return load_checkpoint(paths["checkpoint"])


HISTORY_FIELDS = ["epoch", "train_loss", "val_loss", "seconds", "best_epoch"]


def _write_history(path: Path, history: list[list[float]], best_epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HISTORY_FIELDS)
        for epoch, train_loss, val_loss, seconds in history:
            writer.writerow([int(epoch), repr(float(train_loss)), repr(float(val_loss)),
                             f"{seconds:.3f}", int(int(epoch) == best_epoch)])


def _atomic_torch_save(obj: dict, path: Path) -> None:
    """Write to a temporary file, then rename: an interrupted run never leaves half a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@dataclass
class ChannelRun:
    model: str
    chan: str
    status: str  # "trained" or "skipped"
    checkpoint: dict = field(repr=False)


def train_channel(cfg: dict, name: str, chan: str, device: torch.device | None = None,
                  log=print) -> ChannelRun:
    """Train one model on one channel, save scores, loss history and checkpoint; or skip it
    if a finished checkpoint with the same settings, code and data already exists."""
    if name not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {name!r}")
    device = device or get_device()
    window = cfg["data"]["window"]
    data = load_channel_data(cfg, chan)
    settings = run_settings(cfg, name, data)
    fp = fingerprint(settings)
    paths = output_paths(cfg, name, chan)
    if _is_finished(paths, fp, log):
        log(f"{name} {chan}: finished earlier with the same settings and code, skipped")
        return ChannelRun(name, chan, "skipped", load_checkpoint(paths["checkpoint"]))

    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    set_seed(cfg["seed"])  # before building the model: same start for every channel, in any order
    model = build_model(cfg, name, data.n_features).to(device)
    train_ds, val_ds, test_ds = make_datasets(data, window, WINDOW_MODE[name])
    log(f"{name} {chan}: F = {data.n_features}, {count_parameters(model)} parameters, "
        f"{len(train_ds)} training / {len(val_ds)} validation / {len(test_ds)} test windows, {device}")
    start = time.perf_counter()
    result = fit(cfg, model, train_ds, val_ds, device, log=log, tag=f"  {name} {chan} ")
    train_seconds = time.perf_counter() - start

    batch = cfg["deep"]["score_batch_size"]
    val_scores = score_dataset(model, val_ds, batch, device)
    test_scores = score_dataset(model, test_ds, batch, device)
    if len(test_scores) != len(data.test) - window:
        raise AssertionError(f"{chan}: {len(test_scores)} test scores for {len(data.test)} rows")
    restored_loss = float(np.mean(np.square(val_scores)))
    if not math.isclose(restored_loss, result.best_val_loss, rel_tol=1e-5, abs_tol=1e-12):
        raise AssertionError(
            f"{name} {chan}: restored weights give validation loss {restored_loss}, "
            f"but the best epoch had {result.best_val_loss}"
        )

    scores = ChannelScores(chan=chan, method=name, val=val_scores, val_first_row=data.val_targets.start,
                           test=test_scores, test_first_row=window, n_components=None)
    save_scores(cfg["outputs"]["scores_dir"], scores, data.mask)
    history = [[e.epoch, e.train_loss, e.val_loss, e.seconds] for e in result.history]
    _write_history(paths["history"], history, result.best_epoch)
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "fingerprint": fp,
        "settings": settings,
        "model": name,
        "chan": chan,
        "n_features": data.n_features,
        "n_parameters": count_parameters(model),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "epochs_run": result.epochs_run,
        "history": history,
        "train_seconds": train_seconds,
        "device": str(device),
        "torch_version": str(torch.__version__),  # a plain str: weights_only loading refuses TorchVersion
        "scores_sha256": scores_sha256(val_scores, data.val_targets.start, test_scores, window),
    }
    _atomic_torch_save(checkpoint, paths["checkpoint"])  # written last: it marks the channel as finished
    log(f"{name} {chan}: best epoch {result.best_epoch} of {result.epochs_run}, "
        f"validation MSE {result.best_val_loss:.6f}, {train_seconds:.0f} s")
    return ChannelRun(name, chan, "trained", checkpoint)


def _code_sha256() -> dict[str, str]:
    """One hash per piece of code that can change a model's weights or scores.

    The whole of src/model.py and src/dataset.py count, comments included. From this file only
    the functions below count, so editing the report or the plots never forces a retrain. A new
    function that affects training or scoring must be added to the list. Files are read as text,
    so Windows and Linux line endings give the same hash.
    """
    here = Path(__file__).resolve().parent
    source = {f"src/{name}": (here / name).read_text(encoding="utf-8") for name in ("model.py", "dataset.py")}
    for part in (ChannelData, load_channel_data, make_datasets, predict, row_scores, score_dataset,
                 EarlyStopping, train_one_epoch, fit, train_channel, set_seed):
        source[part.__name__] = inspect.getsource(part)
    return {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in source.items()}


# Read once, at import. If it were read again for each channel, editing a file during a long run
# would mark results of the old code, which is still the one running, as results of the new code.
CODE_SHA256 = _code_sha256()


def model_from_checkpoint(cfg: dict, ckpt: dict, device: torch.device | None = None) -> torch.nn.Module:
    model = build_model(cfg, ckpt["model"], ckpt["n_features"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device or torch.device("cpu")).eval()


def train_all(cfg: dict, names: list[str], channels: list[str], device: torch.device | None = None,
              log=print) -> list[ChannelRun]:
    """Train every model on every channel, one channel at a time. Each channel is saved as soon
    as it is done, so an interrupted run continues where it stopped."""
    runs = []
    for name in names:
        for chan in channels:
            runs.append(train_channel(cfg, name, chan, device, log))
    return runs


# ---------------------------------------------------------------- step a: overfit check


def overfit_check(cfg: dict, name: str, chan: str, device: torch.device | None = None) -> dict:
    """Train on a few fixed training windows with dropout off, until the model memorises them.

    A model that cannot fit 16 windows has a bug (wrong target, wrong shape, a detached
    graph). The reference is the loss of always predicting the targets' mean, so the ratio
    does not depend on the targets' scale. For the CNN the targets are all 16 x W values.
    """
    device = device or get_device()
    p = cfg["deep"]["overfit"]
    data = load_channel_data(cfg, chan)
    train_ds, _, _ = make_datasets(data, cfg["data"]["window"], WINDOW_MODE[name])
    picks = np.linspace(0, len(train_ds) - 1, p["n_windows"]).round().astype(int)
    if len(np.unique(picks)) != p["n_windows"]:
        raise ValueError(f"{chan} has too few training windows for {p['n_windows']} distinct ones")
    x = torch.stack([train_ds[int(i)][0] for i in picks]).to(device)
    y = torch.stack([train_ds[int(i)][1] for i in picks]).to(device)

    no_dropout = copy.deepcopy(cfg)
    if name == "lstm":
        no_dropout["deep"]["lstm"]["dropout"] = 0.0
    set_seed(cfg["seed"])
    model = build_model(no_dropout, name, data.n_features).to(device)
    if any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules()):
        raise AssertionError("dropout must be off for the overfit check")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["deep"]["learning_rate"])
    mean_loss = float(torch.mean((y - y.mean()) ** 2))
    start = time.perf_counter()
    model.train()
    with torch.no_grad():
        initial = float(nnf.mse_loss(model(x), y))
    for _ in range(p["steps"]):
        optimizer.zero_grad(set_to_none=True)
        loss = nnf.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final = float(nnf.mse_loss(model(x), y))
    ratio = final / mean_loss
    return {
        "model": name,
        "chan": chan,
        "n_windows": p["n_windows"],
        "target_rows": " ".join(str(train_ds.target_rows[int(i)]) for i in picks),
        "n_target_values": int(y.numel()),
        "steps": p["steps"],
        "initial_loss": initial,
        "final_loss": final,
        "mean_prediction_loss": mean_loss,
        "ratio": ratio,
        "max_ratio": p["max_ratio"],
        "passed": ratio < p["max_ratio"],
        "seconds": round(time.perf_counter() - start, 1),
    }


# ---------------------------------------------------------------- step b: timing


def time_one_epoch(cfg: dict, name: str, chan: str, device: torch.device | None = None) -> dict:
    """Time one training epoch, one validation pass and one test-scoring pass on one channel."""
    device = device or get_device()
    data = load_channel_data(cfg, chan)
    train_ds, val_ds, test_ds = make_datasets(data, cfg["data"]["window"], WINDOW_MODE[name])
    set_seed(cfg["seed"])
    model = build_model(cfg, name, data.n_features).to(device)
    deep = cfg["deep"]
    loader = DataLoader(train_ds, batch_size=deep["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(cfg["seed"]), num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=deep["learning_rate"])
    t0 = time.perf_counter()
    train_one_epoch(model, loader, optimizer, device)
    t1 = time.perf_counter()
    score_dataset(model, val_ds, deep["score_batch_size"], device)
    t2 = time.perf_counter()
    score_dataset(model, test_ds, deep["score_batch_size"], device)
    t3 = time.perf_counter()
    return {
        "model": name, "chan": chan, "device": str(device), "threads": torch.get_num_threads(),
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
        "train_seconds": t1 - t0, "val_seconds": t2 - t1, "test_seconds": t3 - t2,
    }


def estimate_run(cfg: dict, timing: dict, channels: list[str]) -> list[dict]:
    """Worst-case time per channel for one model: every epoch runs (no early stop), plus the
    final validation and test scoring. Scaled from the measured channel by window counts."""
    per_train = timing["train_seconds"] / timing["n_train"]
    per_score = (timing["val_seconds"] + timing["test_seconds"]) / (timing["n_val"] + timing["n_test"])
    epochs = cfg["deep"]["max_epochs"]
    out = []
    for chan in channels:
        data = load_channel_data(cfg, chan)
        n_train, n_val = len(data.train_targets), len(data.val_targets)
        n_test = len(data.test) - cfg["data"]["window"]
        seconds = epochs * (n_train * per_train + n_val * per_score) + (n_val + n_test) * per_score
        out.append({"model": timing["model"], "chan": chan, "n_train": n_train, "n_val": n_val,
                    "n_test": n_test, "max_epochs": epochs, "estimated_seconds": seconds})
    return out


# ---------------------------------------------------------------- csv helper


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"nothing to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in row.items()})


def read_rows(path: Path) -> list[dict]:
    """Read a results CSV, turning numbers back into int or float ("nan" stays a float)."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Results file not found: {path}")

    def value(text: str) -> object:
        for kind in (int, float):
            try:
                return kind(text)
            except ValueError:
                pass
        return text

    with Path(path).open(newline="", encoding="utf-8") as f:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(f)]


# ---------------------------------------------------------------- step d: results table and figures

# Light-mode chart colours: categorical slots 1 and 2, text inks, a neutral band for labels.
BLUE, ORANGE, INK, INK_2, GRID, LABEL_BAND = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#d9d9d9"
TABLE_ORDER = ["isolation_forest", "pca", "lstm", "cnn", "random", "last_value", "nasa_reference"]


def _same_value(a: object, b: object) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        a, b = float(a), float(b)
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)
    return a == b


def _check_matches_phase4(new: list[dict], old: list[dict], keys: list[str], fields: list[str], what: str) -> None:
    """Raise unless every row of `new` equals the Phase 4 row with the same keys."""
    for row in new:
        match = [o for o in old if all(str(o[k]) == str(row[k]) for k in keys)]
        if len(match) != 1:
            raise ValueError(f"{what}: no single Phase 4 row for {[row[k] for k in keys]}")
        bad = [f for f in fields if not _same_value(row[f], match[0][f])]
        if bad:
            raise ValueError(f"{what} {[row[k] for k in keys]} differs from Phase 4 in {bad}")


def load_saved_scores(cfg: dict, method: str, chan: str) -> dict:
    path = Path(cfg["outputs"]["scores_dir"]) / method / f"{chan}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Saved scores not found: {path}. Run the step that writes them first.")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def last_value_comparison(cfg: dict, rows_by_chan: dict[str, ChannelRows]) -> list[dict]:
    """Validation MSE of the LSTM and the CNN next to the last-value forecast, from saved scores."""
    out = []
    for chan, rows in rows_by_chan.items():
        lv = load_saved_scores(cfg, "last_value", chan)["val_scores"]
        mse = {m: float(np.mean(np.square(load_saved_scores(cfg, m, chan)["val_scores"]))) for m in ("lstm", "cnn")}
        lv_mse = float(np.mean(np.square(lv)))
        out.append({
            "chan": chan,
            "sensor_constant_in_training": rows.sensor_constant,
            "val_rows": f"{rows.val_first_row}-{rows.val_first_row + len(lv) - 1}",
            "n_val": len(lv),
            "lstm_val_mse": mse["lstm"],
            "last_value_val_mse": lv_mse,
            "lstm_beats_last_value": mse["lstm"] < lv_mse,
            "lstm_over_last_value": mse["lstm"] / lv_mse if lv_mse > 0 else math.nan,
            "cnn_val_mse": mse["cnn"],
            "cnn_beats_last_value": mse["cnn"] < lv_mse,
        })
    return out


def training_summary(cfg: dict, data_by_chan: dict[str, ChannelData],
                     checkpoints: dict[tuple[str, str], dict]) -> list[dict]:
    """One row per trained model: windows, best epoch, validation MSE, time."""
    out = []
    for name in MODELS:
        for chan, data in data_by_chan.items():
            ckpt = checkpoints[(name, chan)]
            saved_val = load_saved_scores(cfg, name, chan)["val_scores"]
            if not math.isclose(float(np.mean(np.square(saved_val))), ckpt["best_val_loss"],
                                rel_tol=1e-5, abs_tol=1e-12):
                raise ValueError(f"{name} {chan}: saved validation scores do not match the checkpoint")
            out.append({
                "model": name, "chan": chan, "n_features": ckpt["n_features"],
                "n_parameters": ckpt["n_parameters"], "n_train_windows": len(data.train_targets),
                "n_val_windows": len(data.val_targets), "best_epoch": ckpt["best_epoch"],
                "epochs_run": ckpt["epochs_run"],
                "stopped_early": ckpt["epochs_run"] < cfg["deep"]["max_epochs"],
                "best_val_mse": ckpt["best_val_loss"],
                "train_seconds": round(ckpt["train_seconds"], 1), "device": ckpt["device"],
            })
    return out


def build_report(cfg: dict) -> dict:
    """Score every method on the starter channels with the static threshold.

    Isolation Forest and PCA are not refitted: their saved Phase 4 scores go through the same
    threshold and scoring as the deep models, and the result must equal the Phase 4 tables.
    The random-detector rows are copied from the Phase 4 summary. NASA's published ranges are
    scored again and checked against Phase 4 too.
    """
    window = cfg["data"]["window"]
    channels = list(cfg["starter_channels"])
    results_dir = Path(cfg["outputs"]["results_dir"])
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    phase4_summary = read_rows(results_dir / "phase4_starters_summary.csv")
    phase4_per_channel = read_rows(results_dir / "phase4_starters_per_channel.csv")
    rows_by_chan = {chan: load_channel_rows(cfg, chan) for chan in channels}
    data_by_chan = {chan: load_channel_data(cfg, chan) for chan in channels}

    checkpoints = {(name, chan): require_finished(cfg, name, data_by_chan[chan])
                   for name in MODELS for chan in channels}

    summary: dict[str, list[dict]] = {}
    per_channel: list[dict] = []
    detections: dict[tuple[str, str], tuple[float, list]] = {}
    for method in ["isolation_forest", "pca", "lstm", "cnn", "last_value"]:
        events, row_counts = [], {}
        for chan in channels:
            rows, data = rows_by_chan[chan], data_by_chan[chan]
            if method == "last_value":
                val, test = last_value_scores(data.train[:, 0], data.test[:, 0], rows.val_first_row, window)
                save_scores(cfg["outputs"]["scores_dir"],
                            ChannelScores(chan, method, val, rows.val_first_row, test, window, None), rows.mask)
            else:
                s = load_saved_scores(cfg, method, chan)
                val, test = s["val_scores"], s["test_scores"]
                if (int(s["val_first_row"]), int(s["test_first_row"])) != (rows.val_first_row, window):
                    raise ValueError(f"{method} {chan}: saved scores start at the wrong rows")
                if len(val) != len(rows.val) or len(test) != rows.n_test_rows - window:
                    raise ValueError(f"{method} {chan}: wrong number of saved scores")
                if not np.array_equal(s["mask"], rows.mask):
                    raise ValueError(f"{method} {chan}: saved with a different feature mask")
            threshold, ranges = static_detect(cfg, val, test, window)
            detections[(method, chan)] = (threshold, ranges)
            ev, rw = score_ranges(labels[chan], ranges, window)
            events.append(ev)
            row_counts[chan] = rw
            n_comp = ""
            if method == "pca":
                (old,) = [r for r in phase4_per_channel if r["method"] == "pca" and r["chan"] == chan]
                n_comp = old["n_components"]
            per_channel.append(per_channel_row(method, "", rows, n_comp, threshold, ranges, ev, rw))
        summary[method] = [summary_row(method, "static", events, row_counts)]

    nasa = reference_predictions(cfg["paths"]["nasa_results"], labels)
    events, row_counts = [], {}
    for chan in channels:
        ev, rw = score_ranges(labels[chan], nasa[chan], window)
        events.append(ev)
        row_counts[chan] = rw
        per_channel.append(per_channel_row("nasa_reference", "", rows_by_chan[chan], "", "", nasa[chan], ev, rw))
    summary["nasa_reference"] = [summary_row("nasa_reference", "telemanom dynamic (published)", events, row_counts)]
    summary["random"] = [r for r in phase4_summary if r["method"] == "random"]
    if [r["stat"].split(" of ")[0] for r in summary["random"]] != ["mean", "std"]:
        raise ValueError("Phase 4 summary must hold a mean row and a std row for the random detector")

    count_fields = ["tp", "fp", "fn", "tp_point", "fn_point", "tp_contextual", "fn_contextual",
                    "rows_scored", "row_tp", "row_fp", "row_fn", "row_tn", "n_ranges", "threshold_value"]
    for method in ("isolation_forest", "pca", "nasa_reference"):
        _check_matches_phase4(summary[method], phase4_summary, ["method"],
                              NUMERIC_FIELDS + ["flooded_channels"], "summary")
        _check_matches_phase4([r for r in per_channel if r["method"] == method],
                              [r for r in phase4_per_channel if r["method"] == method],
                              ["method", "chan"], count_fields, "per-channel")

    comparison = last_value_comparison(cfg, rows_by_chan)
    training = training_summary(cfg, data_by_chan, checkpoints)
    ordered = [row for method in TABLE_ORDER for row in summary[method]]
    return {"summary": ordered, "per_channel": per_channel, "comparison": comparison,
            "training": training, "detections": detections, "channels": channels}


def comparison_markdown(comparison: list[dict]) -> str:
    lines = ["| Channel | Sensor constant in training | Validation rows | LSTM val MSE | Last-value val MSE | "
             "LSTM / last value | LSTM beats last value? | CNN val MSE (last position) | CNN beats last value? |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in comparison:
        ratio = "n/a (last value is exact)" if math.isnan(r["lstm_over_last_value"]) else f"{r['lstm_over_last_value']:.2f}"
        lines.append(f"| {r['chan']} | {'yes' if r['sensor_constant_in_training'] else 'no'} | {r['val_rows']} | "
                     f"{r['lstm_val_mse']:.3g} | {r['last_value_val_mse']:.3g} | {ratio} | "
                     f"{'yes' if r['lstm_beats_last_value'] else '**no**'} | {r['cnn_val_mse']:.3g} | "
                     f"{'yes' if r['cnn_beats_last_value'] else '**no**'} |")
    return "\n".join(lines)


def training_markdown(training: list[dict]) -> str:
    lines = ["| Model | Channel | F | Parameters | Train / val windows | Best epoch | Epochs run | "
             "Best val MSE | Seconds |", "|---|---|---|---|---|---|---|---|---|"]
    for r in training:
        lines.append(f"| {r['model']} | {r['chan']} | {r['n_features']} | {r['n_parameters']} | "
                     f"{r['n_train_windows']} / {r['n_val_windows']} | {r['best_epoch']} | {r['epochs_run']} | "
                     f"{r['best_val_mse']:.3g} | {r['train_seconds']} |")
    return "\n".join(lines)


def _style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_loss_curves(cfg: dict, channels: list[str], path: Path) -> None:
    """Train and validation loss per epoch, one panel per model and channel, log scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(len(MODELS), len(channels), figsize=(3.2 * len(channels), 5.6), squeeze=False)
    for i, name in enumerate(MODELS):
        for j, chan in enumerate(channels):
            ax = axes[i][j]
            hist = read_rows(output_paths(cfg, name, chan)["history"])
            epochs = [h["epoch"] for h in hist]
            ax.plot(epochs, [h["train_loss"] for h in hist], color=BLUE, linewidth=2, label="training loss")
            ax.plot(epochs, [h["val_loss"] for h in hist], color=ORANGE, linewidth=2, label="validation loss")
            (best,) = [h for h in hist if h["best_epoch"] == 1]
            ax.plot([best["epoch"]], [best["val_loss"]], "o", color=ORANGE, markersize=8,
                    markeredgecolor="white", markeredgewidth=2, zorder=3)
            ax.annotate(f"restored: epoch {best['epoch']}", (best["epoch"], best["val_loss"]),
                        textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.5, color=INK_2)
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            _style_axes(ax)
            ax.set_title(f"{'LSTM' if name == 'lstm' else 'CNN'} · {chan}", fontsize=9.5, color=INK, loc="left")
            if i == len(MODELS) - 1:
                ax.set_xlabel("epoch", fontsize=8, color=INK_2)
            if j == 0:
                ax.set_ylabel("MSE (log scale)", fontsize=8, color=INK_2)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Loss per epoch. CNN training loss is over the whole window, its validation loss over the "
                 "last position only", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def plot_channel(cfg: dict, name: str, chan: str, threshold: float, ranges: list, path: Path,
                 zoom: tuple[int, int]) -> None:
    """Sensor and prediction, then score, threshold and alarms, for one model on one test file.
    Left: the whole scored test file. Right: a closer look around the labelled event."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = cfg["data"]["window"]
    data = load_channel_data(cfg, chan)
    ckpt = load_checkpoint(output_paths(cfg, name, chan)["checkpoint"])
    model = model_from_checkpoint(cfg, ckpt)
    test_ds = WindowDataset(data.test, window, mode=WINDOW_MODE[name])
    pred, actual = predict(model, test_ds, cfg["deep"]["score_batch_size"], torch.device("cpu"))
    scores = row_scores(pred, actual)
    saved = load_saved_scores(cfg, name, chan)["test_scores"]
    if not np.allclose(scores, saved, rtol=1e-6, atol=1e-9):
        raise ValueError(f"{name} {chan}: the checkpoint does not reproduce the saved test scores")
    rows = np.arange(window, len(data.test))
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])[chan]
    title = "LSTM forecaster" if name == "lstm" else "1D-CNN autoencoder (prediction = last window position)"

    fig, axes = plt.subplots(2, 2, figsize=(13, 6.2), sharex="col", gridspec_kw={"width_ratios": [2.2, 1]})
    for col, (lo, hi) in enumerate([(window, len(data.test) - 1), zoom]):
        keep = (rows >= lo) & (rows <= hi)
        top, bottom = axes[0][col], axes[1][col]
        for ax in (top, bottom):
            for ev in labels.events:
                ax.axvspan(ev.start, ev.end, color=LABEL_BAND, linewidth=0, zorder=0)
            _style_axes(ax)
        top.plot(rows[keep], actual[keep], color=BLUE, linewidth=1.0, label="sensor (test file, column 0)")
        top.plot(rows[keep], pred[keep], color=ORANGE, linewidth=1.0, label="model prediction for row t")
        bottom.plot(rows[keep], scores[keep], color=BLUE, linewidth=1.0, label="score |prediction - sensor|")
        bottom.axhline(threshold, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)))
        bottom.annotate(f"static threshold {threshold:.3g}", (1, threshold), xycoords=("axes fraction", "data"),
                        textcoords="offset points", xytext=(-2, 5), ha="right", fontsize=7.5, color=INK_2,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
        top_y = max(float(scores[keep].max()), threshold) * 1.08
        for start, end in ranges:
            if end >= lo and start <= hi:
                bottom.plot([start, end + 1], [top_y, top_y], color=ORANGE, linewidth=4, solid_capstyle="butt")
        bottom.set_ylim(0, top_y * 1.08)
        bottom.set_xlabel("raw test row", fontsize=8, color=INK_2)
        top.set_xlim(lo, hi)
        if col == 0:
            top.set_ylabel("sensor value", fontsize=8, color=INK_2)
            bottom.set_ylabel("score", fontsize=8, color=INK_2)
    axes[0][1].set_title(f"rows {zoom[0]}–{zoom[1]}", fontsize=9, color=INK_2, loc="left")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=BLUE, linewidth=2, label="sensor (top) / score (bottom)"),
               Line2D([], [], color=ORANGE, linewidth=2, label="prediction for row t"),
               Line2D([], [], color=ORANGE, linewidth=4, label="predicted alarm ranges"),
               Line2D([], [], color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), label="threshold (99th pct. of validation)"),
               Patch(color=LABEL_BAND, label="labelled anomaly (not used in training)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"{chan}, {title}: {len(ranges)} alarm ranges on the scored rows {window}–{len(data.test) - 1}",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def write_report(cfg: dict) -> dict:
    """Write the Phase 5 tables and figures; return the report for printing."""
    rep = build_report(cfg)
    results_dir = Path(cfg["outputs"]["results_dir"])
    figures_dir = Path(cfg["outputs"]["figures_dir"])
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=cfg["data"]["merge_p2"])
    channels = rep["channels"]
    write_csv(results_dir / "phase5_starters_summary.csv", SUMMARY_FIELDS, rep["summary"])
    write_csv(results_dir / "phase5_starters_per_channel.csv", PER_CHANNEL_FIELDS, rep["per_channel"])
    write_rows(results_dir / "phase5_lstm_vs_last_value.csv", rep["comparison"])
    write_rows(results_dir / "phase5_training_summary.csv", rep["training"])

    plot_loss_curves(cfg, channels, figures_dir / "phase5_loss_curves.png")
    (event,) = labels["A-4"].events
    zoom = (event.start - 300, event.end + 300)
    for name in MODELS:
        threshold, ranges = rep["detections"][(name, "A-4")]
        plot_channel(cfg, name, "A-4", threshold, ranges, figures_dir / f"phase5_A-4_{name}.png", zoom)

    rep["tables"] = {
        "summary": markdown_table(rep["summary"]),
        "per_channel": per_channel_markdown(rep["per_channel"], channels),
        "comparison": comparison_markdown(rep["comparison"]),
        "training": training_markdown(rep["training"]),
    }
    t = rep["tables"]
    window = cfg["data"]["window"]
    (results_dir / "phase5_starters_table.md").write_text(
        "# Phase 5 results: five starter channels, static threshold\n\n"
        f"Channels: {', '.join(channels)} ({sum(len(labels[c].events) for c in channels)} labelled events). "
        f"Scored rows: W = {window} to the end of each test file.\n"
        "Written by `python -m src.train report`; every number comes from `phase5_starters_summary.csv`, "
        "`phase5_starters_per_channel.csv`, `phase5_lstm_vs_last_value.csv` and `phase5_training_summary.csv`. "
        "Isolation Forest and PCA use their saved Phase 4 scores (not refitted) and match the Phase 4 table; "
        "the random-detector rows are copied from it.\n\n"
        f"{t['summary']}\n\n"
        "Per channel, event TP/FP/FN and rows under alarm:\n\n"
        f"{t['per_channel']}\n\n"
        "## LSTM against the last-value forecast (validation rows of the training file)\n\n"
        f"{t['comparison']}\n\n"
        "The LSTM and the last-value rule both forecast row t without seeing it. The CNN's window includes "
        "row t, so its column is a reconstruction error and not a forecast error.\n\n"
        "## Training\n\n"
        f"{t['training']}\n\n"
        "Figures: `figures/phase5_loss_curves.png`, `figures/phase5_A-4_lstm.png`, `figures/phase5_A-4_cnn.png`.\n",
        encoding="utf-8",
        newline="\n",
    )
    return rep


# ---------------------------------------------------------------- command line


def cmd_overfit(cfg: dict) -> None:
    chan = "A-4"
    rows = []
    for name in MODELS:
        r = overfit_check(cfg, name, chan)
        rows.append(r)
        print(f"{name}: {r['n_windows']} windows of {chan}, {r['steps']} full-batch steps, dropout off: "
              f"loss {r['initial_loss']:.6f} -> {r['final_loss']:.3g}; always predicting the mean: "
              f"{r['mean_prediction_loss']:.6f}; ratio {r['ratio']:.3g} "
              f"({'PASS' if r['passed'] else 'FAIL'}, limit {r['max_ratio']}), {r['seconds']} s")
    path = cfg["outputs"]["results_dir"] / "phase5_overfit_check.csv"
    write_rows(path, rows)
    print(f"Wrote {path}")
    if not all(r["passed"] for r in rows):
        raise SystemExit("Overfit check failed: find the bug before training anything else.")


def cmd_time(cfg: dict) -> None:
    chan = "A-4"
    channels = list(cfg["starter_channels"])
    timings, estimates = [], []
    for name in MODELS:
        t = time_one_epoch(cfg, name, chan)
        timings.append(t)
        print(f"{name} {chan} on {t['device']} ({t['threads']} threads): one training epoch over "
              f"{t['n_train']} windows {t['train_seconds']:.1f} s, validation {t['n_val']} windows "
              f"{t['val_seconds']:.1f} s, test {t['n_test']} windows {t['test_seconds']:.1f} s")
        estimates.extend(estimate_run(cfg, t, channels))
    total = sum(e["estimated_seconds"] for e in estimates)
    for e in estimates:
        print(f"  {e['model']:4} {e['chan']:5} {e['n_train']:5} train windows: at most "
              f"{e['estimated_seconds'] / 60:5.1f} min ({e['max_epochs']} epochs + scoring)")
    print(f"Estimated worst case, both models, {len(channels)} channels: {total / 60:.1f} min "
          f"({total / 3600:.2f} h; limit 2 h)")
    results_dir = cfg["outputs"]["results_dir"]
    write_rows(results_dir / "phase5_epoch_timing.csv", timings)
    write_rows(results_dir / "phase5_time_estimate.csv",
               estimates + [{"model": "all", "chan": "all", "n_train": "", "n_val": "", "n_test": "",
                             "max_epochs": cfg["deep"]["max_epochs"], "estimated_seconds": total}])
    print(f"Wrote {results_dir / 'phase5_epoch_timing.csv'} and {results_dir / 'phase5_time_estimate.csv'}")
    if total > 2 * 3600:
        raise SystemExit("The estimate is over 2 hours: stop and report before training.")


def cmd_train(cfg: dict, names: list[str], channels: list[str]) -> None:
    start = time.perf_counter()
    runs = train_all(cfg, names, channels)
    trained = sum(r.status == "trained" for r in runs)
    print(f"Done: {trained} trained, {len(runs) - trained} skipped, {time.perf_counter() - start:.0f} s")


def cmd_report(cfg: dict) -> None:
    rep = write_report(cfg)
    for key in ("summary", "per_channel", "comparison", "training"):
        print(rep["tables"][key])
        print()
    results_dir = cfg["outputs"]["results_dir"]
    for name in ("phase5_starters_summary.csv", "phase5_starters_per_channel.csv", "phase5_lstm_vs_last_value.csv",
                 "phase5_training_summary.csv", "phase5_starters_table.md"):
        print(f"Wrote {results_dir / name}")
    print(f"Wrote figures in {cfg['outputs']['figures_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and check the deep models.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("overfit", help="step a: overfit 16 fixed A-4 training windows")
    sub.add_parser("time", help="step b: time one A-4 epoch and estimate the full run")
    p_train = sub.add_parser("train", help="step c: train on the starter channels (resumes)")
    p_train.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p_train.add_argument("--channels", nargs="+", default=None, help="default: the starter channels")
    sub.add_parser("report", help="step d: results table, comparison and figures")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    if args.command == "overfit":
        cmd_overfit(cfg)
    elif args.command == "time":
        cmd_time(cfg)
    elif args.command == "train":
        cmd_train(cfg, args.models, args.channels or list(cfg["starter_channels"]))
    elif args.command == "report":
        cmd_report(cfg)


if __name__ == "__main__":
    main()
