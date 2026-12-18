"""Tests for notebooks/02_kaggle_full_run.ipynb: its cells, and that the commit it runs is not outdated.

The notebook trains with one fixed commit. If the training code, a setting or the plan changes later,
COMMIT in its first code cell must move to a newer commit, and these tests fail until it does.
They ask git for the files of that commit, so they need a clone with its history.

The other tests run single cells of the notebook, with folders in tmp_path.
"""

import ast
import json
import re
import shutil
import subprocess

import nbformat
import pytest
import torch

from src.full_run import LAPTOP_SCORES_FILE, PLAN_FILE, STATUS_FILE, save_laptop_scores
from src.model import MODELS
from src.train import load_checkpoint, output_paths, train_channel
from src.utils import REPO_ROOT
from tests.test_full_run import CPU, cli, laptop, restore_torch_options, save_plan, small  # noqa: F401 (fixtures)
from tests.test_train import quiet

# What the notebook runs from these files. The plan covers the code that changes a model or its scores,
# these lists cover the checks around it.
USED_ON_KAGGLE = {
    "src/full_run.py": (
        "main", "full_config", "full_channels", "training_plan", "check_plan", "make_deterministic",
        "prepare_device", "device_name", "try_one_batch", "smoke_test", "unfinished_models", "without_epoch_lines",
        "train_everything", "read_run_info", "write_json", "add_run_info", "add_started_model", "model_devices",
        "describe_devices", "check_same_device", "save_status", "compare_starters", "match_markdown"),
    "src/train.py": (
        "get_device", "run_settings", "fingerprint", "scores_sha256", "output_paths", "load_checkpoint",
        "_is_finished", "_write_history", "_atomic_torch_save", "load_saved_scores", "write_rows", "_code_sha256"),
}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True,
                          encoding="utf-8").stdout


@pytest.fixture(scope="module")
def cells() -> list[str]:
    nb = nbformat.read(REPO_ROOT / "notebooks" / "02_kaggle_full_run.ipynb", as_version=4)
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert all(not c.outputs and c.execution_count is None for c in code)
    return [c.source for c in code]


@pytest.fixture(scope="module")
def commit(cells) -> str:
    (found,) = re.findall(r'^COMMIT = "([0-9a-f]{40})"', "\n".join(cells), re.M)
    return found


def functions(source: str) -> dict[str, str]:
    return {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef)}


def cell_with(cells: list[str], text: str) -> str:
    (found,) = [c for c in cells if text in c]
    return found


@pytest.fixture
def names(cells, tmp_path) -> dict:
    """The names the cells use: imports and settings of the first cell, with every folder in tmp_path."""
    out = {}
    exec(cells[0], out)
    out |= {"INPUT": tmp_path / "input", "CODE": tmp_path / "code", "OUT": tmp_path / "working" / "full_run",
            "DATA": tmp_path / "data"}
    out["INPUT"].mkdir()
    exec(functions(cell_with(cells, "def input_folders"))["input_folders"], out)
    return out


def test_every_code_cell_parses_and_the_commands_come_in_the_right_order(cells):
    for source in cells:
        ast.parse(source)
    assert re.findall(r'full_run\("(\w+)"', "\n".join(cells)) == ["smoke", "train", "status", "starters"]


# ---------------------------------------------------------------- the pinned commit


def test_the_notebook_gets_exactly_the_pinned_commit(cells, commit):
    text = "\n".join(cells)
    assert 'REPO_URL = "https://github.com/harshtuned/AstraSentinel.git"' in text
    assert 'git("fetch", "--quiet", "--depth", "1", REPO_URL, COMMIT)' in text
    assert "--branch" not in text  # a branch can move, a commit can't
    git("merge-base", "--is-ancestor", commit, "HEAD")  # raises if it is not part of this history


@pytest.mark.parametrize("name", [PLAN_FILE, LAPTOP_SCORES_FILE])
def test_the_pinned_commit_has_the_current_plan_and_laptop_scores(commit, name):
    path = f"results/{name}"
    assert git("rev-parse", f"{commit}:{path}") == git("hash-object", path)


@pytest.mark.parametrize("file", USED_ON_KAGGLE)
def test_the_pinned_commit_has_the_current_training_run(commit, file):
    old = functions(git("show", f"{commit}:{file}"))
    new = functions((REPO_ROOT / file).read_text(encoding="utf-8"))
    for name in USED_ON_KAGGLE[file]:
        assert old.get(name) == new[name], f"{name} in {file} changed: move COMMIT in the notebook"


# ---------------------------------------------------------------- cells: smoke test and subprocess


SCRIPT = """import os, sys
print(sys.argv[1], os.environ["CUBLAS_WORKSPACE_CONFIG"])
sys.exit({code})
"""


@pytest.mark.parametrize("code", [0, 1])
def test_the_notebook_stops_when_the_smoke_test_fails(cells, names, monkeypatch, capsys, code):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    (names["CODE"] / "src").mkdir(parents=True)
    (names["CODE"] / "src" / "full_run.py").write_text(SCRIPT.format(code=code), encoding="utf-8")
    source = cell_with(cells, 'full_run("smoke")')
    if code == 0:
        exec(source, names)
    else:
        with pytest.raises(RuntimeError, match="smoke test failed"):
            exec(source, names)
    # The script sees the setting from its first line on, before it could import torch.
    assert capsys.readouterr().out.split() == ["smoke", ":4096:8"]


# ---------------------------------------------------------------- cells: continue an earlier run


def earlier_run(folder, started="2026-01-01", checkpoints=("A-4", "P-1")):
    """A run folder and its zip, packed the way the notebook packs it."""
    run = folder / "full_run"
    (run / "checkpoints" / "lstm").mkdir(parents=True)
    (run / "run_info.json").write_text(json.dumps([{"started_utc": started}]) + "\n", encoding="utf-8", newline="\n")
    for chan in checkpoints:
        (run / "checkpoints" / "lstm" / f"{chan}.pt").write_bytes(chan.encode())
    shutil.make_archive(str(run), "zip", root_dir=run.parent, base_dir=run.name)
    return run, folder / "full_run.zip"


def attach(run, packed, target, layout):
    target.mkdir(parents=True, exist_ok=True)
    if "folder" in layout:
        shutil.copytree(run, target / "full_run")
    if "zip" in layout:
        shutil.copy(packed, target)
    if "unpacked" in layout:  # Kaggle unpacked full_run.zip into a folder of its own
        shutil.unpack_archive(packed, target / "full_run_zip")
    if "flat" in layout:  # unpacked without the folder full_run
        shutil.copytree(run, target / "flat")
    if "half" in layout:  # a copy with a checkpoint missing
        shutil.copytree(run, target / "a_half", ignore=shutil.ignore_patterns("P-1.pt"))


@pytest.mark.parametrize("layout", [
    ["folder"], ["zip"], ["unpacked"], ["flat"], ["folder", "zip"], ["folder", "unpacked"],
    ["folder", "zip", "unpacked"], ["half", "folder"], ["half", "zip", "unpacked"],
], ids=" and ".join)
def test_an_earlier_run_is_found_however_kaggle_shows_it(cells, names, tmp_path, capsys, layout):
    run, packed = earlier_run(tmp_path / "earlier")
    attach(run, packed, names["INPUT"] / "my-notebook", layout)
    exec(cell_with(cells, "Continuing from"), names)
    files = {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    assert {p.relative_to(names["OUT"]): p.read_bytes() for p in names["OUT"].rglob("*") if p.is_file()} == files
    assert len(files) == 3 and "2 checkpoints copied" in capsys.readouterr().out


@pytest.mark.parametrize("layout", [["folder"], ["zip"], ["unpacked"]], ids=" and ".join)
def test_two_different_earlier_runs_stop_the_notebook(cells, names, tmp_path, layout):
    for i in (1, 2):
        run, packed = earlier_run(tmp_path / f"earlier{i}", started=f"2026-01-0{i}")
        attach(run, packed, names["INPUT"] / f"version-{i}", layout)
    with pytest.raises(RuntimeError, match="attach only one earlier run"):
        exec(cell_with(cells, "Continuing from"), names)
    assert not names["OUT"].exists()


def test_without_an_earlier_run_it_starts_from_zero(cells, names, capsys):
    exec(cell_with(cells, "Continuing from"), names)
    assert "starting from zero" in capsys.readouterr().out and not names["OUT"].exists()


# ---------------------------------------------------------------- cells: the verdict


def test_the_last_cell_counts_verified_models_not_files(cells, names, cli, laptop, small, capsys):  # noqa: F811
    for name in MODELS:
        train_channel(laptop, name, "X-1", CPU, quiet)
    save_laptop_scores(laptop)
    save_plan(small)
    assert cli("train", "--cpu") == 0
    crash = []  # commands that end with an error

    def full_run(command):
        if command in crash:
            return 1
        return cli(command)

    def last_line(train_exit_code=0):
        capsys.readouterr()
        exec(cells[-1], names | {"OUT": out, "full_run": full_run, "train_exit_code": train_exit_code})
        return capsys.readouterr().out.strip().splitlines()[-1]

    out = small["outputs"]["full_run_dir"]
    assert last_line() == "COMPLETE: 4 of 4 models verified. Download full_run.zip from the Output tab."
    assert last_line(train_exit_code=1).startswith("THE RUN FAILED (exit codes {'train': 1, 'status': 0")

    path = output_paths(small, "cnn", "X-2")["checkpoint"]
    torch.save(load_checkpoint(path) | {"fingerprint": "0" * 64}, path)  # trained with other settings
    output_paths(small, "lstm", "X-1")["scores"].unlink()  # its scores are lost
    assert len(list(out.glob("checkpoints/*/*.pt"))) == 4  # all files are still there
    assert last_line().startswith("NOT COMPLETE: 2 of 4 models verified.")
    assert last_line(train_exit_code=1).startswith("THE RUN FAILED") and "2 of 4" in last_line(train_exit_code=1)

    # `status` itself fails, and an old status.json still says that everything is fine.
    (out / STATUS_FILE).write_text('{"finished": 4, "total": 4, "unfinished": []}', encoding="utf-8")
    crash.append("status")
    line = last_line()
    assert line.startswith("THE RUN FAILED") and "could not be verified" in line
    crash[:] = ["starters"]
    assert last_line().startswith("THE RUN FAILED")
