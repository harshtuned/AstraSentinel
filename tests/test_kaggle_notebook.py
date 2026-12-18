"""Tests for notebooks/02_kaggle_full_run.ipynb: it is clean, and the commit it runs is not outdated.

The notebook trains with one fixed commit. If the training code, a setting or the plan changes later,
COMMIT in its first code cell must move to a newer commit, and these tests fail until it does.
They ask git for the files of that commit, so they need a clone with its history.
"""

import ast
import re
import subprocess

import nbformat
import pytest

from src.full_run import LAPTOP_SCORES_FILE, PLAN_FILE
from src.train import read_rows
from src.utils import REPO_ROOT

# What the notebook runs from src/full_run.py. The plan file covers the code of the models themselves.
USED_ON_KAGGLE = ("make_deterministic", "check_plan", "training_plan", "train_everything", "add_run_info",
                  "full_config", "full_channels", "unfinished_models", "compare_starters", "match_markdown")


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


def test_every_code_cell_parses_and_the_number_of_models_is_right(cells):
    for source in cells:
        ast.parse(source)
    text = "\n".join(cells)
    n_planned = len(read_rows(REPO_ROOT / "results" / PLAN_FILE))
    assert f"n_done < {n_planned}" in text and f"all {n_planned} models" in text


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


def test_the_pinned_commit_has_the_current_training_run(cells, commit):
    pinned = git("show", f"{commit}:src/full_run.py")
    now = (REPO_ROOT / "src" / "full_run.py").read_text(encoding="utf-8")
    old_functions, new_functions = functions(pinned), functions(now)
    for name in USED_ON_KAGGLE:
        assert old_functions[name] == new_functions[name], f"{name} changed: move COMMIT in the notebook"
    commands = re.findall(r'full_run\("(\w+)"', "\n".join(cells))
    assert commands == ["train", "status", "starters"]
    assert all(f'args.command == "{c}"' in pinned for c in commands)
