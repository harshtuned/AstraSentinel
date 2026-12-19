"""Tests for app.py, run with Streamlit's AppTest from a copy of what a fresh clone holds.

The copy has no data/, no checkpoints and no saved scores. The expected numbers are read from the
results CSV files here, with a table of columns that is written out again, so a mistake in the app's own
table of columns would be found.
"""

import ast
import csv
import json
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import app
from src import train
from src.baselines import METHOD_NAMES
from src.compare import SAVED_METHODS, THRESHOLDS
from src.thresholding import static_ranges
from src.utils import REPO_ROOT

W = 250
CHANNELS = ["A-4", "A-9", "C-1", "D-14", "D-5", "E-13", "P-1", "T-1"]
# Heading in the app: (field in phase7_summary.csv, digits shown for one run, digits shown for a mean)
CELLS = {
    "Rows under alarm": ("alarm_pct", 3, 3),
    "TP": ("tp", 0, 1), "FP": ("fp", 0, 1), "FN": ("fn", 0, 1),
    "Precision": ("precision", 3, 3), "Recall": ("recall", 3, 3), "F1": ("f1", 3, 3), "F0.5": ("f0_5", 3, 3),
    "Recall point": ("recall_point", 3, 3), "Recall contextual": ("recall_contextual", 3, 3),
    "Row precision": ("row_precision", 3, 3), "Row recall": ("row_recall", 3, 3), "Row F1": ("row_f1", 3, 3),
    "Row F1 by chance": ("chance_row_f1", 3, 3), "Chance percentile": ("chance_percentile", 1, 1),
}


@pytest.fixture(scope="module")
def clone(tmp_path_factory):
    """The files git would give to someone who clones the repo now, plus nothing else."""
    out = tmp_path_factory.mktemp("clone")
    names = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "app.py",
                            ".streamlit", "config.yaml", "labeled_anomalies.csv", "src", "docs", "results"],
                           cwd=REPO_ROOT, capture_output=True, text=True, check=True, encoding="utf-8").stdout
    for name in filter(None, names.split("\0")):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / name, out / name)
    for missing in ("data", "results/scores", "results/checkpoints", "results/full_run/scores",
                    "results/full_run/checkpoints"):
        assert not (out / missing).exists()
    return out


def start(folder) -> AppTest:
    at = AppTest.from_file(folder / "app.py", default_timeout=120).run()
    assert not at.exception
    return at


@pytest.fixture
def page(clone) -> AppTest:
    return start(clone)


@pytest.fixture(scope="module")
def packs(clone):
    out = {}
    for chan in CHANNELS:
        with np.load(clone / "results" / "replay" / f"{chan}.npz") as z:
            out[chan] = {k: z[k] for k in z.files}
    return out


def read_csv(folder, name):
    with (folder / "results" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def texts(tab) -> str:
    return "\n".join(e.value for kind in ("markdown", "caption", "subheader", "info") for e in getattr(tab, kind))


# ---------------------------------------------------------------- what it needs

FRESH_RUN = """
import json, os, sys
opened = []
sys.addaudithook(lambda event, args: opened.append(args[0]) if event == "open" else None)
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py", default_timeout=120).run()
for widget, value in (("channel", "D-5"), ("detector", "pca"), ("threshold", "static")):
    at.selectbox(key=widget).set_value(value).run()
at.radio(key="results_threshold").set_value("static").run()
files = [os.path.abspath(p) for p in opened if isinstance(p, (str, os.PathLike))]
print(json.dumps({"errors": [e.value for e in at.exception], "tabs": [t.label for t in at.tabs],
                  "modules": sorted(sys.modules), "files": sorted(set(files))}))
"""


def test_it_runs_from_a_fresh_clone_and_reads_only_the_committed_results(clone):
    """In its own process, because the other tests have loaded torch and scikit-learn into this one."""
    done = subprocess.run([sys.executable, "-c", FRESH_RUN], cwd=clone, capture_output=True, text=True,
                          encoding="utf-8")
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout.splitlines()[-1])
    assert seen["errors"] == [] and seen["tabs"] == ["Results", "Replay", "Failure cases", "About"]
    assert not {m.split(".")[0] for m in seen["modules"]} & {"torch", "sklearn", "src"}
    read = set()
    for path in seen["files"]:
        if path.startswith(str(clone)) and not path.endswith((".py", ".pyc")):
            read.add(path[len(str(clone)) + 1 :].replace("\\", "/"))
        assert not path.startswith(str(REPO_ROOT / "data")) and not path.startswith(str(REPO_ROOT / "results"))
    assert read - {".streamlit/config.toml"} == {
        "results/phase7_summary.csv", "results/phase7_per_channel.csv", "results/phase7_failure_cases.csv",
        "results/replay/A-4.npz", "results/replay/D-5.npz",
        "docs/phase_7.md", "results/figures/phase7_failure_cases.png"}


def test_app_imports_no_model_code():
    names = set()
    for node in ast.walk(ast.parse((REPO_ROOT / "app.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            names |= {node.module, *(f"{node.module}.{a.name}" for a in node.names)}
    for banned in ("torch", "sklearn", "src.train", "src.model", "src.baselines"):
        assert not any(n == banned or n.startswith(banned + ".") for n in names), banned
    assert "src" not in {n.split(".")[0] for n in names}  # src/utils.py and src/dataset.py would load torch too


@pytest.mark.parametrize("missing", ["results/phase7_summary.csv", "results/replay", "docs/phase_7.md"])
def test_a_missing_file_is_an_error_on_the_page(clone, tmp_path, missing):
    broken = tmp_path / "broken"
    shutil.copytree(clone, broken)
    path = broken / missing
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    at = AppTest.from_file(broken / "app.py", default_timeout=120).run()
    assert len(at.exception) == 1


def test_names_and_colours_are_those_of_the_other_tables_and_plots():
    assert app.METHOD_NAMES == METHOD_NAMES
    assert app.REPLAY_METHODS == SAVED_METHODS and set(app.THRESHOLD_NAMES) == set(THRESHOLDS)
    for name in ("BLUE", "ORANGE", "INK", "INK_2", "GRID", "LABEL_BAND"):
        assert getattr(app, name) == getattr(train, name)


# ---------------------------------------------------------------- results tab


def shown_number(text: str, digits: int) -> str:
    """The CSV value as it should look on the page."""
    value = float(text)
    return "n/a" if value != value else f"{value:.{digits}f}"


@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_every_number_in_the_results_tab_is_its_csv_cell(clone, page, threshold):
    page.radio(key="results_threshold").set_value(threshold).run()
    assert not page.exception
    tab, summary = page.tabs[0], read_csv(clone, "phase7_summary.csv")
    assert len(tab.dataframe) == 2
    for group, table in zip(("all", "without_other_scaling"), tab.dataframe, strict=True):
        df = table.value
        assert list(df.columns) == ["Detector", "Threshold", *CELLS, "Flooded channels"]
        wanted = [r for r in summary if r["group"] == group and not r["stat"].startswith("std")
                  and (r["threshold"].startswith(threshold) or r["method"] == "nasa_reference")]
        assert len(df) == len(wanted) == {"static": 7, "dynamic": 9}[threshold]
        for (_, shown), row in zip(df.iterrows(), wanted, strict=True):
            assert shown["Threshold"] == row["threshold"]
            assert shown["Flooded channels"] == row["flooded_channels"]
            random = row["method"] == "random"
            assert shown["Detector"] == METHOD_NAMES[row["method"]] + " (mean ± std)" * random
            (std,) = [r for r in summary if (r["group"], r["method"], r["threshold"]) == (group, "random", threshold)
                      and r["stat"].startswith("std")]
            for heading, (field, digits, mean_digits) in CELLS.items():
                expected = shown_number(row[field], digits)
                if random:
                    expected = f"{shown_number(row[field], mean_digits)} ± {shown_number(std[field], mean_digits)}"
                assert shown[heading].removesuffix(" %") == expected, (group, row["method"], heading)
                assert shown[heading].endswith(" %") == (heading == "Rows under alarm")

    # The text around the tables may hold the two channel counts and channel names, and no other number.
    words = re.sub(r"\b[A-Z]-\d+\b|\[-1, 1\]", "", texts(tab))
    channels = {r["group"]: r["channels"] for r in summary}
    assert re.findall(r"\d+(?:\.\d+)?", words) == [channels["all"], channels["without_other_scaling"]]


def test_rows_under_alarm_stay_beside_the_event_level_numbers(page):
    for table in page.tabs[0].dataframe:
        config = json.loads(table.proto.columns)
        pinned = [name for name in table.value.columns if config.get(name, {}).get("pinned")]
        assert pinned == ["Detector", "Threshold", "Rows under alarm"]


def test_the_channels_left_out_of_the_second_table_are_named(clone, page):
    rows = read_csv(clone, "phase7_per_channel.csv")
    other = {r["chan"] for r in rows if r["test_sensor_spans_minus1_to_1"] == "False"}
    assert len(other) == 11
    (line,) = [m.value for m in page.tabs[0].markdown if m.value.startswith("Left out")]
    assert set(re.findall(r"[A-Z]-\d+", line)) == other


# ---------------------------------------------------------------- replay tab


def test_every_channel_detector_and_threshold_runs(clone):
    at = start(clone)
    assert at.selectbox(key="channel").options[0] == "A-4"
    assert [o.split(" ")[0] for o in at.selectbox(key="channel").options] == CHANNELS
    report = {(r["method"], r["threshold"], r["chan"]): r for r in read_csv(clone, "phase7_per_channel.csv")}
    for k, chan in enumerate(CHANNELS):
        at.selectbox(key="channel").set_value(chan).run()
        for threshold in THRESHOLDS:
            at.selectbox(key="threshold").set_value(threshold)
            for method in SAVED_METHODS[k % 2 :: 2] if k else SAVED_METHODS:  # each one on several channels
                at.selectbox(key="detector").set_value(method).run()
                assert not at.exception, (chan, method, threshold)
                row = report[method, threshold, chan]
                # The cursor starts at the last row, so every alarm of the file is known.
                n_ranges = int(row["n_ranges"])
                tables = at.tabs[1].dataframe
                assert sum(len(t.value) for t in tables) == n_ranges
                (whole,) = [m.value for m in at.tabs[1].markdown if m.value.startswith("Whole file")]
                numbers = re.findall(r"\d+(?:\.\d+)?", whole)
                assert numbers == [row["tp"], str(int(row["tp"]) + int(row["fn"])), row["fp"],
                                   shown_number(row["alarm_pct"], 3)]


def test_an_alarm_appears_at_the_row_where_it_is_known_and_then_grows(page):
    # T-1, LSTM: the alarm (6550, 6673) lies in two batches of 70 rows, which end at 6619 and 6689.
    page.selectbox(key="channel").set_value("T-1").run()
    for row, last in ((6618, None), (6619, 6619), (6688, 6619), (6689, 6673), (8611, 6673)):
        page.slider(key="row_T-1").set_value(row).run()
        assert not page.exception
        tables = page.tabs[1].dataframe
        if last is None:
            assert len(tables) == 0 and f"Row {row}: no alarm known" in texts(page.tabs[1])
        else:
            assert tables[0].value.to_dict("records") == [
                {"First row": 6550, "Last row known so far": last, "Known at row": 6619, "Delay in rows": 69}]
        # The result of the whole file needs the labels of rows still to come, so it waits for the end.
        assert ("Whole file" in texts(page.tabs[1])) == (row == 8611)


def test_rows_before_the_first_score_say_so(page):
    page.slider(key="row_A-4").set_value(W - 1).run()
    assert "not scored yet" in texts(page.tabs[1]) and not page.exception
    page.slider(key="row_A-4").set_value(W).run()
    assert "not scored yet" not in texts(page.tabs[1]) and not page.exception


def test_a_static_alarm_grows_only_with_the_rows_that_have_arrived(packs):
    for chan in ("C-1", "D-14"):
        pack = packs[chan]
        for method in SAVED_METHODS:
            # Both sides rounded the same way, so a score equal to the threshold stays equal to it.
            scores, limit = pack[f"{method}_scores"], float(np.float32(pack[f"{method}_static_threshold"]))
            for cursor in range(W, len(pack["sensor"]), 61):
                shown = app.alarms_at(pack, method, "static", cursor)
                cut = static_ranges(scores[: cursor - W + 1], limit, first_row=W, join_gap=10)
                assert [(a["First row"], a["Last row known so far"]) for a in shown] == cut
                assert all(a["Delay in rows"] == 0 for a in shown)


def test_an_alarm_that_is_never_known_is_never_shown():
    """-1 means "never known" for a whole alarm too, not "known before the first row"."""
    pack = {"window": np.array(W), "pca_static_ranges": np.array([[250, 251], [253, 254]]),
            "pca_static_known_at": np.array([-1, 253]), "pca_static_alarm_known_at": np.array([-1, -1, -1, 253, 254])}
    assert [a["First row"] for a in app.alarms_at(pack, "pca", "static", 254)] == [253]


def drawn(ax):
    """(x, y) of every line with data, without the gaps."""
    out = []
    for line in ax.lines:
        x, y = (np.asarray(v, dtype=float) for v in line.get_data())
        if len(x) > 2:  # not the cursor
            out.append((x[np.isfinite(y)], y[np.isfinite(y)]))
    return out


@pytest.mark.parametrize("threshold", THRESHOLDS)
def test_the_plot_shows_nothing_that_is_not_known_yet(packs, threshold):
    pack, cursor = packs["E-13"], 3000
    top, bottom = app.draw_replay(pack, "lstm", threshold, cursor).axes
    ((x, y),) = drawn(top)
    assert x.max() == cursor and np.array_equal(y, pack["sensor"][: cursor + 1])
    (x, y), *limits = drawn(bottom)
    assert x.min() == W and x.max() == cursor
    source = "lstm_scores" if threshold == "static" else "lstm_smoothed"
    assert np.array_equal(y, pack[source][: cursor - W + 1])
    if threshold == "dynamic":
        # The last complete batch before row 3000 ends at 2349 + 9 x 70 = 2979. Rows 250 to 749 never alarm.
        assert limits[0][0].min() == 750 and max(x.max() for x, _ in limits if len(x)) == 2979
        early = app.draw_replay(pack, "lstm", threshold, 748).axes[1]  # before row 749 the first 250 are unknown
        assert drawn(early)[0][0].min() == W + 250
        assert all(len(x) == 0 for x, _ in drawn(early)[1:])
    shaded = [p.get_extents() for c in bottom.collections for p in c.get_paths()]
    assert [(round(b.x0), round(b.x1) - 1) for b in shaded] == [
        (a["First row"], a["Last row known so far"]) for a in app.alarms_at(pack, "lstm", threshold, cursor)]


@pytest.mark.parametrize("chan", ["A-4", "T-1"])  # here some thresholds lie outside the range of the score
def test_the_axes_do_not_move_with_the_cursor(packs, chan):
    last = len(packs[chan]["sensor"]) - 1
    for method in SAVED_METHODS:
        for threshold in THRESHOLDS:
            figures = [app.draw_replay(packs[chan], method, threshold, c) for c in (0, 400, 5000, last)]
            assert len({tuple((*ax.get_xlim(), *ax.get_ylim()) for ax in fig.axes) for fig in figures}) == 1


def test_labels_are_shaded_and_marked_and_unscored_rows_are_hatched(packs):
    pack = packs["E-13"]
    fig = app.draw_replay(pack, "pca", "dynamic", 1000)
    top, bottom = fig.axes
    spans = [(p.get_x(), p.get_x() + p.get_width()) for p in top.patches if not p.get_hatch()]
    assert spans == [(a, b + 1) for a, b in pack["events"].tolist()]  # drawn from the start
    assert not [p for p in bottom.patches if not p.get_hatch()]
    for ax in (top, bottom):
        assert [(p.get_x(), p.get_width()) for p in ax.patches if p.get_hatch()] == [(0, W)]
    names = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "labelled anomaly (labels, used only for scoring)" in names and "not scored" in names


# ---------------------------------------------------------------- failure cases and about


def test_failure_cases_show_the_text_the_figure_and_every_number(clone, page):
    tab = page.tabs[2]
    rows = read_csv(clone, "phase7_failure_cases.csv")
    text, document = texts(tab), (clone / "docs" / "phase_7.md").read_text(encoding="utf-8")
    for title in ("Missed event: A-9", "False alarm: E-13", "Flood: D-5"):
        assert title in text
    for paragraph in text.split("\n"):
        assert paragraph in document or paragraph == "All three channels are in the Replay tab."
    assert "Kaggle against the laptop" not in text and "![" not in text  # only this section, no dead image link
    assert len(tab.get("image")) == 1
    assert tab.dataframe[0].value.to_dict("records") == rows
    labels = page.selectbox(key="channel").options
    assert {o for o in labels if "failure case" in o} == {
        f"{r['chan']} (failure case: {r['case']})" for r in rows}


@pytest.mark.parametrize("change", [("## Three failure cases", "## Failures"), ("![Three failures", "[Three failures")])
def test_a_changed_failure_section_is_an_error_and_not_an_empty_tab(clone, tmp_path, monkeypatch, change):
    text = (clone / "docs" / "phase_7.md").read_text(encoding="utf-8")
    assert text.count(change[0]) == 1
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "phase_7.md").write_text(text.replace(*change), encoding="utf-8")
    monkeypatch.setattr(app, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="one section 'Three failure cases' with one figure"):
        app.failure_text()


def test_about_names_the_leak_the_11_channels_and_no_point_adjustment(page):
    text = texts(page.tabs[3])
    for part in ("81 labelled channels with 104 labelled events", "minimum and maximum of the **test** file",
                 "In\n11 channels", "No point adjustment", "telemanom", f"{app.REPO_URL}#readme"):
        assert part in text, part
    assert {"D-15", "F-4", "F-5", "F-8", "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "T-8"} == set(
        re.findall(r"\b[A-Z]-\d+\b", text))
