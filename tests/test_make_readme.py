"""Tests for README.md, src/make_readme.py and scripts/readme_plots.py.

They work without data/: the README is built from committed files only. The expected table cells are read
from the results CSV here, with the columns written out again, so a wrong column in the script is found."""

import ast
import csv
import json
import re
import shutil

import numpy as np
import pytest

from scripts import readme_plots as plots
from src import make_readme as mr
from src.baselines import METHOD_NAMES
from src.dataset import count_events, parse_labels
from src.utils import REPO_ROOT, load_config

README = REPO_ROOT / "README.md"
NO_CHECK = "dynamic, no sensor check"
MSL_OTHER_SCALING = {"D-15", "F-4", "F-5", "F-8", "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "T-8"}
# Heading: (field, digits for one run, digits for a mean over seeds)
CELLS = {
    "Rows under alarm": ("alarm_pct", 3, 3), "Events found": ("tp", 0, 1), "Missed": ("fn", 0, 1),
    "False alarms": ("fp", 0, 1), "Event F1": ("f1", 3, 3), "Row F1": ("row_f1", 3, 3),
    "Chance percentile": ("chance_percentile", 1, 1), "Precision": ("precision", 3, 3), "Recall": ("recall", 3, 3),
    "F0.5": ("f0_5", 3, 3), "Recall, point": ("recall_point", 3, 3),
    "Recall, contextual": ("recall_contextual", 3, 3), "Row precision": ("row_precision", 3, 3),
    "Row recall": ("row_recall", 3, 3),
}


@pytest.fixture(scope="module")
def text() -> str:
    return README.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def parts(text) -> dict[str, str]:
    return {m[1]: m[2].strip() for m in re.finditer(r"<!-- AUTO:(\w+) -->(.*?)<!-- /AUTO -->", text, re.DOTALL)}


@pytest.fixture
def res():
    return mr.read_results(REPO_ROOT / "results")


@pytest.fixture
def copy(tmp_path):
    """README, config and results in a folder of their own, so that a test can change them."""
    for name in ("README.md", "config.yaml"):
        shutil.copy(REPO_ROOT / name, tmp_path / name)
    (tmp_path / "results" / "full_run").mkdir(parents=True)
    for name in (*(f"{t}.csv" for t in mr.TABLES), "phase7_table.md", "full_run/run_info.json"):
        shutil.copy(REPO_ROOT / "results" / name, tmp_path / "results" / name)
    return tmp_path


def read_csv(folder, name) -> list[dict[str, str]]:
    with (folder / "results" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def change(folder, name, values, **keys) -> None:
    """Overwrite values in the one CSV row that has these keys."""
    rows = read_csv(folder, name)
    (row,) = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    row.update({k: str(v) for k, v in values.items()})
    with (folder / "results" / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- the README fits the results


def test_running_it_again_changes_nothing(copy):
    before = (copy / "README.md").read_bytes()
    assert mr.make_readme(copy) is False
    assert (copy / "README.md").read_bytes() == before


def test_an_edited_number_is_put_right(copy, text):
    path = copy / "README.md"
    right, wrong = "| 66 | 38 | 8 | 0.742 |", "| 66 | 38 | 8 | 0.942 |"
    assert text.count(right) == 1
    path.write_text(text.replace(right, wrong), encoding="utf-8", newline="\n")
    assert mr.make_readme(copy) is True
    assert path.read_text(encoding="utf-8") == text


def test_new_results_reach_the_tables_and_the_sentences(copy):
    key = {"group": "all", "method": "lstm", "threshold": "dynamic", "stat": "value"}
    change(copy, "phase7_summary.csv", {"tp": 71, "fn": 33, "f1": 0.7654321, "alarm_pct": 5.4321, "row_f1": 0.3333}, **key)
    mr.make_readme(copy)
    new = (copy / "README.md").read_text(encoding="utf-8")
    assert "finds 71 of 104 labelled events" in new and "event F1 0.765 with 5.4% of rows under alarm" in new
    assert "| LSTM forecaster | 5.432% | 71 | 33 | 8 | 0.765 | 0.333 | 100.0 |" in new
    old = re.compile(r"event F1 0\.742|\| 66 \| 38 \| 8 \|")
    assert not old.search(new) and len(old.findall(README.read_text(encoding="utf-8"))) >= 3


def tables(part: str) -> list[list[dict[str, str]]]:
    out = []
    for block in re.findall(r"(?:^\|.*\n?)+", part, re.MULTILINE):
        head, _, *rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in block.strip().split("\n")]
        out.append([dict(zip(head, row, strict=True)) for row in rows])
    return out


@pytest.mark.parametrize("group, part", [("all", "results_all"),
                                         ("without_other_scaling", "results_without_other_scaling")])
def test_every_table_cell_equals_its_cell_in_the_results_file(parts, group, part):
    summary = [r for r in read_csv(REPO_ROOT, "phase7_summary.csv") if r["group"] == group]
    found = tables(parts[part])
    assert len(found) == 4
    for table, threshold in zip(found, ("dynamic", "static", "dynamic", "static")):
        wanted = [r for r in summary if r["stat"].startswith(("value", "mean"))
                  and (r["threshold"].startswith(threshold) or r["method"] == "nasa_reference")]
        assert len(table) == len(wanted) == (9 if threshold == "dynamic" else 7)
        for r in wanted:
            name = METHOD_NAMES[r["method"]] + (", no sensor check" if r["threshold"] == NO_CHECK else "")
            name += ", mean of 20 seeds ± std" if r["stat"] != "value" else ""
            (line,) = [row for row in table if row["Detector"] == name]
            assert "Rows under alarm" in line  # beside every event-level score
            for heading, shown in line.items():
                if heading == "Flooded channels":
                    chans = re.findall(r"[A-Z]-\d+", shown)
                    assert sorted(chans) == sorted(re.findall(r"[A-Z]-\d+", r["flooded_channels"]))
                    assert bool(chans) == (shown != "none")
                elif heading != "Detector":
                    field, one, mean = CELLS[heading]
                    if r["stat"] == "value":
                        expected = f"{float(r[field]):.{one}f}"
                    else:
                        (std,) = [s for s in summary if s["method"] == r["method"] and s["threshold"] == r["threshold"]
                                  and s["stat"].startswith("std")]
                        expected = f"{float(r[field]):.{mean}f} ± {float(std[field]):.{mean}f}"
                        expected = "n/a" if "nan" in expected else expected
                    assert shown == expected + ("%" if field == "alarm_pct" else ""), (name, heading)


def test_the_headline_numbers(parts):
    """The main result, written out once more from the results file."""
    nasa, last = parts["headline"].split("\n\n")
    for words in ("is below NASA's own published result", "finds 66 of 104 labelled events with 8 false alarms",
                  "0.742 with 4.7%", "row F1 0.325", "finds 86 with 13", "0.847 with 5.4%", "row F1 0.349"):
        assert words in nasa
    for words in ("is ahead of the simplest possible forecast", "0.584 with 2.5%", "row F1 0.161", "comes close",
                  "0.701 with 4.5%", "0.750 with 5.8%", "row F1 0.248 against 0.339"):
        assert words in last


# ---------------------------------------------------------------- honest words


def r(f1, row_f1):
    return {"f1": f1, "row_f1": row_f1, "alarm_pct": 1.0}


@pytest.mark.parametrize("a, b, word", [
    (r(0.7, 0.3), r(0.6, 0.2), "beats"),
    (r(0.6, 0.2), r(0.7, 0.3), "loses to"),
    (r(0.7, 0.2), r(0.6, 0.3), "has a mixed result against"),
    (r(0.7, 0.3), r(0.6, 0.3), "has a mixed result against"),  # ahead on one and level on the other is not enough
    (r(0.7001, 0.3), r(0.7002, 0.3), "matches"),  # the same at the digits that are shown
])
def test_one_detector_beats_another_only_on_both_levels(a, b, word):
    assert mr.verdict(a, b) == word


def test_the_words_follow_the_numbers(res):
    lstm = mr.score(res, "lstm")
    lstm["row_f1"] = 0.4  # more than NASA's 0.349, while event F1 stays below
    assert "**The LSTM has a mixed result against NASA's published result.**" in mr.findings(res)
    lstm["f1"] = 0.9
    assert "**The LSTM beats NASA's published result.**" in mr.findings(res)


def failure_case(res, case, measure):
    return mr.pick(res["phase7_failure_cases"], case=case, measure=measure)


def channel(res, method, chan, **keys):
    return mr.pick(res["phase7_per_channel"], method=method, chan=chan, **keys)


def no_file_skips_its_start(res):
    for row in res["phase6_lookahead"]:
        row["rows_never_decided_at_start"] = 0


# Part of the README, a wrong result, and the statement that it makes untrue. One line per claim() of the script.
WRONG = [
    ("headline", lambda res: mr.score(res, "cnn").update(f1=0.8),
     "the LSTM with the dynamic threshold has the best event F1 of the four models"),
    ("headline", lambda res: mr.score(res, "lstm").update(row_f1=0.36),  # above NASA on one level is not "below"
     "the LSTM is below NASA's published result"),
    ("headline", lambda res: mr.score(res, "last_value", NO_CHECK).update(row_f1=0.35),
     "the LSTM is ahead of last value, with and without the sensor check"),
    ("headline", lambda res: mr.score(res, "last_value", NO_CHECK).update(f1=0.6),
     "last value comes close to the LSTM without the sensor check"),
    ("other_scaling", lambda res: channel(res, "lstm", "M-1", threshold="dynamic").update(spacecraft="SMAP"),
     "all channels with another scaling are MSL channels"),
    ("port_check", lambda res: res["phase6_nasa_check"][3].update(same_as_published="False"),
     "the port gives every alarm list that NASA published"),
    ("port_check", lambda res: res["phase6_nasa_check_totals"][3].update(tp=83), "the bug explains the counts in the log"),
    ("giant_alarm", lambda res: failure_case(res, "flood", "event_f1").update(value=0.9),
     "one alarm over the whole file gets a perfect event F1"),
    ("nasa_row", lambda res: res["phase6_nasa_check_totals"][0].update(tp=86),
     "merging P-2 removes one found event from NASA's count"),
    ("results_all", lambda res: mr.score(res, "lstm").update(channels=80),
     "the summary and the per-channel file hold the same channels"),
    ("findings", lambda res: mr.score(res, "lstm", NO_CHECK).update(f1=0.74), "the per-channel file and the summary agree"),
    ("findings", lambda res: mr.score(res, "isolation_forest", "static").update(row_f1=0.2),
     "Isolation Forest's row F1 is within one standard deviation of random scores"),
    ("findings", lambda res: mr.score(res, "cnn", group="without_other_scaling").update(f1=0.1),
     "the order of the four models is the same for both channel groups"),
    ("findings", lambda res: mr.score(res, "pca").update(recall_contextual=0.9),
     "all four models find fewer of the contextual events, with both thresholds"),
    ("example_caption", lambda res: channel(res, "lstm", "A-4", threshold="dynamic").update(fp=1),
     "both thresholds find the event of A-4, and the dynamic one has no false alarm"),
    ("failures", lambda res: channel(res, "nasa_reference", "A-9").update(tp=1),
     "NASA's published result misses the same event"),
    ("failures", lambda res: failure_case(res, "missed event", "score_mean_inside").update(value=0.2),
     "the error falls during the missed event"),
    ("failures", lambda res: failure_case(res, "false alarm", "without_near_jumps_alarms").update(value=1),
     "the false alarm is gone without the errors at the jumps"),
    ("limits", lambda res: res["phase7_starters_twice"][1].update(full_run_tp=6),
     "both runs of the LSTM find the same number of starter events"),
    ("limits", lambda res: res["run_info"][0].update(torch="2.15.0+cu130"),
     "Kaggle and the laptop had these two PyTorch versions"),
    ("limits", lambda res: res["phase7_starters_rescored"][0].update(static_alarms_changed=1),
     "scoring again on a CPU changes no alarm"),
    ("limits", lambda res: res["phase6_lookahead"][0].update(later_max_rows_ahead=70),
     "the delay after the first window is the same everywhere"),
    ("limits", no_file_skips_its_start, "most files skip their start"),
    ("limits", lambda res: res["phase6_nasa_check_totals"][4].update(fn=18),
     "leaving out the exception for C-2 costs one event"),
    ("sensor_check_effect", lambda res: mr.pick(res["phase6_starters_summary"], method="lstm", threshold="dynamic",
                                                stat="value").update(f1=0.8),
     "the check moves last value from ahead of the LSTM to behind it"),
    ("gpu_run", lambda res: res["run_info"][0]["models"].pop(), "every model comes from the one recorded session"),
]


@pytest.mark.parametrize("block, wrong, statement", WRONG, ids=[f"{block}-{k}" for k, (block, *_) in enumerate(WRONG)])
def test_a_sentence_that_no_longer_holds_stops_the_script(res, block, wrong, statement):
    mr.BLOCKS[block](res)
    wrong(res)
    with pytest.raises(ValueError, match=re.escape(f"the README says: {statement}. The results no longer support it")):
        mr.BLOCKS[block](res)


def test_every_guarded_statement_has_a_wrong_result_above():
    tree = ast.parse((REPO_ROOT / "src" / "make_readme.py").read_text(encoding="utf-8"))
    guarded = [n.args[1] for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "claim"]
    # An f-string is compared up to its first value.
    starts = [a.value if isinstance(a, ast.Constant) else a.values[0].value for a in guarded]
    assert sorted(starts) == sorted(next(s for s in starts if words.startswith(s)) for _, _, words in WRONG)


def test_an_event_f1_never_stands_without_the_rows_under_alarm(text):
    paragraphs = [line for line in text.split("\n") if re.search(r"[Ee]vent F1\D{0,20}\d", line) and line[0] != "|"]
    assert len(paragraphs) >= 8
    for line in paragraphs:
        assert "under alarm" in line, line


# ---------------------------------------------------------------- numbers outside the generated parts

# Every number that may stand in the README outside the AUTO parts. Settings are compared with
# config.yaml, and the data facts with the label file, in the two tests below.
ALLOWED = {
    "names": [r"1D-CNN", r"\bT4\b", r"\bF1\b", r"\b[A-Z]-\d{1,2}\b", r"Column 0", r"bf 0 or 1|flags, 0 or 1",
              r"2018-05-19_15\.00\.10", r"phase\d_", r"phase_\d", r"Python 3\.11", r"0[12]_(?:eda|kaggle)\w*",
              r"BSD-3-Clause", r"Copyright \(c\) 2026"],
    "papers": [r"KDD 2018", r"AAAI 2022", r"Copyright \(c\) 2018"],
    "settings": [r"the 250 rows before it", r"250 rows, ending with it", r"row 250", r"95% of the variance",
                 r"into 32 numbers", r"first 80%", r"last 20%", r"20 seeds", r"99th percentile", r"at most 10 rows",
                 r"2100 rows in steps of 70", r"adds 100 rows", r"1000 times", r"from 35 to 100", r"at epoch 35"],
    "facts": [r"from -1 to 1", r"About 50 means luck"],
}


def outside(text: str) -> str:
    """The README without code blocks, generated parts, comments and link targets."""
    text = re.sub(r"^```.*?^```", "", text, flags=re.DOTALL | re.MULTILINE)
    text = re.sub(r"<!-- AUTO:\w+ -->.*?<!-- /AUTO -->", "", text, flags=re.DOTALL)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return re.sub(r"^\*\*\d\. ", "**", text, flags=re.MULTILINE)  # the numbered steps


def test_every_number_is_generated_or_on_the_list(text):
    left = outside(text)
    for pattern in (p for group in ALLOWED.values() for p in group):
        left, n = re.subn(pattern, "", left)
        assert n or pattern in (r"\bT4\b", r"phase\d_", r"phase_\d", r"0[12]_(?:eda|kaggle)\w*"), f"not used: {pattern}"
    assert re.findall(r".{0,40}\d.{0,20}", left) == []


def test_the_settings_in_the_text_are_the_ones_in_the_config(cfg):
    dynamic = cfg["threshold"]["dynamic"]["telemanom"]
    assert cfg["data"]["window"] == 250 and cfg["data"]["val_fraction"] == 0.2
    assert cfg["baselines"]["pca"]["variance"] == 0.95 and cfg["deep"]["cnn"]["bottleneck"] == 32
    assert len(cfg["random_detector"]["seeds"]) == 20 and cfg["chance_test"]["n_shifts"] == 1000
    assert cfg["threshold"]["static"]["percentile"] == 99 and cfg["threshold"]["static"]["join_gap"] == 10
    assert dynamic["batch_size"] == 70 and dynamic["batch_size"] * dynamic["window_batches"] == 2100
    assert dynamic["error_buffer"] == 100 and cfg["deep"]["max_epochs"] == 100
    assert cfg["threshold"]["dynamic"]["sensor_check"] == ["lstm", "cnn", "last_value"]
    assert cfg["starter_channels"] == ["A-4", "P-1", "T-1", "C-1", "D-14"]


def test_the_data_facts(parts, cfg):
    labels = parse_labels(cfg["paths"]["labels_csv"], merge_p2=True)
    events = count_events(labels)
    craft = [info.spacecraft for info in labels.values()]
    assert parts["data_counts"].startswith(
        f"{len(labels)} labelled channels ({craft.count('SMAP')} SMAP, {craft.count('MSL')} MSL) with "
        f"{sum(events.values())} labelled events: {events['point']} point and {events['contextual']} contextual")
    assert set(re.findall(r"[A-Z]-\d+", parts["other_scaling"])) == MSL_OTHER_SCALING
    assert len(re.findall(r"[A-Z]-\d+", parts["constant_sensor"])) == 16


def test_the_script_holds_no_number_in_its_own_sentences():
    """A result typed into the script would be as bad as one typed into the README."""
    tree = ast.parse((REPO_ROOT / "src" / "make_readme.py").read_text(encoding="utf-8"))
    writers = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {f.__name__ for f in mr.BLOCKS.values() if f.__name__ != "<lambda>"} <= set(writers)
    known = [r"\bF1\b", r"\brow_f1\b", r"\bf1\b", r"P-2", r"C-2", r"bbcb775", r"1D-CNN", r"phase\d_\w+", r"f0_5", r"F0\.5",
             r"mean of 20 seeds", r"\\\d", r"^utf-8$"]
    for name, function in writers.items():
        if name.startswith(("plot", "_", "fill", "make", "main")):
            continue
        skip = {id(c) for f in ast.walk(function) if isinstance(f, ast.FormattedValue) and f.format_spec
                for c in ast.walk(f.format_spec)}
        doc = ast.get_docstring(function, clean=False)
        for node in ast.walk(function):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
                words = "" if node.value == doc else node.value
                for pattern in known:
                    words = re.sub(pattern, "", words)
                words = re.sub(r"^\d\. \*\*", "**", words.replace("- **", "**"))  # the numbers of a list
                assert not re.search(r"\d", words), (name, node.value)


# ---------------------------------------------------------------- markers, links and images


@pytest.mark.parametrize("damage", [
    lambda t: t.replace("<!-- AUTO:limits -->", "<!-- AUTO:limit -->"),
    lambda t: t.replace("<!-- AUTO:limits -->", ""),
    lambda t: t + "\n<!-- AUTO:limits -->\n\n<!-- /AUTO -->\n",
    lambda t: t + "\nF1 <!-- AUTO:extra -->0.9<!-- /AUTO -->\n",
])
def test_a_missing_unknown_or_double_marker_is_an_error(copy, text, damage):
    (copy / "README.md").write_text(damage(text), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="README.md has the parts"):
        mr.make_readme(copy)


def test_markers_stand_on_lines_of_their_own(text):
    """GitHub shows the rest of a line that starts with a comment as raw HTML, without formatting."""
    for line in text.split("\n"):
        if "AUTO:" in line or "/AUTO" in line:
            assert re.fullmatch(r"<!-- (AUTO:\w+|/AUTO) -->", line), line


def anchors(markdown: str) -> set[str]:
    """The anchors GitHub gives to the headings."""
    headings = re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```", "", markdown, flags=re.DOTALL | re.MULTILINE), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


def test_every_relative_link_and_image_exists(text):
    links = re.findall(r"\]\(([^)]+)\)", re.sub(r"^```.*?^```", "", text, flags=re.DOTALL | re.MULTILINE))
    local = [link for link in links if not link.startswith("https://")]
    assert len(local) >= 20
    for link in local:
        path, _, anchor = link.partition("#")
        target = REPO_ROOT / path if path else README
        assert target.exists(), link
        if anchor:
            assert anchor in anchors(target.read_text(encoding="utf-8")), link


def test_the_images_are_small_and_all_are_shown(text):
    files = sorted((REPO_ROOT / "docs" / "img").iterdir())
    for gif in [p for p in files if p.name == "dashboard.gif"]:  # a recording, once there is one
        assert gif.read_bytes()[:4] == b"GIF8" and gif.stat().st_size <= 3_000_000
        assert f"](docs/img/{gif.name})" in text
        files.remove(gif)
    assert 2 <= len(files) <= 4
    for path in files:
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size < 300_000
    assert sorted(re.findall(r"!\[[^\]]+\]\(docs/img/([^)]+\.png)\)", text)) == [p.name for p in files]


def test_the_gif_is_shown_once_it_is_recorded(copy):
    gif = copy / "docs" / "img" / "dashboard.gif"
    gif.parent.mkdir(parents=True)
    note = "*GIF not recorded yet.*"
    mr.make_readme(copy)
    assert note in (copy / "README.md").read_text(encoding="utf-8")
    gif.write_bytes(b"GIF89a" + bytes(2_999_994))
    assert mr.make_readme(copy) is True
    new = (copy / "README.md").read_text(encoding="utf-8")
    assert "](docs/img/dashboard.gif)" in new and note not in new
    gif.write_bytes(b"GIF89a" + bytes(2_999_995))
    with pytest.raises(ValueError, match="more than 3 MB"):
        mr.make_readme(copy)


def test_the_failure_figure_is_the_one_of_the_failure_report():
    assert ((REPO_ROOT / "docs/img/failure_cases.png").read_bytes()
            == (REPO_ROOT / "results/figures/phase7_failure_cases.png").read_bytes())


def test_the_overview_plot_shows_the_numbers_of_the_results_file(res, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(plots, "_save", lambda fig, path: seen.update(fig=fig))
    plots.plot_overview(res["phase7_summary"], tmp_path / "x.png")
    summary = {(r["method"], r["threshold"]): r for r in read_csv(REPO_ROOT, "phase7_summary.csv")
               if r["group"] == "all" and not r["stat"].startswith("std")}
    order = ["isolation_forest", "pca", "lstm", "cnn", "nasa_reference", "last_value", "random"]
    kinds = {"nasa_reference": ["telemanom dynamic (published)"], "lstm": ["dynamic", NO_CHECK, "static"],
             "last_value": ["dynamic", NO_CHECK, "static"]}
    keys = [(m, t) for m in order for t in kinds.get(m, ["dynamic", "static"])]
    assert sorted(keys) == sorted(summary)  # no row of the file is left out
    axes = seen["fig"].axes
    assert [t.get_text() for t in axes[0].get_yticklabels()] == [METHOD_NAMES[m] for m in order]
    for ax, field in zip(axes, ("f1", "alarm_pct", "row_f1"), strict=True):
        assert [b.get_width() for b in ax.patches] == [float(summary[k][field]) for k in keys]
        for bar, (_, threshold) in zip(ax.patches, keys):
            assert bool(bar.get_hatch()) == (threshold == NO_CHECK)


def test_the_example_plot_shows_the_scores_and_alarms_of_the_replay_file(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(plots, "_save", lambda fig, path: seen.update(fig=fig))
    with np.load(REPO_ROOT / "results/replay/A-4.npz") as z:
        pack = dict(z)
    plots.plot_example(pack, "A-4", tmp_path / "x.png")
    sensor, static, dynamic = seen["fig"].axes
    for ax, line in ((sensor, pack["sensor"][250:]), (static, pack["lstm_scores"]), (dynamic, pack["lstm_smoothed"])):
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), np.arange(250, 250 + len(line)))
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), line)
    for ax, name in ((static, "static"), (dynamic, "dynamic")):
        bars = [(p.vertices[:, 0].min(), p.vertices[:, 0].max() - 1) for p in ax.collections[-1].get_paths()]
        assert bars == [tuple(r) for r in pack[f"lstm_{name}_ranges"]]


# ---------------------------------------------------------------- what it must say


def test_the_sections_come_in_this_order(text):
    assert re.findall(r"^## (.+)$", text, re.MULTILINE) == [
        "How it works", "Data", "Models and thresholds", "Evaluation", "Results", "Three failure cases", "Limitations",
        "Decisions made after seeing results", "Reproduce", "Dashboard", "Credits and licences"]
    assert "```mermaid" in text and text.index("AUTO:headline") < text.index("```mermaid")


def test_known_weak_points_are_named(text):
    limitations = text.split("\n## Limitations\n")[1].split("\n## Decisions")[0]
    for words in ("scaling leak", "five starter channels only", "One seed per model", "not bit-reproducible",
                  "dynamic threshold is late", "can never raise an alarm", "exception for one channel is left out",
                  "NASA's numbers come from its own run"):
        assert words in limitations, words
    decisions = text.split("\n## Decisions made after seeing results\n")[1].split("\n## ")[0]
    for words in ("Last value got the sensor check too", "also shown without the check", "from 35 to 100"):
        assert words in decisions, words
    assert "a label played a part" in decisions and "one exception to admit" in text.split("\n## Data\n")[0]
    for words in ("T-10 has data but no labels", "merged into one event", "No point adjustment",
                  'California Institute of Technology ("Caltech")', "[BSD-3-Clause](LICENSE)"):
        assert words in text, words
    licence = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert licence.startswith("BSD 3-Clause License\n\nCopyright (c) 2026, HARSH GAUTAM\n")


def test_the_gpu_run_is_the_recorded_one(parts):
    (session,) = json.loads((REPO_ROOT / "results/full_run/run_info.json").read_text(encoding="utf-8"))
    seconds = sum(float(r["train_seconds"]) for r in read_csv(REPO_ROOT, "phase7_training_summary.csv"))
    for words in (session["gpu"], session["commit"][:7], f"{len(session['models'])} models", f"{seconds / 3600:.2f} hours"):
        assert words in parts["gpu_run"]
    kaggle = session["torch"].split("+")[0]
    versions = f"({kaggle} on Kaggle, 2.15.0 on the laptop)"
    assert versions in parts["limits"] and versions in (REPO_ROOT / "results/phase7_table.md").read_text(encoding="utf-8")
    again = read_csv(REPO_ROOT, "phase7_starters_rescored.csv")
    assert f"{len(again)} finished Kaggle models, scored again on the CPU" in parts["limits"]
