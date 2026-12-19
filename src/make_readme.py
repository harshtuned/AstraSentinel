"""Write every result number of README.md from the files in results/.

    python -m src.make_readme

README.md is edited directly, except for the parts between <!-- AUTO:name --> and <!-- /AUTO -->. This
script replaces what is between those markers, so a result can't be typed in wrongly or go out of date.
It needs only committed files: no data, no checkpoints, no saved scores. Nothing is trained or scored.

Two things keep the words as honest as the numbers:
- "beats", "loses to", "matches" and "has a mixed result against" are worked out in verdict(). One
  detector beats another only if its event F1 and its row F1 are both higher.
- Any other statement about the results goes through claim(), which stops the script when the numbers
  no longer support it. Then the sentence must be rewritten.
An event F1 is never written without the share of rows under alarm, because one alarm over a whole file
gets a perfect event F1.

The plots of the README come from scripts/readme_plots.py.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from src.baselines import METHOD_NAMES
from src.compare import NO_CHECK
from src.evaluate import f_beta
from src.train import read_rows
from src.utils import REPO_ROOT, load_config

TABLES = ("phase6_lookahead", "phase6_nasa_check", "phase6_nasa_check_totals", "phase6_starters_summary",
          "phase7_failure_cases", "phase7_lstm_vs_last_value", "phase7_per_channel", "phase7_starter_scores_match",
          "phase7_starters_rescored", "phase7_starters_twice", "phase7_summary", "phase7_training_summary")
GROUPS = ("all", "without_other_scaling")
MODELS = ("isolation_forest", "pca", "lstm", "cnn")  # the four that are compared
OTHERS = ("nasa_reference", "last_value", "random")  # what they are compared with
NASA_THRESHOLD = "telemanom dynamic (published)"
CASE_F1 = "event_f1"  # a measure of the failure-case file: event F1 of one channel alone
SPANS = "test_sensor_spans_minus1_to_1"  # column of the per-channel file: scaled the way NASA describes it
EXAMPLE = "A-4"  # the channel of the plot with both thresholds
GIF = "docs/img/dashboard.gif"  # a recording of the dashboard, recorded locally; shown once it exists
GIF_MAX_BYTES = 3_000_000

Row = dict[str, object]
Results = dict[str, list[Row]]


# ---------------------------------------------------------------- reading results


def read_results(results_dir: Path) -> Results:
    """The result files by name, plus run_info (one row per session of the GPU run) and the PyTorch versions."""
    res = {name: read_rows(results_dir / f"{name}.csv") for name in TABLES}
    res["run_info"] = json.loads((results_dir / "full_run" / "run_info.json").read_text(encoding="utf-8"))
    table = (results_dir / "phase7_table.md").read_text(encoding="utf-8")
    # Unpacking stops the script unless the table names the two versions exactly once.
    ((kaggle, laptop),) = re.findall(r"PyTorch version \((\S+) on Kaggle, (\S+) on the laptop\)", table)
    res["torch_versions"] = [{"kaggle": kaggle, "laptop": laptop}]
    return res


def pick(rows: list[Row], **keys: object) -> Row:
    found = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    if len(found) != 1:
        raise ValueError(f"expected one row for {keys}, found {len(found)}")
    return found[0]


def score(res: Results, method: str, threshold: str = "dynamic", group: str = "all") -> Row:
    """One row of the summary of all channels. Detectors with several seeds have no single row."""
    if method == "nasa_reference":
        threshold = NASA_THRESHOLD
    return pick(res["phase7_summary"], group=group, method=method, threshold=threshold, stat="value")


def channels(res: Results) -> list[Row]:
    """One row per labelled channel, in the order of the label file."""
    return [r for r in res["phase7_per_channel"] if (r["method"], r["threshold"]) == ("lstm", "dynamic")]


def without_check(res: Results, method: str) -> Row:
    """Event F1, row F1 and rows under alarm without the sensor check, summed over the channels.

    The summary file has this variant for the LSTM and last value only. The per-channel file has it for
    the CNN too."""
    rows = [r for r in res["phase7_per_channel"] if (r["method"], r["threshold"]) == (method, NO_CHECK)]
    n = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "row_tp", "row_fp", "row_fn", "rows_scored")}
    return n | {"f1": f_beta(n["tp"], n["fp"], n["fn"], 1.0),
                "row_f1": f_beta(n["row_tp"], n["row_fp"], n["row_fn"], 1.0),
                "alarm_pct": 100 * (n["row_tp"] + n["row_fp"]) / n["rows_scored"]}


def case(res: Results, name: str) -> Row:
    """The numbers of one failure case: {measure: value}, plus its channel."""
    rows = [r for r in res["phase7_failure_cases"] if r["case"] == name]
    return {r["measure"]: r["value"] for r in rows} | {"chan": rows[0]["chan"]}


# ---------------------------------------------------------------- words that depend on the numbers


def claim(holds: bool, what: str) -> None:
    if not holds:
        raise ValueError(f"the README says: {what}. The results no longer support it. Rewrite the sentence.")


def verdict(a: Row, b: Row) -> str:
    """How a compares with b. Event F1 and row F1 must agree, at the three decimals that the README shows."""
    signs = {np.sign(round(a[f], 3) - round(b[f], 3)) for f in ("f1", "row_f1")}
    return {(1,): "beats", (-1,): "loses to", (0,): "matches"}.get(tuple(signs), "has a mixed result against")


def event_f1(r: Row) -> str:
    return f"{r['f1']:.3f} with {r['alarm_pct']:.1f}% of rows under alarm"


def against(a: Row, b: Row) -> str:
    return (f"event F1 {r3(a['f1'])} against {r3(b['f1'])}, with {a['alarm_pct']:.1f}% against {b['alarm_pct']:.1f}% "
            f"of rows under alarm, and row F1 {r3(a['row_f1'])} against {r3(b['row_f1'])}")


def r3(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{value:.3f}"


def count(n: float, thing: str) -> str:
    return f"{n:,} {thing}{'' if n == 1 else 's'}"


def listed(chans: list[str]) -> str:
    """Channel names by letter, then by number."""
    return ", ".join(sorted(chans, key=lambda c: (c.split("-")[0], int(c.split("-")[1]))))


# ---------------------------------------------------------------- the parts of the README


def headline(res: Results) -> str:
    """Three sentences: the LSTM is below NASA, it is ahead of last value, and where last value comes close."""
    best, nasa, last = (score(res, m) for m in ("lstm", "nasa_reference", "last_value"))
    free, last_free = (score(res, m, NO_CHECK) for m in ("lstm", "last_value"))
    claim(best["f1"] == max(score(res, m, t)["f1"] for m in MODELS for t in ("static", "dynamic")),
          "the LSTM with the dynamic threshold has the best event F1 of the four models")
    claim(verdict(best, nasa) == "loses to", "the LSTM is below NASA's published result")
    claim(verdict(best, last) == verdict(free, last_free) == "beats",
          "the LSTM is ahead of last value, with and without the sensor check")
    claim(free["f1"] - last_free["f1"] < (best["f1"] - last["f1"]) / 2,
          "last value comes close to the LSTM without the sensor check")
    return (
        "**The best of the four models, an LSTM forecaster with NASA's dynamic threshold, is below NASA's own "
        f"published result:** it finds {best['tp']} of {best['tp'] + best['fn']} labelled events with "
        f"{count(best['fp'], 'false alarm')} (event F1 {event_f1(best)}, row F1 {r3(best['row_f1'])}), and NASA's "
        f"finds {nasa['tp']} with {nasa['fp']} (event F1 {event_f1(nasa)}, row F1 {r3(nasa['row_f1'])}).\n\n"
        "The LSTM is ahead of the simplest possible forecast, \"the next value equals this one\" (event F1 "
        f"{event_f1(last)}, row F1 {r3(last['row_f1'])}). **But that forecast comes close when the threshold's sensor "
        f"check, which ignores tiny errors, is switched off:** event F1 {event_f1(last_free)}, against "
        f"the LSTM's {event_f1(free)} (row F1 {r3(last_free['row_f1'])} against {r3(free['row_f1'])})."
    )


def data_counts(res: Results) -> str:
    rows = channels(res)
    n = {k: sum(r[k] for r in rows) for k in ("tp_point", "fn_point", "tp_contextual", "fn_contextual", "rows_scored")}
    point, contextual = n["tp_point"] + n["fn_point"], n["tp_contextual"] + n["fn_contextual"]
    craft = {c: sum(r["spacecraft"] == c for r in rows) for c in ("SMAP", "MSL")}
    return (f"{len(rows)} labelled channels ({craft['SMAP']} SMAP, {craft['MSL']} MSL) with {point + contextual} "
            f"labelled events: {point} point and {contextual} contextual anomalies. {n['rows_scored']:,} test rows "
            "are scored.")


def other_scaling(res: Results) -> str:
    rows = [r for r in channels(res) if r[SPANS] == "False"]
    claim({r["spacecraft"] for r in rows} == {"MSL"}, "all channels with another scaling are MSL channels")
    return f"**{len(rows)} MSL channels do not fit:** {listed([r['chan'] for r in rows])}."


def constant_sensor(res: Results) -> str:
    rows = [r for r in channels(res) if r["sensor_constant_in_training"] == "True"]
    return f"In {len(rows)} channels the training sensor never changes: {listed([r['chan'] for r in rows])}."


def port_check(res: Results) -> str:
    rows = res["phase6_nasa_check"]
    totals = {r["source"]: f"{r['tp']} found, {r['fp']} false alarms, {r['fn']} missed"
              for r in res["phase6_nasa_check_totals"]}
    published, log, port, bug, *_ = totals.values()
    claim(all(r["same_as_published"] == "True" for r in rows) and published == port,
          "the port gives every alarm list that NASA published")
    claim(log == bug, "the bug explains the counts in the log")
    return (f"Fed with NASA's own predictions, the port returns all {len(rows)} published alarm lists exactly "
            f"({published}). The log inside NASA's data folder has other counts ({log}). They come from a pruning bug "
            "that telemanom fixed later (commit `bbcb775`). With that bug switched on, the port gives them too.")


def giant_alarm(res: Results) -> str:
    c = case(res, "flood")
    alarms = pick(res["phase7_per_channel"], method="lstm", threshold="static", chan=c["chan"])
    claim(c[CASE_F1] == 1 and c["alarm_pct"] == 100 and alarms["n_ranges"] == alarms["tp"] == 1,
          "one alarm over the whole file gets a perfect event F1")
    return (f"**Why both levels are needed:** on channel {c['chan']}, the LSTM with the static threshold raises one "
            "alarm over the whole scored file. It touches the only event and is no false alarm, so event F1 is "
            f"{c[CASE_F1]:.2f} with {c['alarm_pct']:.0f}% of rows under alarm. Row F1 is {r3(c['row_f1'])}.")


def nasa_row(res: Results) -> str:
    published, here = res["phase6_nasa_check_totals"][0], score(res, "nasa_reference")
    claim(published["tp"] == here["tp"] + 1, "merging P-2 removes one found event from NASA's count")
    return (f"NASA's file counts {published['tp']} events found, because it lists P-2 twice. Here P-2 is one event, so "
            f"it is {here['tp']}.")


# ------------------------------------------------ results tables

SHORT = (("Rows under alarm", "alarm_pct", 3), ("Events found", "tp", 0), ("Missed", "fn", 0),
         ("False alarms", "fp", 0), ("Event F1", "f1", 3), ("Row F1", "row_f1", 3),
         ("Chance percentile", "chance_percentile", 1))
LONG = (("Rows under alarm", "alarm_pct", 3), ("Precision", "precision", 3), ("Recall", "recall", 3),
        ("F0.5", "f0_5", 3), ("Recall, point", "recall_point", 3), ("Recall, contextual", "recall_contextual", 3),
        ("Row precision", "row_precision", 3), ("Row recall", "row_recall", 3),
        ("Flooded channels", "flooded_channels", None))


def cell(field: str, digits: int | None, mean: Row, std: Row | None) -> str:
    """One table cell. std: the second row of a detector with several seeds, shown as mean ± std."""
    if digits is None:
        if mean[field] == "none":
            return "none"
        if std:  # for example "D-12 4/20"
            return re.sub(r"(\S+) (\d+)/(\d+)", r"\1 (in \2 of \3 runs)", mean[field])
        return listed(mean[field].split())
    if std:
        digits = digits or 1  # the mean of a count is not a whole number
    shown = ["n/a" if np.isnan(r[field]) else f"{r[field]:.{digits}f}" for r in (mean, std) if r]
    return " ± ".join(shown if shown[0] != "n/a" else shown[:1]) + ("%" if field == "alarm_pct" else "")


def table(res: Results, group: str, threshold: str, columns: tuple) -> str:
    """One Markdown table: the detectors with this threshold, then NASA's published result."""
    lines = ["| Detector | " + " | ".join(name for name, _, _ in columns) + " |", "|---|" + "---:|" * len(columns)]
    rows = [r for r in res["phase7_summary"] if r["group"] == group]
    for method in (*MODELS, *OTHERS):
        mine = [r for r in rows if r["method"] == method]
        for r in mine:
            same = method == "nasa_reference" or r["threshold"].split(",")[0] == threshold
            if r["stat"].startswith("std") or not same:
                continue
            std = None
            name = METHOD_NAMES[method]
            if r["stat"].startswith("mean"):
                std = pick(mine, threshold=r["threshold"], stat=r["stat"].replace("mean", "std"))
                name += f", {r['stat']} ± std"
            elif r["threshold"] == NO_CHECK:
                name += ", no sensor check"
            lines.append(f"| {name} | " + " | ".join(cell(f, d, r, std) for _, f, d in columns) + " |")
    return "\n".join(lines)


def group_tables(res: Results, group: str) -> str:
    rows = [r for r in channels(res) if group == "all" or r[SPANS] == "True"]
    r = score(res, "lstm", group=group)
    claim(len(rows) == r["channels"], "the summary and the per-channel file hold the same channels")
    which = "all labelled channels" if group == "all" else "without the channels that were scaled in another way"
    return (
        f"### {r['channels']} channels: {which}\n\n{count(r['tp'] + r['fn'], 'event')}.\n\n"
        f"**Dynamic threshold**\n\n{table(res, group, 'dynamic', SHORT)}\n\n"
        f"**Static threshold**\n\n{table(res, group, 'static', SHORT)}\n\n"
        "<details>\n<summary>Precision, recall by anomaly class, row-level scores and flooded channels</summary>\n\n"
        f"Dynamic threshold\n\n{table(res, group, 'dynamic', LONG)}\n\n"
        f"Static threshold\n\n{table(res, group, 'static', LONG)}\n\n</details>"
    )


def findings(res: Results) -> str:
    lstm, cnn, last, nasa = (score(res, m) for m in ("lstm", "cnn", "last_value", "nasa_reference"))
    lstm_static, last_static, forest = (score(res, m, "static") for m in ("lstm", "last_value", "isolation_forest"))
    lstm_free, cnn_free, last_free = (without_check(res, m) for m in ("lstm", "cnn", "last_value"))
    for m, mine in (("lstm", lstm_free), ("last_value", last_free)):
        claim(all(np.isclose(mine[k], score(res, m, NO_CHECK)[k], rtol=1e-12) for k in ("f1", "row_f1", "alarm_pct")),
              "the per-channel file and the summary agree")
    seeds = [r for r in res["phase7_summary"]
             if (r["group"], r["method"], r["threshold"]) == ("all", "random", "static")]
    random = {r["stat"].split()[0]: r for r in seeds}  # the mean over the seeds, and the std
    claim(abs(forest["row_f1"] - random["mean"]["row_f1"]) < random["std"]["row_f1"],
          "Isolation Forest's row F1 is within one standard deviation of random scores")
    for t in ("static", "dynamic"):
        order = [sorted(MODELS, key=lambda m, g=g: score(res, m, t, g)["f1"]) for g in GROUPS]
        claim(order[0] == order[1], "the order of the four models is the same for both channel groups")
    claim(all(r["recall_point"] > r["recall_contextual"] for r in
              (score(res, m, t) for m in MODELS for t in ("static", "dynamic"))),
          "all four models find fewer of the contextual events, with both thresholds")
    flooded = len(lstm_static["flooded_channels"].split())
    mse = res["phase7_lstm_vs_last_value"]
    exact = sum(r["last_value_val_mse"] == 0 for r in mse)
    wins = sum(r["lstm_beats_last_value"] == "True" for r in mse)
    return "\n".join([
        f"- **The LSTM {verdict(lstm, nasa)} NASA's published result.** With the dynamic threshold: "
        f"{against(lstm, nasa)}.",
        f"- **With the dynamic threshold, the LSTM {verdict(lstm, last)} last value:** {against(lstm, last)}. Without "
        f"the sensor check it {verdict(lstm_free, last_free)} it as well, by less: {against(lstm_free, last_free)}."
        if verdict(lstm, last) == verdict(lstm_free, last_free) else
        f"- **The LSTM {verdict(lstm, last)} last value with the dynamic threshold:** {against(lstm, last)}. Without "
        f"the sensor check it {verdict(lstm_free, last_free)} it: {against(lstm_free, last_free)}.",
        f"- **With the static threshold, the LSTM {verdict(lstm_static, last_static)} last value:** "
        f"{against(lstm_static, last_static)}.",
        "- **As a plain forecaster, the LSTM is often no better than last value.** Its validation error is lower on "
        f"{wins} of {len(mse)} channels and not lower on {len(mse) - wins - exact}. On the other {exact} the "
        "validation sensor never changes, so last value makes no error at all.",
        f"- **The CNN {verdict(cnn, last)} last value with the dynamic threshold:** {against(cnn, last)}. Without the "
        f"sensor check it {verdict(cnn_free, last_free)} it: {against(cnn_free, last_free)}.",
        f"- **Isolation Forest is hardly better than random.** With the static threshold its row F1 is "
        f"{r3(forest['row_f1'])}. Random scores reach {r3(random['mean']['row_f1'])} ± {r3(random['std']['row_f1'])}.",
        f"- **The static threshold raises far too many alarms.** With it the LSTM finds {lstm_static['tp']} of "
        f"{lstm_static['tp'] + lstm_static['fn']} events, but with {count(lstm_static['fp'], 'false alarm')} and "
        f"{lstm_static['alarm_pct']:.1f}% of rows under alarm. It floods {count(flooded, 'channel')}: alarms cover "
        "more than half of the normal rows there.",
        f"- **Contextual anomalies are harder for all four models.** The LSTM with the dynamic threshold finds "
        f"{100 * lstm['recall_point']:.0f}% of the point events and {100 * lstm['recall_contextual']:.0f}% of the "
        f"contextual ones, with {lstm['alarm_pct']:.1f}% of rows under alarm.",
        "- **Leaving out the channels with another scaling changes no order.** By event F1, the four models keep their "
        "places with both thresholds.",
    ])


# ------------------------------------------------ plots' captions, failures, limits


def example_caption(res: Results) -> str:
    dynamic, static = (pick(res["phase7_per_channel"], method="lstm", threshold=t, chan=EXAMPLE)
                       for t in ("dynamic", "static"))
    claim(dynamic["tp"] == static["tp"] == 1 and dynamic["fn"] == dynamic["fp"] == 0,
          f"both thresholds find the event of {EXAMPLE}, and the dynamic one has no false alarm")
    return (f"*Channel {EXAMPLE}, the same LSTM scores with both thresholds. Both find the event. The static "
            f"threshold raises {count(static['fp'], 'false alarm')} on the way, the dynamic one none. Where the "
            "smoothed score touches the line without an alarm, the peak was too weak and was dropped. This channel "
            "went well. The next section shows three that did not.*")


def failures(res: Results) -> str:
    miss, false, flood = (case(res, name) for name in ("missed event", "false alarm", "flood"))
    claim(pick(res["phase7_per_channel"], method="nasa_reference", chan=miss["chan"])["tp"] == 0,
          "NASA's published result misses the same event")
    claim(miss["score_mean_inside"] < miss["score_mean_before"], "the error falls during the missed event")
    claim(false["without_near_jumps_alarms"] == 0, "the false alarm is gone without the errors at the jumps")
    real = [v for k, v in false.items() if k.startswith("smoothed_peak_event_")]
    lower = [v for v in real if v < false["dynamic_threshold"] and v < false["smoothed_peak"]]
    return "\n".join([
        f"1. **Missed event: {miss['chan']}, rows {miss['event_start']} to {miss['event_end']}.** In training the "
        f"sensor is always close to {miss['train_sensor_min']:g} or {miss['train_sensor_max']:g}. In the test file it "
        "drifts slowly between them, which the model has never seen, so its error is high from the start. During the "
        f"event the sensor sinks towards {miss['train_sensor_min']:g}, a level it knows, and the mean error falls "
        f"from {r3(miss['score_mean_before'])} to {r3(miss['score_mean_inside'])}. To the model, the event looks more "
        "normal than the rows before it. NASA's published result misses it too.",
        f"2. **False alarm: {false['chan']}, rows {false['alarm_start']} to {false['alarm_end']}.** This sensor jumps "
        "up and down, and the LSTM gets the moment of a jump wrong. Its mean error is "
        f"{r3(false['score_mean_jump_rows'])} on jumps and {r3(false['score_mean_flat_rows'])} on flat rows. Together "
        f"these errors lift the smoothed error to {r3(false['smoothed_peak'])}, over the threshold of "
        f"{r3(false['dynamic_threshold'])}. Without the errors at the jumps, the alarm is gone. {len(lower)} of the "
        f"{len(real)} real events here peak lower, so a lower limit would not separate them from this alarm.",
        f"3. **Flood: {flood['chan']}, every normal row under the static threshold.** The training sensor stays "
        f"between {flood['train_sensor_min']:g} and {flood['train_sensor_max']:g}. The test sensor sits near "
        f"{flood['sensor_mean_normal']:.0f}. The model has learned one level, so it is wrong by about "
        f"{flood['score_mean_normal']:.2f} on normal rows, while the limit is {r3(flood['static_threshold'])}.",
    ])


def limits(res: Results) -> str:
    look, match, again, twice = (res[k] for k in ("phase6_lookahead", "phase7_starter_scores_match",
                                                  "phase7_starters_rescored", "phase7_starters_twice"))
    moved = {m: [r["test_mean_difference_pct"] for r in match if r["model"] == m] for m in ("lstm", "cnn")}
    runs = pick(twice, method="lstm", threshold="dynamic")
    laptop, kaggle = ({k.removeprefix(f"{side}_"): v for k, v in runs.items()} for side in ("laptop", "full_run"))
    claim(laptop["tp"] == kaggle["tp"], "both runs of the LSTM find the same number of starter events")
    ((session,), (torch,)) = (res[k] for k in ("run_info", "torch_versions"))
    claim(torch["kaggle"] == session["torch"].split("+")[0] != torch["laptop"],
          "Kaggle and the laptop had these two PyTorch versions")
    kinds = ("static_alarms", "dynamic_alarms", "dynamic_no_check_alarms")
    claim(not any(r[f"{k}_changed"] for r in again for k in kinds), "scoring again on a CPU changes no alarm")
    never = sum(r["rows_never_decided_at_start"] + r["rows_never_decided_near_end"] for r in look)
    late = {r["later_max_rows_ahead"] for r in look} - {""}
    claim(len(late) == 1, "the delay after the first window is the same everywhere")
    claim(sum(r["rows_never_decided_at_start"] > 0 for r in look) > len(look) / 2, "most files skip their start")
    (lost,) = [r["chan"] for r in look if r["events_it_can_never_find"]]
    ours, special = (res["phase6_nasa_check_totals"][i] for i in (4, 2))
    claim("C-2" in ours["source"] and lost == "C-2" and ours["fn"] == special["fn"] + 1,
          "leaving out the exception for C-2 costs one event")
    return "\n".join([
        "- **One seed per model.** Each model was trained once per channel, so small gaps in the tables prove "
        "little. On the five starter channels there are two runs, laptop and Kaggle. With the dynamic threshold the "
        f"LSTM finds {laptop['tp']} of {laptop['tp'] + laptop['fn']} events in both, with {laptop['alarm_pct']:.1f}% "
        f"and {kaggle['alarm_pct']:.1f}% of rows under alarm, but row F1 is {r3(laptop['row_f1'])} in one and "
        f"{r3(kaggle['row_f1'])} in the other.",
        "- **The GPU results are not bit-reproducible.** The laptop trains on its CPU, with another PyTorch version "
        f"({torch['kaggle']} on Kaggle, {torch['laptop']} on the laptop). "
        f"Between it and Kaggle, the LSTM's test scores moved by {min(moved['lstm']):.1f}% to "
        f"{max(moved['lstm']):.1f}% on average per starter channel, and the CNN's by up to {max(moved['cnn']):.1f}%. "
        "Two complete GPU runs were never compared. Scoring is stable: "
        f"{count(len(again), 'finished Kaggle model')}, scored again on the CPU, differ by at most "
        f"{max(r['test_max_difference'] for r in again):.1e}, and none of their "
        f"{sum(r[k] for r in again for k in kinds)} alarms changed.",
        f"- **The dynamic threshold is late.** It decides in batches, so an alarm is known up to {late.pop()} rows "
        f"after its row, and up to {max(r['first_window_max_rows_ahead'] for r in look):,} rows after it in the first "
        f"window. {100 * never / sum(r['n_scores'] for r in look):.1f}% of the scored rows can never raise an alarm: "
        "the start of most files, and a few rows before the last batch. A live monitor would not see these results "
        "at that moment.",
        f"- **Telemanom's exception for one channel is left out.** Its code skips one smoothing step for {lost} by "
        "name, because the anomaly there comes early. That uses a label. Without the exception, that event can never "
        f"be found. On NASA's own predictions this costs one event ({ours['tp']} found instead of {special['tp']}).",
    ])


def sensor_check_effect(res: Results) -> str:
    rows = res["phase6_starters_summary"]
    free, checked, lstm = (pick(rows, method=m, threshold=t, stat="value")
                           for m, t in (("last_value", NO_CHECK), ("last_value", "dynamic"), ("lstm", "dynamic")))
    claim(checked["f1"] < lstm["f1"] < free["f1"], "the check moves last value from ahead of the LSTM to behind it")
    return ("The check for last value helps the LSTM. On the five starter channels, last value fell from event F1 "
            f"{event_f1(free)} to {event_f1(checked)}. That moved it from ahead of the LSTM ({event_f1(lstm)}) to "
            "behind it. This is why the tables show both without the check too.")


def gpu_run(res: Results) -> str:
    (session,) = res["run_info"]
    models = res["phase7_training_summary"]
    claim(len(models) == len(session["models"]), "every model comes from the one recorded session")
    return (f"The run behind the tables trained {len(models)} models. Training alone took "
            f"{sum(r['train_seconds'] for r in models) / 3600:.2f} hours on a {session['gpu']}, with PyTorch "
            f"{session['torch'].split('+')[0]} and commit `{session['commit'][:7]}`.")


def dashboard_gif(root: Path) -> str:
    path = root / GIF
    if not path.is_file():
        return "*GIF not recorded yet.*"
    if path.stat().st_size > GIF_MAX_BYTES:
        raise ValueError(f"{GIF} has {path.stat().st_size / 1e6:.1f} MB, more than {GIF_MAX_BYTES / 1e6:.0f} MB")
    return f"![The dashboard: a replay of one channel, row by row]({GIF})"


BLOCKS = {
    "headline": headline,
    "data_counts": data_counts,
    "other_scaling": other_scaling,
    "constant_sensor": constant_sensor,
    "port_check": port_check,
    "giant_alarm": giant_alarm,
    "nasa_row": nasa_row,
    "results_all": lambda res: group_tables(res, "all"),
    "results_without_other_scaling": lambda res: group_tables(res, "without_other_scaling"),
    "findings": findings,
    "example_caption": example_caption,
    "failures": failures,
    "limits": limits,
    "sensor_check_effect": sensor_check_effect,
    "gpu_run": gpu_run,
}


# ---------------------------------------------------------------- filling in the markers

MARKED = re.compile(r"<!-- AUTO:(\w+) -->\n.*?\n<!-- /AUTO -->", re.DOTALL)


def fill(text: str, blocks: dict[str, str]) -> str:
    """Replace what is between each pair of markers. Every block must have its place exactly once.

    The markers stand on lines of their own: GitHub shows a line that starts with a comment as raw HTML,
    so Markdown on the same line would not be formatted."""
    found = MARKED.findall(text)
    if sorted(found) != sorted(blocks) or len(re.findall(r"<!--\s*/?AUTO", text)) != 2 * len(found):
        raise ValueError(f"README.md has the parts {sorted(found)}, this script writes {sorted(blocks)}. "
                         "Each one needs one pair of markers, on lines of their own.")
    return MARKED.sub(lambda m: f"<!-- AUTO:{m[1]} -->\n\n{blocks[m[1]]}\n\n<!-- /AUTO -->", text)


# ---------------------------------------------------------------- run


def make_readme(root: Path = REPO_ROOT) -> bool:
    """Fill in README.md of the repo at root. Returns whether it changed."""
    res = read_results(Path(load_config(root / "config.yaml")["outputs"]["results_dir"]))
    path = root / "README.md"
    old = path.read_text(encoding="utf-8")
    new = fill(old, {name: write(res) for name, write in BLOCKS.items()} | {"dashboard_gif": dashboard_gif(root)})
    if new != old:
        path.write_text(new, encoding="utf-8", newline="\n")
    return new != old


def main() -> None:
    changed = make_readme()
    print(f"README.md: {len(BLOCKS) + 1} parts written, {'changed' if changed else 'no change'}")


if __name__ == "__main__":
    main()
