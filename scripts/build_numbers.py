"""Read result files from the AstraSentinel repo, write data/numbers.js, and sync index.html.

Usage:
    python scripts/build_numbers.py              # write data/numbers.js and update index.html
    python scripts/build_numbers.py --check      # exit non-zero if data/numbers.js or index.html differs
    python scripts/build_numbers.py --list       # print every key, formatted value, and repo source

The project repo (default: ../AstraSentinel) is treated as strictly read-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml

SITE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = SITE_ROOT.parent / "AstraSentinel"
NO_CHECK = "dynamic, no sensor check"
NASA_THRESHOLD = "telemanom dynamic (published)"

METHOD_LABELS = {
    "nasa_reference": "NASA telemanom (its own threshold)",
    "lstm": "LSTM forecaster",
    "cnn": "1D-CNN autoencoder",
    "last_value": "Last value (sanity)",
    "pca": "PCA",
    "isolation_forest": "Isolation Forest",
    "random": "Random scores",
}

SUMMARY_ORDER = [
    ("nasa_reference", NASA_THRESHOLD, "nasa", "NASA telemanom (its own threshold)", "(reference)"),
    ("lstm", NO_CHECK, "lstm_nc", "LSTM forecaster, dynamic (no sensor check)", ""),
    ("lstm", "dynamic", "lstm_dyn", "LSTM forecaster, dynamic", "(mine)"),
    ("last_value", NO_CHECK, "lv_nc", "Last value (sanity), dynamic (no sensor check)", ""),
    ("cnn", "dynamic", "cnn_dyn", "1D-CNN autoencoder, dynamic", ""),
    ("last_value", "dynamic", "lv_dyn", "Last value (sanity), dynamic", ""),
    ("pca", "dynamic", "pca_dyn", "PCA, dynamic", ""),
    ("isolation_forest", "static", "if_st", "Isolation Forest, static", ""),
    ("random", "static", "rnd_st", "Random scores, static", "(mean of 20 seeds)"),
]

FULL_METHOD_ORDER = ("isolation_forest", "pca", "lstm", "cnn", "nasa_reference", "last_value", "random")


def read_csv_indexed(path: Path) -> list[tuple[int, dict[str, str]]]:
    """Return (1-based CSV line number, row dict) pairs."""
    with path.open(newline="", encoding="utf-8") as f:
        return [(idx, row) for idx, row in enumerate(csv.DictReader(f), start=2)]


def find_one(rows: list[tuple[int, dict[str, str]]], **keys: str) -> tuple[int, dict[str, str]]:
    found = [(ln, r) for ln, r in rows if all(r[k] == v for k, v in keys.items())]
    if len(found) != 1:
        raise ValueError(f"Expected 1 row for {keys}, found {len(found)}")
    return found[0]


def fmt_float(val: float, digits: int) -> str:
    return "n/a" if math.isnan(val) else f"{val:.{digits}f}"


def fmt_int(val: float | int | str) -> str:
    return f"{int(round(float(val))):,}"


def sort_chans(chans: list[str]) -> list[str]:
    return sorted(chans, key=lambda c: (c.split("-")[0], int(c.split("-")[1])))


def fmt_flooded(raw: str, is_random: bool) -> str:
    if raw == "none":
        return "none"
    if is_random:
        return re.sub(r"(\S+) (\d+)/(\d+)", r"\1 (in \2 of \3 runs)", raw)
    return ", ".join(sort_chans(raw.split()))


def collect_numbers(repo: Path) -> dict:
    """Compute all site values, structured table payloads, bar widths, and source citations."""
    res = repo / "results"
    cfg = yaml.safe_load((repo / "config.yaml").read_text(encoding="utf-8"))

    p7_sum = read_csv_indexed(res / "phase7_summary.csv")
    p7_pc = read_csv_indexed(res / "phase7_per_channel.csv")
    p7_lv = read_csv_indexed(res / "phase7_lstm_vs_last_value.csv")
    p7_fc = read_csv_indexed(res / "phase7_failure_cases.csv")
    p7_rs = read_csv_indexed(res / "phase7_starters_rescored.csv")
    p7_sm = read_csv_indexed(res / "phase7_starter_scores_match.csv")
    p7_tw = read_csv_indexed(res / "phase7_starters_twice.csv")
    p7_ts = read_csv_indexed(res / "phase7_training_summary.csv")
    p6_la = read_csv_indexed(res / "phase6_lookahead.csv")
    p6_nc = read_csv_indexed(res / "phase6_nasa_check.csv")
    p6_nt = read_csv_indexed(res / "phase6_nasa_check_totals.csv")
    run_info = json.loads((res / "full_run" / "run_info.json").read_text(encoding="utf-8"))
    if len(run_info) != 1:
        raise ValueError(f"Expected 1 session in run_info.json, got {len(run_info)}")
    session = run_info[0]

    values: dict[str, str] = {}
    sources: dict[str, str] = {}
    bars: dict[str, float] = {}

    def put(key: str, val: str, src: str) -> None:
        if key in values and values[key] != val:
            raise ValueError(f"Conflicting value for {key}: {values[key]!r} vs {val!r}")
        values[key] = val
        sources[key] = src

    # --- Dataset counts & channel lists (from phase7_per_channel.csv) ---
    lstm_chans = [(ln, r) for ln, r in p7_pc if r["method"] == "lstm" and r["threshold"] == "dynamic"]
    smap_n = sum(r["spacecraft"] == "SMAP" for _, r in lstm_chans)
    msl_n = sum(r["spacecraft"] == "MSL" for _, r in lstm_chans)
    pt_n = sum(int(r["tp_point"]) + int(r["fn_point"]) for _, r in lstm_chans)
    ctx_n = sum(int(r["tp_contextual"]) + int(r["fn_contextual"]) for _, r in lstm_chans)
    scored_all = sum(int(r["rows_scored"]) for _, r in lstm_chans)
    other_ch = sort_chans([r["chan"] for _, r in lstm_chans if r["test_sensor_spans_minus1_to_1"] == "False"])
    const_ch = sort_chans([r["chan"] for _, r in lstm_chans if r["sensor_constant_in_training"] == "True"])

    put("channels_all", str(len(lstm_chans)), "results/phase7_per_channel.csv (81 lstm/dynamic channel rows)")
    put("channels_smap", str(smap_n), "results/phase7_per_channel.csv (spacecraft == SMAP)")
    put("channels_msl", str(msl_n), "results/phase7_per_channel.csv (spacecraft == MSL)")
    put("events_all", str(pt_n + ctx_n), "results/phase7_per_channel.csv (sum tp+fn across 81 channels)")
    put("events_point", str(pt_n), "results/phase7_per_channel.csv (sum tp_point+fn_point)")
    put("events_contextual", str(ctx_n), "results/phase7_per_channel.csv (sum tp_contextual+fn_contextual)")
    put("rows_scored_all", f"{scored_all:,}", "results/phase7_per_channel.csv (sum rows_scored)")
    put("other_scaling_count", str(len(other_ch)), "results/phase7_per_channel.csv (test_sensor_spans_minus1_to_1 == False)")
    put("other_scaling_list", " · ".join(other_ch), "results/phase7_per_channel.csv (11 MSL channels)")
    put("const_sensor_count", str(len(const_ch)), "results/phase7_per_channel.csv (sensor_constant_in_training == True)")

    # 70-channel group counts
    ln_70, row_70 = find_one(p7_sum, group="without_other_scaling", method="lstm", threshold="dynamic", stat="value")
    put("channels_70", row_70["channels"], f"results/phase7_summary.csv:L{ln_70} (channels)")
    put("events_70", str(int(row_70["tp"]) + int(row_70["fn"])), f"results/phase7_summary.csv:L{ln_70} (tp+fn)")
    put("rows_scored_70", fmt_int(row_70["rows_scored"]), f"results/phase7_summary.csv:L{ln_70} (rows_scored)")

    # --- Settings from config.yaml ---
    val_frac = cfg["data"]["val_fraction"]
    put("cfg_fit_pct", f"{round((1 - val_frac) * 100)}%", "config.yaml (1 - data.val_fraction)")
    put("cfg_val_pct", f"{round(val_frac * 100)}%", "config.yaml (data.val_fraction)")
    put("cfg_window", str(cfg["data"]["window"]), "config.yaml (data.window)")
    put("cfg_pca_var", f"{round(cfg['baselines']['pca']['variance'] * 100)}%", "config.yaml (baselines.pca.variance)")
    put("cfg_cnn_bottleneck", str(cfg["deep"]["cnn"]["bottleneck"]), "config.yaml (deep.cnn.bottleneck)")
    put("cfg_random_seeds", str(len(cfg["random_detector"]["seeds"])), "config.yaml (len random_detector.seeds)")
    put("cfg_static_pct", f"{cfg['threshold']['static']['percentile']}th", "config.yaml (threshold.static.percentile)")
    put("cfg_join_gap", str(cfg["threshold"]["static"]["join_gap"]), "config.yaml (threshold.static.join_gap)")
    put("cfg_chance_shifts", f"{cfg['chance_test']['n_shifts']:,}", "config.yaml (chance_test.n_shifts)")
    put("cfg_max_epochs", str(cfg["deep"]["max_epochs"]), "config.yaml (deep.max_epochs)")
    put("starter_count", str(len(cfg["starter_channels"])), "config.yaml (len starter_channels)")

    # --- A-4 Hero figure numbers ---
    with np.load(res / "replay" / "A-4.npz") as z:
        ev_start, ev_end = (int(x) for x in z["events"][0])
        seg = z["sensor"][ev_start : ev_end + 1]
        uniq, counts = np.unique(seg, return_counts=True)
        freeze_val = float(uniq[int(np.argmax(counts))])
    put("a4_freeze_val", f"{freeze_val:.3f}", f"results/replay/A-4.npz (mode of sensor[{ev_start}:{ev_end + 1}])")
    ln_a4_st, r_a4_st = find_one(p7_pc, method="lstm", threshold="static", chan="A-4")
    put("a4_static_fp", r_a4_st["fp"], f"results/phase7_per_channel.csv:L{ln_a4_st} (fp)")

    # --- Phase 7 summary rows (both groups: all=81, without_other_scaling=70) ---
    tables: dict[str, list[dict]] = {}

    for group, gsuffix in (("all", "81"), ("without_other_scaling", "70")):
        g_rows = [(ln, r) for ln, r in p7_sum if r["group"] == group]

        # 9-row default summary view (Table 2, both 81-channel and 70-channel groups)
        summary_list = []
        for method, thr, slug, title, note in SUMMARY_ORDER:
            stat = "mean of 20 seeds" if method == "random" else "value"
            ln, r = find_one(g_rows, method=method, threshold=thr, stat=stat)
            f1_v = float(r["f1"])
            ap_v = float(r["alarm_pct"])
            rf1_v = float(r["row_f1"])
            src = f"results/phase7_summary.csv:L{ln}"
            pfx = f"{slug}_{gsuffix}" if gsuffix == "70" else slug
            put(f"{pfx}_f1", fmt_float(f1_v, 3), f"{src} (f1)")
            put(f"{pfx}_alarm_1dp", f"{ap_v:.1f}%", f"{src} (alarm_pct)")
            put(f"{pfx}_alarm_3dp", f"{ap_v:.3f}%", f"{src} (alarm_pct)")
            put(f"{pfx}_row_f1", fmt_float(rf1_v, 3), f"{src} (row_f1)")
            if method != "random":
                put(f"{pfx}_tp", r["tp"], f"{src} (tp)")
                put(f"{pfx}_fp", fmt_int(r["fp"]), f"{src} (fp)")
                put(f"{pfx}_fn", r["fn"], f"{src} (fn)")
            bars[f"{pfx}_f1_pct"] = round(f1_v * 100.0, 2)
            bars[f"{pfx}_alarm_bar_pct"] = round(min(ap_v / 20.0, 1.0) * 100.0, 2)
            summary_list.append({
                "slug": slug,
                "method": method,
                "threshold": thr,
                "title": title,
                "note": note,
                "isReference": method == "nasa_reference",
                "isBest": method == "lstm" and thr == "dynamic",
                "isMuted": method == "random",
                "f1": fmt_float(f1_v, 3),
                "f1Value": round(f1_v, 6),
                "alarmPct": f"{ap_v:.1f}%",
                "alarmValue": round(ap_v, 4),
                "rowF1": fmt_float(rf1_v, 3),
                "rowF1Value": round(rf1_v, 6),
            })
        tables[f"summary_{gsuffix}"] = summary_list

        # Full tables (Dynamic 9 rows, Static 7 rows) for <details> drawer
        for thr_kind in ("dynamic", "static"):
            full_list = []
            for method in FULL_METHOD_ORDER:
                mine = [(ln, r) for ln, r in g_rows if r["method"] == method]
                for ln, r in mine:
                    same = method == "nasa_reference" or r["threshold"].split(",")[0] == thr_kind
                    if r["stat"].startswith("std") or not same:
                        continue
                    is_rand = r["stat"].startswith("mean")
                    std_r = None
                    std_ln = None
                    if is_rand:
                        std_ln, std_r = find_one(mine, threshold=r["threshold"], stat=r["stat"].replace("mean", "std"))
                    label = METHOD_LABELS[method]
                    if is_rand:
                        label += ", mean of 20 seeds ± std"
                    elif r["threshold"] == NO_CHECK:
                        label += ", no sensor check"

                    def cell(field: str, d1: int, dm: int, pct: bool = False) -> str:
                        if is_rand:
                            vm, vs = float(r[field]), float(std_r[field])
                            out = "n/a" if math.isnan(vm) else f"{vm:.{dm}f} ± {vs:.{dm}f}"
                        else:
                            v = float(r[field])
                            out = "n/a" if math.isnan(v) else f"{v:.{d1}f}"
                        return out + ("%" if pct else "")

                    row_slug = f"full_{gsuffix}_{thr_kind}_{method}"
                    if r["threshold"] == NO_CHECK:
                        row_slug += "_nc"
                    src = f"results/phase7_summary.csv:L{ln}" + (f",L{std_ln}" if std_ln else "")

                    row_cells = {
                        "alarm": cell("alarm_pct", 3, 3, pct=True),
                        "tp": cell("tp", 0, 1),
                        "fn": cell("fn", 0, 1),
                        "fp": cell("fp", 0, 1),
                        "f1": cell("f1", 3, 3),
                        "row_f1": cell("row_f1", 3, 3),
                        "precision": cell("precision", 3, 3),
                        "recall": cell("recall", 3, 3),
                        "f0_5": cell("f0_5", 3, 3),
                        "recall_pt": cell("recall_point", 3, 3),
                        "recall_ctx": cell("recall_contextual", 3, 3),
                        "row_prec": cell("row_precision", 3, 3),
                        "row_rec": cell("row_recall", 3, 3),
                        "chance": cell("chance_percentile", 1, 1),
                        "flooded": fmt_flooded(r["flooded_channels"], is_rand),
                    }
                    for ck, cv in row_cells.items():
                        put(f"{row_slug}_{ck}", cv, f"{src} ({ck})")

                    full_list.append({
                        "slug": row_slug,
                        "detector": label,
                        "isReference": method == "nasa_reference",
                        "isBest": method == "lstm" and r["threshold"] == "dynamic",
                        "isMuted": is_rand,
                        **row_cells,
                    })
            tables[f"full_{gsuffix}_{thr_kind}"] = full_list

    # Additional 81-ch summary metrics used in prose (static LSTM & last value, CNN no-check, random std)
    for method, thr, slug in (
        ("lstm", "static", "lstm_st"),
        ("last_value", "static", "lv_st"),
    ):
        ln, r = find_one(p7_sum, group="all", method=method, threshold=thr, stat="value")
        src = f"results/phase7_summary.csv:L{ln}"
        put(f"{slug}_tp", r["tp"], f"{src} (tp)")
        put(f"{slug}_fp", fmt_int(r["fp"]), f"{src} (fp)")
        put(f"{slug}_fn", r["fn"], f"{src} (fn)")
        put(f"{slug}_f1", fmt_float(float(r["f1"]), 3), f"{src} (f1)")
        put(f"{slug}_alarm_1dp", f"{float(r['alarm_pct']):.1f}%", f"{src} (alarm_pct)")
        put(f"{slug}_row_f1", fmt_float(float(r["row_f1"]), 3), f"{src} (row_f1)")
        if method == "lstm" and thr == "static":
            put("lstm_st_flooded_n", str(len(r["flooded_channels"].split())), f"{src} (count flooded_channels)")

    # CNN without sensor check (summed across 81 channels from phase7_per_channel.csv, same as make_readme.py)
    cnn_nc_rows = [r for _, r in p7_pc if r["method"] == "cnn" and r["threshold"] == NO_CHECK]
    if len(cnn_nc_rows) != len(lstm_chans):
        raise ValueError(f"Expected {len(lstm_chans)} CNN no-check rows, found {len(cnn_nc_rows)}")
    c_tp = sum(int(r["tp"]) for r in cnn_nc_rows)
    c_fp = sum(int(r["fp"]) for r in cnn_nc_rows)
    c_fn = sum(int(r["fn"]) for r in cnn_nc_rows)
    c_rtp = sum(int(r["row_tp"]) for r in cnn_nc_rows)
    c_rfp = sum(int(r["row_fp"]) for r in cnn_nc_rows)
    c_rfn = sum(int(r["row_fn"]) for r in cnn_nc_rows)
    c_rsc = sum(int(r["rows_scored"]) for r in cnn_nc_rows)
    c_f1 = (2.0 * c_tp) / (2.0 * c_tp + c_fp + c_fn)
    c_rf1 = (2.0 * c_rtp) / (2.0 * c_rtp + c_rfp + c_rfn)
    c_ap = 100.0 * (c_rtp + c_rfp) / c_rsc
    put("cnn_nc_f1", fmt_float(c_f1, 3), "results/phase7_per_channel.csv (sum cnn/dynamic, no sensor check -> event F1)")
    put("cnn_nc_alarm_1dp", f"{c_ap:.1f}%", "results/phase7_per_channel.csv (sum cnn/dynamic, no sensor check -> alarm_pct)")
    put("cnn_nc_row_f1", fmt_float(c_rf1, 3), "results/phase7_per_channel.csv (sum cnn/dynamic, no sensor check -> row F1)")

    ln_rnd_std, r_rnd_std = find_one(p7_sum, group="all", method="random", threshold="static", stat="std of 20 seeds")
    put("rnd_st_row_f1_std", fmt_float(float(r_rnd_std["row_f1"]), 3), f"results/phase7_summary.csv:L{ln_rnd_std} (row_f1)")

    # --- Failure cases (phase7_failure_cases.csv) ---
    fc_map = {(r["case"], r["measure"]): (ln, r["value"]) for ln, r in p7_fc}

    def fc_put(key: str, case_name: str, measure: str, fmt_fn) -> None:
        ln, raw = fc_map[case_name, measure]
        put(key, fmt_fn(raw), f"results/phase7_failure_cases.csv:L{ln} ({case_name}/{measure})")

    fc_put("d5_event_f1", "flood", "event_f1", lambda s: f"{float(s):.2f}")
    fc_put("d5_alarm_pct_0dp", "flood", "alarm_pct", lambda s: f"{float(s):.0f}%")
    fc_put("d5_row_f1", "flood", "row_f1", lambda s: f"{float(s):.3f}")
    fc_put("fc_d5_train_min", "flood", "train_sensor_min", lambda s: f"{float(s):g}")
    fc_put("fc_d5_train_max", "flood", "train_sensor_max", lambda s: f"{float(s):g}")
    fc_put("fc_d5_test_mean", "flood", "sensor_mean_normal", lambda s: f"{float(s):.0f}")
    fc_put("fc_d5_score_mean", "flood", "score_mean_normal", lambda s: f"{float(s):.2f}")
    fc_put("fc_d5_limit", "flood", "static_threshold", lambda s: f"{float(s):.3f}")
    fc_put("fc_d5_normal_rows", "flood", "normal_rows_under_alarm", fmt_int)

    fc_put("fc_a9_start", "missed event", "event_start", str)
    fc_put("fc_a9_end", "missed event", "event_end", str)
    fc_put("fc_a9_train_min", "missed event", "train_sensor_min", lambda s: f"{float(s):g}")
    fc_put("fc_a9_train_max", "missed event", "train_sensor_max", lambda s: f"{float(s):g}")
    fc_put("fc_a9_mean_before", "missed event", "score_mean_before", lambda s: f"{float(s):.3f}")
    fc_put("fc_a9_mean_inside", "missed event", "score_mean_inside", lambda s: f"{float(s):.3f}")

    fc_put("fc_e13_start", "false alarm", "alarm_start", str)
    fc_put("fc_e13_end", "false alarm", "alarm_end", str)
    fc_put("fc_e13_jump_mean", "false alarm", "score_mean_jump_rows", lambda s: f"{float(s):.3f}")
    fc_put("fc_e13_flat_mean", "false alarm", "score_mean_flat_rows", lambda s: f"{float(s):.3f}")
    fc_put("fc_e13_peak", "false alarm", "smoothed_peak", lambda s: f"{float(s):.3f}")
    fc_put("fc_e13_thresh", "false alarm", "dynamic_threshold", lambda s: f"{float(s):.3f}")
    e13_peaks = [float(v) for (c, m), (_, v) in fc_map.items() if c == "false alarm" and m.startswith("smoothed_peak_event_")]
    e13_thr = float(fc_map["false alarm", "dynamic_threshold"][1])
    e13_pk = float(fc_map["false alarm", "smoothed_peak"][1])
    put("fc_e13_lower_events", str(sum(v < e13_thr and v < e13_pk for v in e13_peaks)),
        "results/phase7_failure_cases.csv:L37-L39 (events peaking below threshold & alarm)")
    put("fc_e13_total_events", str(len(e13_peaks)), "results/phase7_failure_cases.csv:L37-L39 (E-13 labelled events)")

    # --- LSTM vs last value validation MSE ---
    lv_zero = sum(float(r["last_value_val_mse"]) == 0.0 for _, r in p7_lv)
    lv_wins = sum(r["lstm_beats_last_value"] == "True" for _, r in p7_lv)
    lv_not = len(p7_lv) - lv_wins - lv_zero
    put("lv_val_lstm_wins", str(lv_wins), "results/phase7_lstm_vs_last_value.csv (lstm_beats_last_value == True)")
    put("lv_val_not_lower", str(lv_not), "results/phase7_lstm_vs_last_value.csv (non-zero val MSE, not lower)")
    put("lv_val_constant", str(lv_zero), "results/phase7_lstm_vs_last_value.csv (last_value_val_mse == 0)")

    # --- Reproducibility (rescored, starter match, starters twice) ---
    max_rescore = max(float(r["test_max_difference"]) for _, r in p7_rs)
    tot_alarms = sum(int(r[k]) for _, r in p7_rs for k in ("static_alarms", "dynamic_alarms", "dynamic_no_check_alarms"))
    put("rescore_n_models", str(len(p7_rs)), "results/phase7_starters_rescored.csv (10 Kaggle starter models)")
    put("rescore_max_diff", f"{max_rescore:.1e}", "results/phase7_starters_rescored.csv (max test_max_difference)")
    put("rescore_total_alarms", str(tot_alarms), "results/phase7_starters_rescored.csv (sum static+dynamic+no_check alarms)")

    lstm_pcts = [float(r["test_mean_difference_pct"]) for _, r in p7_sm if r["model"] == "lstm"]
    cnn_pcts = [float(r["test_mean_difference_pct"]) for _, r in p7_sm if r["model"] == "cnn"]
    put("match_lstm_min_pct", f"{min(lstm_pcts):.1f}%", "results/phase7_starter_scores_match.csv (min LSTM test_mean_difference_pct)")
    put("match_lstm_max_pct", f"{max(lstm_pcts):.1f}%", "results/phase7_starter_scores_match.csv (max LSTM test_mean_difference_pct)")
    put("match_cnn_max_pct", f"{max(cnn_pcts):.1f}%", "results/phase7_starter_scores_match.csv (max CNN test_mean_difference_pct)")

    ln_tw, r_tw = find_one(p7_tw, method="lstm", threshold="dynamic")
    put("twice_tp", r_tw["laptop_tp"], f"results/phase7_starters_twice.csv:L{ln_tw} (laptop_tp == full_run_tp)")
    put("twice_events", str(int(r_tw["laptop_tp"]) + int(r_tw["laptop_fn"])), f"results/phase7_starters_twice.csv:L{ln_tw} (tp+fn)")
    put("twice_laptop_alarm_1dp", f"{float(r_tw['laptop_alarm_pct']):.1f}%", f"results/phase7_starters_twice.csv:L{ln_tw} (laptop_alarm_pct)")
    put("twice_kaggle_alarm_1dp", f"{float(r_tw['full_run_alarm_pct']):.1f}%", f"results/phase7_starters_twice.csv:L{ln_tw} (full_run_alarm_pct)")
    put("twice_laptop_row_f1", f"{float(r_tw['laptop_row_f1']):.3f}", f"results/phase7_starters_twice.csv:L{ln_tw} (laptop_row_f1)")
    put("twice_kaggle_row_f1", f"{float(r_tw['full_run_row_f1']):.3f}", f"results/phase7_starters_twice.csv:L{ln_tw} (full_run_row_f1)")

    # --- Look-ahead & NASA port check ---
    never_rows = sum(int(r["rows_never_decided_at_start"]) + int(r["rows_never_decided_near_end"]) for _, r in p6_la)
    la_scores = sum(int(r["n_scores"]) for _, r in p6_la)
    later_max = max(int(r["later_max_rows_ahead"]) for _, r in p6_la if r["later_max_rows_ahead"] != "")
    first_max = max(int(r["first_window_max_rows_ahead"]) for _, r in p6_la)
    put("look_later_max", str(later_max), "results/phase6_lookahead.csv (later_max_rows_ahead)")
    put("look_first_max", f"{first_max:,}", "results/phase6_lookahead.csv (max first_window_max_rows_ahead)")
    put("look_never_pct", f"{100.0 * never_rows / la_scores:.1f}%", "results/phase6_lookahead.csv (sum never_decided / sum n_scores)")

    put("nasa_check_rows", str(len(p6_nc)), "results/phase6_nasa_check.csv (82 label rows, all same_as_published == True)")
    ln_pub, r_pub = p6_nt[0]
    ln_log, r_log = p6_nt[1]
    ln_c2, r_c2 = p6_nt[4]
    put("nasa_port_tp", r_pub["tp"], f"results/phase6_nasa_check_totals.csv:L{ln_pub} (82-row published/port tp)")
    put("nasa_port_fp", r_pub["fp"], f"results/phase6_nasa_check_totals.csv:L{ln_pub} (82-row published/port fp)")
    put("nasa_port_fn", r_pub["fn"], f"results/phase6_nasa_check_totals.csv:L{ln_pub} (82-row published/port fn)")
    put("nasa_log_tp", r_log["tp"], f"results/phase6_nasa_check_totals.csv:L{ln_log} (2018 log tp)")
    put("nasa_log_fp", r_log["fp"], f"results/phase6_nasa_check_totals.csv:L{ln_log} (2018 log fp)")
    put("nasa_log_fn", r_log["fn"], f"results/phase6_nasa_check_totals.csv:L{ln_log} (2018 log fn)")
    put("nasa_c2_tp", r_c2["tp"], f"results/phase6_nasa_check_totals.csv:L{ln_c2} (82-row port without C-2 exception tp)")
    put("nasa_c2_fp", r_c2["fp"], f"results/phase6_nasa_check_totals.csv:L{ln_c2} (82-row port without C-2 exception fp)")
    put("nasa_c2_fn", r_c2["fn"], f"results/phase6_nasa_check_totals.csv:L{ln_c2} (82-row port without C-2 exception fn)")

    # --- GPU run timing & session metadata ---
    train_secs = sum(float(r["train_seconds"]) for _, r in p7_ts)
    train_mins = round(train_secs / 60.0)
    put("gpu_n_models", str(len(p7_ts)), "results/phase7_training_summary.csv (162 rows) & results/full_run/run_info.json")
    put("gpu_train_min", str(train_mins), f"results/phase7_training_summary.csv (sum train_seconds = {train_secs:.2f}s = {train_secs/60:.2f} min)")
    put("gpu_train_hours", f"{train_secs / 3600.0:.2f}", f"results/phase7_training_summary.csv (sum train_seconds / 3600)")
    put("gpu_name", session["gpu"], "results/full_run/run_info.json:L9 (gpu)")
    put("gpu_torch", session["torch"].split("+")[0], "results/full_run/run_info.json:L6 (torch)")
    put("gpu_commit", session["commit"][:7], "results/full_run/run_info.json:L4 (commit)")

    # Laptop PyTorch version from requirements.txt
    req_lines = (repo / "requirements.txt").read_text(encoding="utf-8").splitlines()
    laptop_torch = None
    for idx, line in enumerate(req_lines, start=1):
        if line.strip().startswith("torch=="):
            laptop_torch = (idx, line.strip().split("==", 1)[1])
            break
    if laptop_torch is None:
        raise ValueError("torch== version not found in requirements.txt")
    put("laptop_torch", laptop_torch[1], f"requirements.txt:L{laptop_torch[0]} (torch)")

    # Meta descriptions and hidden ARIA labels built from repo counts/settings
    attrs: dict[str, str] = {
        "meta_desc": (
            f"Four models, two thresholds, and a strict evaluation without point adjustment on "
            f"{values['channels_all']} channels of NASA SMAP and MSL spacecraft telemetry."
        ),
        "meta_og_desc": (
            f"Four models, two thresholds, and a strict evaluation without point adjustment on "
            f"{values['channels_all']} channels of NASA SMAP and MSL spacecraft telemetry."
        ),
        "meta_tw_desc": (
            f"Four models, two thresholds, and a strict evaluation without point adjustment on "
            f"{values['channels_all']} NASA telemetry channels."
        ),
        "diagram_desktop_label": (
            f"Pipeline flow: Training file splits by time into Fit (first {values['cfg_fit_pct']}) and "
            f"Validation (last {values['cfg_val_pct']}); Fit trains four models (Isolation Forest, PCA, LSTM, CNN); "
            f"two sanity checks (last value and random) need no training; models and sanity checks score every row of "
            f"the Test file; Validation sets the Static threshold ({values['cfg_static_pct']} percentile) while test "
            f"scores also feed the Dynamic threshold; both produce Alarms; Alarms and Labels enter event-level and "
            f"row-level Scores."
        ),
        "diagram_phone_label": (
            f"Vertical pipeline diagram: Training file splits by time ({values['cfg_fit_pct']} fit, "
            f"{values['cfg_val_pct']} validation); Fit trains four models while two sanity checks need no training; "
            f"Test file is scored per row; Static ({values['cfg_static_pct']} percentile of validation) and Dynamic "
            f"thresholds raise Alarms; Alarms and Labels enter event and row-level Scores."
        ),
    }

    return {"values": values, "bars": bars, "attrs": attrs, "tables": tables, "sources": sources}


DATA_NUM_RE = re.compile(r'(<([a-zA-Z0-9]+)\b[^>]*\bdata-num="([^"]+)"[^>]*>)(.*?)(</\2>)', re.DOTALL)


def render_numbers_js(payload: dict) -> str:
    body = json.dumps(payload, indent=2, ensure_ascii=False)
    return (
        "/* Generated by scripts/build_numbers.py from the AstraSentinel repo's result files.\n"
        "   Run `python scripts/build_numbers.py` after updating results. */\n"
        f"window.SITE_NUMBERS = {body};\n"
    )


def update_html(html: str, payload: dict) -> tuple[str, list[str]]:
    values = payload["values"]
    bars = payload["bars"]
    attrs = payload["attrs"]
    seen: list[str] = []

    def repl_num(m: re.Match) -> str:
        key = m.group(3)
        if key not in values:
            raise KeyError(f'Unknown data-num key in index.html: "{key}"')
        seen.append(key)
        return f"{m.group(1)}{values[key]}{m.group(5)}"

    out = DATA_NUM_RE.sub(repl_num, html)

    # Rewrite style="width: X%" attribute on every data-bar="key" element
    def repl_bar_tag(m: re.Match) -> str:
        tag = m.group(0)
        key = re.search(r'\bdata-bar="([^"]+)"', tag).group(1)
        if key not in bars:
            raise KeyError(f'Unknown data-bar key in index.html: "{key}"')
        return re.sub(r'style="width:\s*[^"]+"', f'style="width: {bars[key]:g}%"', tag)

    out = re.sub(r'<div\b[^>]*\bdata-bar="[^"]+"[^>]*>', repl_bar_tag, out)

    # Sync <meta content="..."> and hidden aria-label="..." attributes tagged with data-num-tpl="key"
    def repl_tpl_tag(m: re.Match) -> str:
        tag = m.group(0)
        key = re.search(r'\bdata-num-tpl="([^"]+)"', tag).group(1)
        if key not in attrs:
            raise KeyError(f'Unknown data-num-tpl key in index.html: "{key}"')
        val = attrs[key]
        if tag.startswith("<meta"):
            return re.sub(r'content="[^"]*"', lambda _: f'content="{val}"', tag, count=1)
        return re.sub(r'aria-label="[^"]*"', lambda _: f'aria-label="{val}"', tag, count=1)

    out = re.sub(r'<(?:meta|svg)\b[^>]*\bdata-num-tpl="[^"]+"[^>]*>', repl_tpl_tag, out)
    return out, seen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and verify AstraSentinel site numbers.")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="Read-only path to AstraSentinel repo")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if data/numbers.js or index.html differs")
    parser.add_argument("--list", action="store_true", help="Print every key, value, and source")
    args = parser.parse_args(argv)

    payload = collect_numbers(args.repo.resolve())
    js_path = SITE_ROOT / "data" / "numbers.js"
    html_path = SITE_ROOT / "index.html"

    expected_js = render_numbers_js(payload)
    old_html = html_path.read_text(encoding="utf-8")
    expected_html, seen_keys = update_html(old_html, payload)

    if args.list:
        for k in sorted(payload["values"]):
            used = "used" if k in seen_keys else "table/js"
            print(f"{k:34s} | {payload['values'][k]:48s} | {used:8s} | {payload['sources'][k]}")
        return 0

    if args.check:
        diffs = []
        if not js_path.is_file() or js_path.read_text(encoding="utf-8") != expected_js:
            diffs.append("data/numbers.js differs from the repo's result files")
        if old_html != expected_html:
            # Show which data-num tags differ
            old_vals = [(m.group(3), m.group(4)) for m in DATA_NUM_RE.finditer(old_html)]
            new_vals = [(m.group(3), m.group(4)) for m in DATA_NUM_RE.finditer(expected_html)]
            for (ok, ov), (nk, nv) in zip(old_vals, new_vals):
                if ov != nv:
                    diffs.append(f'index.html data-num="{ok}": has {ov!r}, expected {nv!r}')
            if not any("index.html" in d for d in diffs):
                diffs.append("index.html bar widths or templated meta/ARIA attributes differ from the repo's result files")
        if diffs:
            for d in diffs:
                print("MISMATCH:", d, file=sys.stderr)
            return 1
        print(f"OK: data/numbers.js and {len(seen_keys)} data-num elements in index.html match {args.repo.resolve()}")
        return 0

    js_path.parent.mkdir(parents=True, exist_ok=True)
    js_path.write_text(expected_js, encoding="utf-8", newline="\n")
    html_path.write_text(expected_html, encoding="utf-8", newline="\n")
    print(f"Wrote {js_path.relative_to(SITE_ROOT)} ({len(payload['values'])} values) and updated {len(seen_keys)} data-num elements in index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
