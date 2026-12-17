# Phase 4: Row-level scoring, static threshold and baselines

**Goal:** two simple baselines and a random detector, through one threshold and one scoring path, on the five starter channels.
Run: `.\.venv\Scripts\python.exe -m pytest -q` (234 tests), then `.\.venv\Scripts\python.exe -m src.baselines` (about 5 seconds). It writes `results/phase4_starters_summary.csv`, `results/phase4_starters_per_channel.csv` and `results/phase4_starters_table.md`, and saves every baseline's validation and test scores in `results/scores/` (not committed; later steps reuse them).

## What each function does, and why

| Function | What it does | Why this way |
|---|---|---|
| `evaluate.count_rows(events, predicted, n_rows, first_row)` | Counts TP, FP, FN and TN **rows** over rows `first_row`..end (`first_row` = W = 250). | Event-level scoring can be fooled: one alarm over the whole file hits every event with no false alarm. Rows can't be fooled that way. Same range checks as event-level. A range that starts before row W raises an error, because no model has a score there: it means a missing `+ W`. |
| `evaluate.compute_row_scores({chan: counts})` | Sums rows over channels, then gives % of rows under alarm, row precision, recall, F1, and the **flooded** channels (alarms on more than half of the normal rows). | Summed first, like event-level. It takes channel names so flooded channels can be listed. No point adjustment. |
| `thresholding.static_threshold(val, 99, 1e-6)` | `max(99th percentile of validation scores, 1e-6)`. | Validation is the last 20% of the training file, so no label or test row is used. The floor stops a threshold of 0 flagging rounding noise. |
| `thresholding.static_ranges(test, thr, first_row=W, join_gap=10)` | Flags scores strictly above the threshold and joins flagged rows at most 10 apart. No padding. | `first_row` has no default, so the shift from score `i` to raw row `W + i` can't be forgotten. The gap was fixed before any model ran. Wide joins turn scattered alarms into long ranges that hit events by chance. |
| `reference.reference_predictions(path, labels)` | NASA's published ranges, one entry per channel. P-2's two rows are merged by taking the union of their ranges. | Used only for the reference row and tests. Its `num_test_values` is the test length minus 260 (rows NASA never scored). This is checked for every channel, so a wrong file fails loudly. |
| `baselines.load_channel_rows(cfg, chan)` | Fit rows `0..cut-1`, validation rows `cut..end` of the training file, test rows `W..end`, reduced by `channel_feature_mask`. | The same rows and mask as the deep models will use. Test rows before W are dropped, so every model is scored on the same rows. |
| `baselines.PCABaseline` | Keeps the fewest components that explain **at least** 95% of training variance (`n_components_for`). Score = squared reconstruction error. | If every kept column is constant (D-12, D-13), it keeps no component and scores the squared distance from the training mean. scikit-learn's PCA would keep one component there and give every row an error of 0. A test shows this. No standardising: the sensor is already scaled and the flags are 0/1. |
| `baselines.IsolationForestBaseline` | scikit-learn's Isolation Forest (defaults, written in `config.yaml`, seed 42). Score = `-score_samples`, higher = more anomalous. | It never splits on a column that is constant in training, so it can't see a frozen sensor. A test shows this limit. It is reported, not worked around. |
| `baselines.random_scores(rng, n_val, n_test)` | Uniform random validation and test scores, 20 seeds from the config. | A sanity row through the exact same threshold and scoring. A model that can't beat it has learned nothing useful. |

## Results: five starter channels (10 events, 28836 scored rows)

From `results/phase4_starters_table.md`. Random: mean ± standard deviation (ddof = 1) over 20 seeds.

| Method | TP | FP | FN | Precision | Recall | F1 | Rows under alarm | Row F1 |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | 8 | 125 | 2 | 0.060 | 0.800 | 0.112 | 1.557% | 0.021 |
| PCA | 5 | 170 | 5 | 0.029 | 0.500 | 0.054 | 3.322% | 0.132 |
| Random scores | 7.2 ± 1.2 | 272.4 ± 37.6 | 2.8 ± 1.2 | 0.026 ± 0.005 | 0.720 ± 0.115 | 0.050 ± 0.009 | 1.869% ± 0.408 | 0.033 ± 0.011 |
| NASA telemanom (published) | 7 | 3 | 3 | 0.700 | 0.700 | 0.700 | 6.568% | 0.513 |

No channel is flooded for any method.

## What this shows

- **Event recall is cheap.** Random scores hit 7.2 of 10 events, because about 270 short alarms land all over the file. Precision is the hard part, which is why event F1 is never quoted without rows under alarm and row F1.
- **Isolation Forest** beats the random spread at event level (F1 0.112). It does **not** beat random at row level (row F1 0.021 against 0.033 ± 0.011). Its row precision is 0.078, while 10.2% of scored rows are anomalous, so its alarms are no more likely to fall inside an event than random ones.
- **PCA** does **not** beat random at event level (F1 0.054, inside the random spread). It does beat it at row level (0.132), mostly on D-14: the training sensor never changes there, so any change in test shows in full in the error.
- **Limits seen in the data:** on D-14, Isolation Forest can't see the sensor. On T-1, the sensor carries almost all the training variance, so PCA keeps one component that is the sensor axis. It then reconstructs every sensor value, and the threshold falls to the 1e-6 floor (`n_components` and `threshold_value` in the per-channel file). Both baselines see one row at a time, so they miss anomalies that are only unusual in context.
- Both baselines are far below NASA's published detections (event F1 0.700, row F1 0.513). No setting was changed after these results were seen.
