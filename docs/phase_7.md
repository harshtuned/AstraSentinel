# Phase 7: Every labelled channel

**Status: done.** All 162 deep models (LSTM and CNN on 81 channels) were trained on a Kaggle T4, and the tables are built from them.

**Goal:** run all four models on the 81 labelled channels (104 events) with the settings of the five starter channels, and show the comparison twice: for all channels, and without the 11 channels whose test sensor does not span [-1, 1].

## How to run it

Run from the repo root with `.\.venv\Scripts\python.exe`. Tests: `-m pytest -q` (465 tests).

| Step | Where | Command |
|---|---|---|
| 1. Plan, and the laptop's starter scores | laptop | `python -m src.full_run plan` |
| 2. Baselines | laptop | `python -m src.full_run baselines` |
| 3. Train 162 models | Kaggle, GPU T4 | `notebooks/02_kaggle_full_run.ipynb`, *Save & Run All* |
| 4. Unpack `full_run.zip` | laptop | `Expand-Archive full_run.zip -DestinationPath results -Force` |
| 5. Tables | laptop | `python -m src.full_run report` |
| 6. Failure cases | laptop | `python -m scripts.failure_cases` |
| 7. Score the Kaggle starters again on the CPU | laptop | `python -m scripts.rescore_starters` |

Scores and checkpoints are too large for the repo, so steps 5 to 7 need steps 2 to 4 first.

## What each part does, and why

| Part | What it does | Why this way |
|---|---|---|
| `full_run.full_config` | Same settings, but scores, checkpoints and loss histories go to `results/full_run/`. | The starter results of the earlier phases stay as they are. |
| `training_plan`, `check_plan` | The plan lists all 162 models, each with a hash of its settings, training code and data files. `smoke`, `train`, `status` and `report` compare their own hashes with it first. | A different copy of the data or code is found before GPU time is used, and before a table is built. |
| `smoke_test` | One batch forward and backward through both models with the deterministic options on, each twice from the same seed. Then the plan check. | An operation without a repeatable version, or layers that another PyTorch version describes differently, stop the notebook in the first minutes. |
| `train_everything` | Calls the unchanged `train.train_channel` for every model. It saves after each one, skips finished ones, and starts no new model after 10 hours. | Kaggle only saves a notebook that ends within 12 hours. Ending early keeps the results, and a second run continues from them, on the same kind of GPU only. |
| `save_status` | Counts the finished models with `unfinished_models`: settings, code, data and saved scores of each one must fit. Exit code 3 if some are missing. | The notebook's last line uses this count. Counting checkpoint files would also count outdated ones. |
| `make_deterministic` | Switches on PyTorch's deterministic options before the GPU is used: `use_deterministic_algorithms(True)`, cuDNN deterministic, no cuDNN benchmark, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. | The same GPU should then give the same numbers twice. An operation without a repeatable version raises an error instead of passing unnoticed. |
| `compare_starters` | Compares the 10 starter models with the laptop's scores, row by row: identical or not, rows that differ, mean and largest difference. Runs at the end of the notebook and again in the report. | It shows how much another machine with another PyTorch version changes the scores. The laptop's scores are committed as one 255 KB file, because Kaggle needs them. |
| `add_run_info`, `check_one_gpu` | `run_info.json` holds the commit, versions, GPU, deterministic options and models of each session. The report refuses models of a CPU, of an unknown GPU or of two kinds of GPU. | Laptop and Kaggle starters have the same settings, code and data. Only the device tells them apart, so nothing else would notice a mix. |
| `score_baselines` | Isolation Forest, PCA and last-value scores for every channel. | They need no GPU. On the laptop they use the package versions in `requirements.txt`. |
| `build_report` | Finds each detector's alarms once, then counts them for both channel groups. It stops if the plan does not match, or a deep model is missing or outdated. | Both tables show the same alarms, and the second one only leaves channels out. |
| `scripts/failure_cases.py` | Picks three failures by a fixed rule and writes every number used for them below, plus the figure. | Nobody chooses the cases that are easy to explain. It trains nothing and reads saved scores. |
| `scripts/rescore_starters.py` | Scores the 10 Kaggle starter models again on the laptop's CPU and compares scores and alarms. | The results must not depend on where a finished model is scored. |
| `check_starters` | Compares the starter rows of Isolation Forest, PCA, last value and NASA with the Phase 6 file. | These detectors use no GPU, so their rows must be identical. All 40 are. |

**Decided before the run:** all 81 channels are trained on Kaggle, the five starters included, and the tables use only those models. Mixing laptop and Kaggle models would mix machines in one table. The report shows the starters from both next to each other.

**The notebook runs one fixed commit** of the branch `phase-7-full-run`, not the newest state of a branch. If training code or settings change before the run, `COMMIT` in its first code cell must move too. `tests/test_kaggle_notebook.py` fails until it does.

## Results

From `results/phase7_summary.csv`. The first columns are for all 81 channels (104 events). The last three leave out the 11 channels and keep 70 channels with 92 events. Random is the mean over 20 seeds. The chance percentile says how many percent of 1000 random shifts of the same alarms have a lower row F1. `results/phase7_table.md` has all columns for both groups.

| Method | Threshold | TP | FP | FN | F1 | Rows under alarm | Row F1 | Chance percentile | F1, 70 ch. | Rows under alarm, 70 ch. | Row F1, 70 ch. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 66 | 1846 | 38 | 0.065 | 3.422% | 0.068 | 95.7 | 0.061 | 3.276% | 0.065 |
| Isolation Forest | dynamic | 3 | 1 | 101 | 0.056 | 0.180% | 0.009 | 100.0 | 0.042 | 0.174% | 0.008 |
| PCA | static | 74 | 1873 | 30 | 0.072 | 15.907% | 0.363 | 100.0 | 0.069 | 16.202% | 0.378 |
| PCA | dynamic | 56 | 147 | 48 | 0.365 | 9.730% | 0.260 | 100.0 | 0.344 | 9.243% | 0.242 |
| LSTM forecaster | static | 98 | 2677 | 6 | 0.068 | 19.591% | 0.437 | 100.0 | 0.064 | 20.202% | 0.450 |
| LSTM forecaster | dynamic | 66 | 8 | 38 | 0.742 | 4.698% | 0.325 | 100.0 | 0.762 | 4.615% | 0.333 |
| LSTM forecaster | dynamic, no sensor check | 75 | 21 | 29 | 0.750 | 5.848% | 0.339 | 100.0 | 0.773 | 5.793% | 0.348 |
| 1D-CNN autoencoder | static | 95 | 2620 | 9 | 0.067 | 23.369% | 0.400 | 100.0 | 0.062 | 23.705% | 0.409 |
| 1D-CNN autoencoder | dynamic | 63 | 34 | 41 | 0.627 | 5.659% | 0.304 | 100.0 | 0.637 | 5.403% | 0.311 |
| Random scores | static | 76.8 | 4620.8 | 27.2 | 0.032 | 2.413% | 0.054 | 56.2 | 0.029 | 2.440% | 0.056 |
| Random scores | dynamic | 0.1 | 0.7 | 104.0 | 0.001 | 0.029% | 0.000 | n/a | 0.001 | 0.030% | 0.000 |
| Last value | static | 88 | 1947 | 16 | 0.082 | 6.705% | 0.223 | 100.0 | 0.077 | 6.858% | 0.228 |
| Last value | dynamic | 45 | 5 | 59 | 0.584 | 2.467% | 0.161 | 100.0 | 0.588 | 2.275% | 0.163 |
| Last value | dynamic, no sensor check | 69 | 24 | 35 | 0.701 | 4.464% | 0.248 | 100.0 | 0.715 | 4.363% | 0.255 |
| NASA telemanom (published) | its own | 86 | 13 | 18 | 0.847 | 5.381% | 0.349 | 100.0 | 0.840 | 5.087% | 0.343 |

NASA's file gives 87 true positives because it lists P-2 twice. Here P-2 is one event.

- **The LSTM with the dynamic threshold is the best of the four models:** event F1 0.742 with 4.7% of rows under alarm. It stays below NASA's published result (0.847 with 5.4%).
- **With the dynamic threshold, the LSTM beats last value** on event F1 and on row F1. With the sensor check, event F1 is 0.742 with 4.7% of rows under alarm, against 0.584 with 2.5%. Row F1 is 0.325 against 0.161. Without the check the gap is smaller: event F1 0.750 with 5.8% against 0.701 with 4.5%, which is 6 more events and 3 fewer false alarms. Row F1 is 0.339 against 0.248.
- **With the static threshold, the LSTM's event F1 is lower than last value's:** 0.068 with 19.6% of rows under alarm, against 0.082 with 6.7%. Its row F1 is higher: 0.437 against 0.223.
- **As a forecaster, the LSTM is often no better than last value.** Its validation error is lower on 37 of 81 channels. On 24 it is not. On the other 20 the validation sensor never changes, so last value makes no error at all.
- **With the dynamic threshold and the sensor check, the CNN beats last value too:** event F1 0.627 with 5.7% of rows under alarm, against 0.584 with 2.5%. Row F1 is 0.304 against 0.161.
- **Without the sensor check the CNN's result is mixed.** It is worse on event F1 (0.617 with 6.9%, against 0.701 with 4.5%) and better on row F1 (0.295 against 0.248). The static threshold shows the same split: event F1 0.067 with 23.4% against 0.082 with 6.7%, and row F1 0.400 against 0.223.
- **Isolation Forest is hardly better than random.** Its static row F1 is 0.068, and random scores reach 0.054 ± 0.018. It cannot see the sensor in the 16 channels whose training sensor never changes.
- **The static threshold gives far too many alarms.** The LSTM finds 98 of 104 events with it, but with 2677 false alarms and 19.6% of rows under alarm. It floods 11 channels, which means alarms on more than half of the normal rows. The CNN floods 10.
- **Without the 11 channels** the order by event F1 is the same for both thresholds.

## Three failure cases

All three are failures of the LSTM, the best of the four models. The rule: the longest event that the dynamic threshold misses, the longest dynamic alarm that touches no event, and the channel where the static threshold puts the most normal rows under alarm. A channel is used once. A-9 also has the longest false alarm (431 rows), so the next longest is taken. The rule was written after the results table was known. Numbers: `results/phase7_failure_cases.csv`.

![Three failures of the LSTM](../results/figures/phase7_failure_cases.png)

1. **Missed event: A-9, rows 4569 to 8433 (3865 rows).** In training the sensor is always close to -1 or 1 (|sensor| is at least 0.98). In the test file it drifts slowly between these levels, which the model has never seen, so its error is high from the start. During the event the sensor sinks towards -1, a level it knows, and the mean error **falls** from 0.171 to 0.114. To the model, the event looks more normal than the rows before it. The event is also longer than the 2100 rows the dynamic threshold compares with. NASA's published result misses it too.
2. **False alarm: E-13, rows 1315 to 1683 (369 rows).** This sensor jumps up and down in pulses, and the LSTM gets the moment of a jump wrong.
   - *Where the errors are.* The mean error is 0.366 on jump rows (the sensor changed by more than 0.2) and 0.051 on flat rows (by at most 0.05). In the whole test file 94 errors are over the static limit: 61 fall on a jump, 29 fall one to three rows before one, and 4 elsewhere. This alarm has five of them, all just before a jump.
   - *Why they raise an alarm.* All errors around the jumps together lift the smoothed error to 0.150, over the threshold of 0.125. With the scores on the jumps and up to three rows before them set to the median, the peak is 0.093 and the alarm is gone. With only the five biggest set to the median, the alarm stays (0.127).
   - *Why it is so long.* Between rows 1415 and 1583, 59 rows reach the threshold and 110 do not. Telemanom's method adds 100 rows on each side of every row that does, which bridges the 110 rows and extends both ends: 59 + 110 + 200 = 369.
   - *What it means.* Two of the three real events here have lower peaks (0.092 and 0.113) and are missed. No fixed limit on this score could find them without raising this false alarm too.
3. **Flood: D-5, all 7327 normal rows under the static threshold.** The training sensor stays between 0.999 and 1. The test sensor sits near -1. The model has learned one level, so it is wrong by about 1.65 on normal rows, while the limit from the validation rows is 0.010. Its lowest score is at row 4817, inside the event, where the sensor jumps to the level known from training. One alarm over the whole file gives this channel an event F1 of 1.00 with 100% of rows under alarm, and a row F1 of 0.014. This is why event F1 is never shown alone.

Cases 1 and 3 have the same cause: the test sensor runs at levels that training never showed. Case 2 comes from a sensor that is hard to predict even when nothing is wrong.

## Kaggle against the laptop

None of the 10 starter models gives exactly the laptop's scores. The table shows the mean difference as a share of the laptop's mean test score, and the best epoch (laptop / Kaggle).

| Model | A-4 | P-1 | T-1 | C-1 | D-14 |
|---|---|---|---|---|---|
| LSTM forecaster | 13.9% (15 / 9) | 21.5% (54 / 57) | 17.8% (38 / 54) | 53.8% (49 / 46) | 5.6% (9 / 13) |
| 1D-CNN autoencoder | 9.3% (36 / 41) | 12.6% (29 / 29) | 12.9% (46 / 41) | 11.4% (32 / 32) | 0.0003% (17 / 17) |

- The LSTM had to differ, because the GPU draws other dropout masks. The CNN has no dropout. Its first epochs are almost identical on both machines, then tiny rounding differences grow during training.
- The PyTorch version differs too: 2.11.0 on Kaggle, 2.15.0 on the laptop. So these numbers show the effect of machine and version together.
- On the five starters the dynamic threshold finds the same number of events from both runs (LSTM 5 of 10, CNN 3 of 10), but the LSTM's row F1 is 0.279 instead of 0.341. One training run is one sample, so small gaps between models in the results table prove little.

## Checked, and not checked

- The Kaggle run took one session on commit `f4de7e6`, with 0.25 hours of training. The smoke test and the plan check passed there. The laptop then verified all 162 models again: settings, code, data and saved scores.
- Best epoch, number of epochs and validation error of all 162 models are the same in the run's log and in the checkpoints.
- All 10 starter models were scored again on the laptop's CPU from the Kaggle weights. The largest difference in a test score is 4.8e-06, and 0 of 645 alarms changed (624 static, 10 dynamic, 11 dynamic without the sensor check). File: `results/phase7_starters_rescored.csv`.
- The summary was recomputed from the per-channel file, and all 26 rows agree. The 40 starter rows of the detectors without a GPU are identical to Phase 6.
- Each check around the run was broken on purpose, 32 ways in total, and a test failed every time.
- Seven of the ten starter models were trained again on the laptop with the deterministic options on. All scores are identical to the earlier ones, so the options themselves change nothing on a CPU.
- Not checked: whether two full GPU runs give identical numbers (the smoke test repeats only one batch), and how much the results change with another seed.
