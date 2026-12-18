# Phase 7: Every labelled channel

**Status: the code is ready, the GPU run is not done.** LSTM and CNN on all 81 channels: **not run yet**. The three failure cases need those results, so they are not written yet either.

**Goal:** run all four models on the 81 labelled channels (104 events) with the settings of the five starter channels, and show the comparison twice: for all channels, and without the 11 channels whose test sensor does not span [-1, 1].

## How to run it

Run from the repo root with `.\.venv\Scripts\python.exe`. Tests: `-m pytest -q` (453 tests).

| Step | Where | Command |
|---|---|---|
| 1. Plan, and the laptop's starter scores | laptop | `python -m src.full_run plan` |
| 2. Baselines | laptop | `python -m src.full_run baselines` |
| 3. Train 162 models | Kaggle, GPU T4 | `notebooks/02_kaggle_full_run.ipynb`, *Save & Run All* |
| 4. Unpack `full_run.zip` | laptop | `Expand-Archive full_run.zip -DestinationPath results -Force` |
| 5. Tables | laptop | `python -m src.full_run report` |

Until step 3 is done, `report --baselines-only` writes the tables without the deep models and says so in them.

## What each part does, and why

| Part | What it does | Why this way |
|---|---|---|
| `full_run.full_config` | Same settings, but scores, checkpoints and loss histories go to `results/full_run/`. | The starter results of the earlier phases stay as they are. |
| `training_plan`, `check_plan` | The plan lists all 162 models, each with a hash of its settings, training code and data files. `smoke`, `train`, `status` and `report` compare their own hashes with it first. | A different copy of the data or code is found before GPU time is used, and before a table is built. |
| `smoke_test` | One batch forward and backward through both models with the deterministic options on, each twice from the same seed. Then the plan check. | An operation without a repeatable version, or layers that another PyTorch version describes differently, stop the notebook in the first minutes. |
| `train_everything` | Calls the unchanged `train.train_channel` for every model. It saves after each one, skips finished ones, and starts no new model after 10 hours. | Kaggle only saves a notebook that ends within 12 hours. Ending early keeps the results, and a second run continues from them, on the same kind of GPU only. |
| `save_status` | Counts the finished models with `unfinished_models`: settings, code, data and saved scores of each one must fit. Exit code 3 if some are missing. | The notebook's last line uses this count. Counting checkpoint files would also count outdated ones. |
| `make_deterministic` | Switches on PyTorch's deterministic options before the GPU is used: `use_deterministic_algorithms(True)`, cuDNN deterministic, no cuDNN benchmark, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. | The same GPU should then give the same numbers twice. An operation without a repeatable version raises an error instead of passing unnoticed. |
| `compare_starters` | Compares the 10 starter models with the laptop's scores, row by row: identical or not, rows that differ, mean and largest difference. Runs at the end of the notebook and again in the report. | It shows how much the machine alone changes the scores. The laptop's scores are committed as one 255 KB file, because Kaggle needs them. |
| `add_run_info`, `check_one_gpu` | `run_info.json` holds the commit, versions, GPU, deterministic options and models of each session. The report refuses models of a CPU, of an unknown GPU or of two kinds of GPU. | Laptop and Kaggle starters have the same settings, code and data. Only the device tells them apart, so nothing else would notice a mix. |
| `score_baselines` | Isolation Forest, PCA and last-value scores for every channel. | They need no GPU. On the laptop they use the package versions in `requirements.txt`. |
| `build_report` | Finds each detector's alarms once, then counts them for both channel groups. It stops if the plan does not match, or a deep model is missing or outdated. | Both tables show the same alarms, and the second one only leaves channels out. |
| `check_starters` | Compares the starter rows of Isolation Forest, PCA, last value and NASA with the Phase 6 file. | These detectors use no GPU, so their rows must be identical. All 40 are. |

**Decided before the run:** all 81 channels are trained on Kaggle, the five starters included, and the tables use only those models. Mixing laptop and Kaggle models would mix machines in one table. The report shows the starters from both next to each other.

**The two machines will not give the same LSTM scores, even with the deterministic options.** Dropout masks come from the GPU's own random generator, so they are other masks than on the CPU. The CNN has no dropout, so only rounding differs there.

**The notebook runs one fixed commit** of the branch `phase-7-full-run`, not the newest state of a branch. If training code or settings change before the run, `COMMIT` in its first code cell must move too. `tests/test_kaggle_notebook.py` fails until it does.

## Results so far (no deep models)

From `results/phase7_table.md`, all 81 channels. Random is the mean over 20 seeds.

| Method | Threshold | TP | FP | FN | F1 | Rows under alarm | Row F1 | Chance percentile |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 66 | 1846 | 38 | 0.065 | 3.422% | 0.068 | 95.7 |
| Isolation Forest | dynamic | 3 | 1 | 101 | 0.056 | 0.180% | 0.009 | 100.0 |
| PCA | static | 74 | 1873 | 30 | 0.072 | 15.907% | 0.363 | 100.0 |
| PCA | dynamic | 56 | 147 | 48 | 0.365 | 9.730% | 0.260 | 100.0 |
| LSTM forecaster | both | not run yet | | | | | | |
| 1D-CNN autoencoder | both | not run yet | | | | | | |
| Random scores | static | 76.8 | 4620.8 | 27.2 | 0.032 | 2.413% | 0.054 | 56.2 |
| Random scores | dynamic | 0.1 | 0.7 | 104.0 | 0.001 | 0.029% | 0.000 | n/a |
| Last value | static | 88 | 1947 | 16 | 0.082 | 6.705% | 0.223 | 100.0 |
| Last value | dynamic | 45 | 5 | 59 | 0.584 | 2.467% | 0.161 | 100.0 |
| Last value | dynamic, no sensor check | 69 | 24 | 35 | 0.701 | 4.464% | 0.248 | 100.0 |
| NASA telemanom (published) | its own | 86 | 13 | 18 | 0.847 | 5.381% | 0.349 | 100.0 |

NASA's file gives 87 true positives because it lists P-2 twice. Here P-2 is one event.

- **Last value is a strong simple rule.** It needs no training, and with the dynamic threshold it reaches F1 0.701 (0.584 with the sensor check). The LSTM has to beat this to be worth training.
- **PCA with the static threshold floods 8 channels** (D-5, R-1, A-8, A-9, M-6, P-15, P-14, M-7). Its row F1 of 0.363 comes with 15.9% of all rows under alarm.
- **Without the 11 channels** (70 channels, 92 events) the order by event F1 stays the same. By row F1, last value without the sensor check (0.255) passes PCA with the dynamic threshold (0.242).

## Checked, and not checked

- A dry run of the notebook on the laptop's CPU, with one epoch per model, trained all 162 models in two sessions. The first stopped at its time limit, and the second continued from its zip file. The full report was then built from it, to test steps 4 and 5. That table showed test scores of one-epoch models. They were deleted, and no setting changed because of them.
- The final notebook was rehearsed on the laptop's CPU from its fixed commit, with Linux line endings and the real settings, but a short time limit. Session 1 passed the smoke test, skipped the finished models, trained one new one (LSTM on S-1) and packed the zip. Session 2 found that run both as a folder and as an unpacked zip, continued from it, and verified the same 11 models.
- Each check around the run was broken on purpose, 32 ways in total, and a test failed every time.
- Seven of the ten starter models (all five CNNs, the LSTMs of A-4 and D-14) were trained again on the laptop with the deterministic options on. All scores are identical to the earlier ones, so the options themselves change nothing on a CPU.
- Not checked: the notebook on Kaggle itself, the training time on a T4, whether two GPU runs give identical numbers, and how far the Kaggle starter scores are from the laptop's. The notebook measures the last one.
