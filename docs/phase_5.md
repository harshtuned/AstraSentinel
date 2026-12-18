# Phase 5: Deep models (LSTM forecaster and 1D-CNN autoencoder)

**Goal:** two deep models, trained one per channel with one fixed setting, and scored through the same static threshold and scoring code as the baselines.
Run from the repo root: `.\.venv\Scripts\python.exe -m pytest -q` (301 tests), then `python -m src.train overfit`, `time`, `train` (resumes) and `report`. Checkpoints and scores stay local (`results/checkpoints/`, `results/scores/`). Loss histories, tables and figures are committed.

## What each part does, and why

| Part | What it does | Why this way |
|---|---|---|
| `model.LSTMForecaster` | LSTM (80 units, 2 layers, dropout 0.3), dropout on the last step, then one linear output. It reads rows `t-250..t-1` and predicts `sensor[t]`. | The window ends one row before `t`, so the score `abs(prediction - sensor[t])` compares a forecast with what happened. It has 83921 parameters for A-4. |
| `model.CNNAutoencoder` | Two strided convolutions, a dense bottleneck of 32 numbers, and two transposed convolutions back up to 250 rows. It reads rows `t-249..t`. It has 21105 parameters for A-4. | The scored last position depends on every row of the window, and no layer pads. The input is **transposed** to `(batch, F, 250)`: a reshape gives the same shape but mixes rows with columns, and a test on the first layer catches that. |
| `train.load_channel_data` | Applies `channel_feature_mask` and splits targets by time (80% / 20%). | Same rows and mask as the baselines, built from training rows only. |
| `train.fit`, `EarlyStopping` | Adam (learning rate 1e-3), MSE loss, batches of 64, at most 100 epochs, training batches shuffled. It stops after 10 epochs without an improvement of at least 0.0003, then restores the epoch with the **lowest** validation loss. | Two separate rules. On A-4 the LSTM last improved by 0.0003 or more at epoch 9, so it stopped at 19, but epoch 15 was slightly lower and is the one restored. |
| validation loss | The mean squared validation score. For the CNN this is the **last window position only**. | The CNN trains on all 250 positions, and a validation window shares rows with training windows. Only its last row has not been trained on. |
| `train.predict` | Scores in `eval()` mode. Score `i` belongs to test row `W + i`. | Same format as the baselines, so the threshold and scoring code are reused. |
| `train.train_channel` | Resets every seed, trains, scores, and saves the checkpoint last. | The checkpoint holds a fingerprint of the settings, the data files and the code that trains and scores. Finished channels are skipped, changed ones are trained again, and the report refuses outdated ones. Editing only the report or the plots changes nothing. |
| `baselines.last_value_scores` | Scores row `t` as `abs(sensor[t] - sensor[t-1])`. | It is the simplest possible forecast, so a model should beat it. |

**Checks before training.** (a) With dropout off, both models memorise 16 fixed A-4 windows. Compared with always predicting the mean, the loss falls to 1.0e-11 (LSTM) and 0.003 (CNN); the limit is 0.05. (b) One A-4 epoch takes 4.8 s (LSTM) and 0.3 s (CNN), so 100 epochs everywhere would take 47 minutes. Early stopping ended every run by epoch 54, and training took about 17 minutes.

## Two earlier CNN versions, and the epoch limit

| Version | Layers | Why it was changed |
|---|---|---|
| 1 | Down: kernel 7, stride 5, padding 3, to an 8 x 10 bottleneck. Last layer: kernel 7, padding 3. | Its strides never read the last rows of the window. The output for row `t` came from rows `t-42..t-6` only, so it never saw the row it was meant to reconstruct. |
| 2 | Down: kernel 5, stride 5, no padding. Last layer: kernel 7, padding 3. | It saw row `t`, but only the last 25 of the 250 rows, and the padding mixed zeros into the scored position. It was never trained. |
| 3 (used) | Kernel 5, stride 5, dense bottleneck of 32, last layer kernel 1. | Every row of the window reaches the scored position, and nothing pads. |

Both faults show up on an untrained network, and `tests/test_model.py` checks that versions 1 and 2 fail. The epoch limit went from 35 to 100 because several validation losses were still falling at epoch 35. Version 1's test results were already known by then (they are in the git history), but they were not the reason: version 1 scored better, with event F1 0.117 and 2.348% of rows under alarm.

## Results: five starter channels, static threshold

From `results/phase5_starters_table.md`. Random is the mean ± standard deviation over 20 seeds.

| Method | TP | FP | FN | F1 | Rows under alarm | Row F1 |
|---|---|---|---|---|---|---|
| Isolation Forest | 8 | 125 | 2 | 0.112 | 1.557% | 0.021 |
| PCA | 5 | 170 | 5 | 0.054 | 3.322% | 0.132 |
| LSTM forecaster | 10 | 268 | 0 | 0.069 | 3.125% | 0.160 |
| 1D-CNN autoencoder | 9 | 290 | 1 | 0.058 | 17.052% | 0.126 |
| Random scores | 7.2 ± 1.2 | 272.4 ± 37.6 | 2.8 ± 1.2 | 0.050 ± 0.009 | 1.869% ± 0.408 | 0.033 ± 0.011 |
| Last value | 10 | 159 | 0 | 0.112 | 1.082% | 0.051 |
| NASA telemanom (published) | 7 | 3 | 3 | 0.700 | 6.568% | 0.513 |

No channel is flooded, but the CNN raises alarms on 41% of the rows of T-1 and 38% of D-14. The LSTM raises them on 17% of D-14.

## What this shows

- **The CNN is no better than chance here.** Its event F1 (0.058) is inside the random spread (0.050 ± 0.009). Its row F1 looks higher than random's only because it raises alarms on far more rows. Its row precision is 0.101, and 10.2% of the scored rows are anomalous anyway.
- **This was checked for a bug first.** Scores recomputed one window at a time match the saved ones. On T-1 the test windows look much less like the training windows than the validation windows do, so a threshold taken from validation is too low. On D-14 the training sensor never changes, so the threshold is tiny. The dense bottleneck also lets one unusual row raise the scores of later rows until it leaves the window. That explains part of the D-14 alarms, not all of them.
- **The LSTM beats random** clearly at row level (row F1 0.160 against 0.033 ± 0.011, row precision 0.340) and narrowly at event level (0.069). It is below the last-value row at event level (0.112), but above it at row level (0.051).
- **False alarms are the main problem:** 268 and 290 false ranges, against 3 for NASA's pipeline, which uses a pruned dynamic threshold. Phase 6 applies that method to every model.
- **LSTM against last value** (validation MSE): the LSTM is lower on 4 of 5 channels, at 0.16 to 0.54 times the last-value error. It does not beat it on D-14, where the training sensor never changes and last value is exact. The CNN sees row `t`, so its validation error is not a forecast error and can't be compared in the same way.
- **A-4 failure case** (`figures/phase5_A-4_*.png`): inside the labelled event the sensor freezes at 0.5. Both models settle near a flat value, and their error stays below the threshold. Only the start and the end of the event cross it.

No setting was changed because of these results.
