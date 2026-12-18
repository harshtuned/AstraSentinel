# Phase 5: Deep models (LSTM forecaster and 1D-CNN autoencoder)

**Goal:** two deep models, trained one per channel with one fixed setting, and scored through the same static threshold and scoring code as the baselines.
Run from the repo root: `.\.venv\Scripts\python.exe -m pytest -q` (278 tests), then `python -m src.train overfit`, `time`, `train` (resumes) and `report`. Checkpoints and scores stay local (`results/checkpoints/`, `results/scores/`). Loss histories, tables and figures are committed.

## What each part does, and why

| Part | What it does | Why this way |
|---|---|---|
| `model.LSTMForecaster` | LSTM (80 units, 2 layers, dropout 0.3), dropout on the last step, then one linear output. It reads rows `t-250..t-1` and predicts `sensor[t]`. | The window ends one row before `t`, so the score `|prediction - sensor[t]|` compares a forecast with what happened. It has 83921 parameters for A-4. |
| `model.CNNAutoencoder` | Two strided convolutions down to an 8 x 10 bottleneck, then two transposed convolutions back up to 250 rows. It reads rows `t-249..t`. | The input is **transposed** to `(batch, F, 250)`. A reshape gives the same shape but mixes rows with columns. Three tests check which rows each output reads, and all three fail if a reshape is used. |
| `train.load_channel_data` | Keeps column 0 plus the flags from `channel_feature_mask`, and splits targets by time (80% / 20%). | These are the same rows and mask the baselines use, and the mask is built from training rows only. |
| `train.fit`, `EarlyStopping` | Adam (learning rate 1e-3), MSE loss, batches of 64, at most 35 epochs, training batches shuffled. It stops after 10 epochs without an improvement of at least 0.0003, then restores the epoch with the **lowest** validation loss. | Those are two separate rules. On A-4 the LSTM last improved by 0.0003 or more at epoch 9, so it stopped at epoch 19. Epoch 15 was slightly lower than epoch 9, so epoch 15's weights are the ones restored. |
| validation loss | The mean squared validation score. For the CNN this is the **last window position only**. | The CNN trains on all 250 positions, and a validation window shares rows with training windows. Only its last row has not been trained on. |
| `train.predict` | Scores in `eval()` mode with no gradients. Score `i` belongs to test row `W + i`. | It saves scores in the baselines' format, so `static_detect` and the scoring code are reused unchanged. |
| `train.train_channel` | Resets every seed, then trains and scores. It saves the scores, the loss history and, last, the checkpoint. | The checkpoint stores a fingerprint of the settings and data. A finished channel is skipped, and a changed one is trained again. |
| `baselines.last_value_scores` | Scores row `t` as `|sensor[t] - sensor[t-1]|`. | It is the simplest possible forecast, so a model should beat it. |

**Checks before training.** (a) With dropout off, both models were trained on 16 fixed A-4 windows until they memorised them. The LSTM's final loss is 1.0e-11 of the loss from always predicting the mean, and the CNN's is 0.018 of it. The limit is 0.05, so both pass. (b) One A-4 epoch takes 4.0 s for the LSTM and 0.3 s for the CNN. With all 35 epochs on every channel, the estimate is 14 minutes, under the 2-hour limit. Training itself took about 14 minutes.

## Results: five starter channels, static threshold

From `results/phase5_starters_table.md`. Random is the mean ± standard deviation over 20 seeds.

| Method | TP | FP | FN | F1 | Rows under alarm | Row F1 |
|---|---|---|---|---|---|---|
| Isolation Forest | 8 | 125 | 2 | 0.112 | 1.557% | 0.021 |
| PCA | 5 | 170 | 5 | 0.054 | 3.322% | 0.132 |
| LSTM forecaster | 9 | 222 | 1 | 0.075 | 2.972% | 0.157 |
| 1D-CNN autoencoder | 8 | 119 | 2 | 0.117 | 2.348% | 0.149 |
| Random scores | 7.2 ± 1.2 | 272.4 ± 37.6 | 2.8 ± 1.2 | 0.050 ± 0.009 | 1.869% ± 0.408 | 0.033 ± 0.011 |
| Last value | 10 | 159 | 0 | 0.112 | 1.082% | 0.051 |
| NASA telemanom (published) | 7 | 3 | 3 | 0.700 | 6.568% | 0.513 |

No channel is flooded. On D-14, though, both deep models raise alarms on 17% to 19% of the rows.

## What this shows

- **Both deep models beat random** at row level, by a wide margin. At event level both beat it too. Against the last-value row (event F1 0.112, with all 10 events found), the LSTM is lower (0.075) and the CNN is about level (0.117). At row level both beat last value (0.157 and 0.149 against 0.051).
- **False alarms are the problem.** The models produce 222 and 119 false ranges, while NASA's pipeline produces 3. NASA's pipeline uses a pruned dynamic threshold. Phase 6 applies that method to every model.
- **LSTM against last value** (validation MSE): the LSTM is lower on 4 of 5 channels, at 0.25 to 0.57 times the last-value error. On D-14 the training sensor never changes, so last value is exact and the LSTM cannot beat it. The CNN's last position never beats last value. Its encoder never reads the last 6 window rows, so its output for row `t` comes from rows `t-42..t-6`. In effect, it forecasts at least 6 rows ahead.
- **Not fully converged.** The CNN's best epoch is the last one (35 of 35) on A-4, P-1 and C-1. The LSTM's best is epoch 33 or 34 on P-1, T-1 and C-1. 35 epochs is the fixed limit for every channel, so it was not raised.
- **A-4 failure case** (`figures/phase5_A-4_*.png`): inside the labelled event the sensor freezes at 0.5. Both models soon settle on a flat prediction, and their error stays below the threshold. Only the start and the end of the event cross it.

No setting was changed after these results were seen.
