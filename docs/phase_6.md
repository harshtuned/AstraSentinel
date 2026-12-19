# Phase 6: Dynamic threshold, both thresholds on every model, chance test

**Goal:** add NASA's dynamic threshold, check it against NASA's own run, and put both thresholds on every detector. No model is trained again: all scores are the saved ones from Phases 4 and 5.
Run from the repo root: `.\.venv\Scripts\python.exe -m pytest -q` (365 tests), then `python -m src.compare nasa`, `lookahead` and `report`.

## What each part does, and why

| Part | What it does | Why this way |
|---|---|---|
| `thresholding.dynamic_ranges` | Port of `errors.py` from NASA JPL's telemanom. It smooths the scores (EWMA, span 105), slides a window of 2100 rows in steps of 70, picks a threshold per window, adds 100 rows around each alarm, does the same for unusually low scores, and prunes weak alarms. | The threshold follows the recent error level. Labels are never used. The settings are telemanom's, in `config.yaml`. Its licence text is in the file. |
| `count_windows`, `rows_to_ignore` | Telemanom's rules for short files. Under 2100 scores there is one window over the whole file (16 channels). The first 500 scores never raise an alarm (250 in files where telemanom scores under 2500 rows, none under 1800). | Telemanom scores the file length minus 260 rows, 10 fewer than we do. The limits are compared with its number, so every file gets the same rule as there. |
| sensor check | Ignores errors that are tiny compared with the sensor's spread. | Used for every score in sensor units: LSTM, CNN and last value. PCA and Isolation Forest scores are not in sensor units. |
| `evaluate.shift_test` | Slides a detector's alarms along every channel by 1000 random offsets, wrapping around, and reports the percentage of moves with a lower row F1 than the real one. | Many alarm rows give some row F1 by luck. About 50 means luck, close to 100 means the alarms are in the right places. |
| `compare.py` | Runs the three commands above. It stops if the static rows differ from Phase 5. | New file, so that thresholds, scoring and training code stay separate. |

## Check against NASA's own run

NASA's predictions went through our port (`results/phase6_nasa_check.csv`, one line per label row).

| | TP | FP | FN |
|---|---|---|---|
| Our port | 87 | 13 | 18 |
| NASA's ranges published on GitHub | 87 | 13 | 18 |
| NASA's log of the run in May 2018 | 84 | 11 | 21 |
| Our port with a pruning bug from 2018 | 84 | 11 | 21 |

- The smoothed errors are identical (largest difference 0), and so are all 82 published range lists.
- The log differs from our port on P-1, E-12, E-13, G-3 and T-1. The 2018 code looked up earlier alarms one batch (70 rows) too early while pruning. NASA fixed that in February 2019. With the bug switched on, all 82 log entries match.

**Where our port differs from telemanom:** (1) Telemanom skips one smoothing step for channel C-2 by name, because its anomaly comes early. That uses a label, so we don't. On NASA's run it costs one event (86, 13, 19). (2) The sensor check is optional, and uses 1 sensor value per row instead of 10. On NASA's run the second part changes no count. (3) We score the last 10 rows of each file, which telemanom leaves out. (4) A window of equal scores raises no alarm. Telemanom can stop with an error there. (5) Severity scores are left out.

## How far ahead the dynamic threshold looks

Measured by changing scores and watching the threshold, on all 265 windows of the five channels with the LSTM's scores (`results/phase6_lookahead.csv`).

- **After the first window:** a batch of 70 rows gets its threshold from the 2100 rows that end with the batch. A row looks **0 to 69 rows ahead**, 34.5 on average.
- **In the first window:** every row uses the whole window. The first row that can raise an alarm looks **1599 rows ahead** on A-4, P-1 and T-1, **1849** on D-14, and **1763** on C-1, where the window is the whole file. 1849 is also the most on any of the 81 channels. These rows are 29% of the scored rows.
- Because of the 100-row buffer, an alarm after the first window always starts at its batch's first row, up to 69 rows before the error that caused it.
- **Never decided:** the skipped start, and up to 69 rows before the last batch. That is 2222 of 28836 rows (7.7%) on the five starter channels.
- **One event of the 81 channels can never be found: C-2, rows 290 to 390.** C-2 skips no rows, but its first 250 smoothed scores are all replaced by one average. 250 equal values in a file of 1801 scores are at most 2.49 standard deviations from the mean, and the lowest threshold is 2.5. The buffer of the next score starts at row 400. Telemanom finds this event only because it skips the averaging for C-2 by name.
- **The static threshold** comes from validation scores only, so it looks at no test row. Joining alarms up to 10 rows apart does fill in up to 9 rows afterwards.

So the dynamic results are not what a live monitor would see at that moment.

## Results: five starter channels

From `results/phase6_starters_table.md`, which has every column. Random is the mean over 20 seeds.

| Method | Threshold | TP | FP | FN | F1 | Rows under alarm | Row F1 | Chance percentile |
|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 8 | 125 | 2 | 0.112 | 1.557% | 0.021 | 46.7 |
| Isolation Forest | dynamic | 0 | 0 | 10 | 0.000 | 0.000% | 0.000 | n/a |
| PCA | static | 5 | 170 | 5 | 0.054 | 3.322% | 0.132 | 99.7 |
| PCA | dynamic | 3 | 7 | 7 | 0.300 | 5.687% | 0.206 | 99.5 |
| LSTM forecaster | static | 10 | 268 | 0 | 0.069 | 3.125% | 0.160 | 100.0 |
| LSTM forecaster | dynamic | 5 | 0 | 5 | 0.667 | 3.447% | 0.341 | 100.0 |
| LSTM forecaster | dynamic, no sensor check | 6 | 0 | 4 | 0.750 | 4.952% | 0.500 | 100.0 |
| 1D-CNN autoencoder | static | 9 | 290 | 1 | 0.058 | 17.052% | 0.126 | 11.1 |
| 1D-CNN autoencoder | dynamic | 3 | 2 | 7 | 0.400 | 3.960% | 0.171 | 92.1 |
| Random scores | static | 7.2 | 272.4 | 2.8 | 0.050 | 1.869% | 0.033 | 60.1 |
| Random scores | dynamic | 0.0 | 0.0 | 10.0 | 0.000 | 0.000% | 0.000 | n/a |
| Last value | static | 10 | 159 | 0 | 0.112 | 1.082% | 0.051 | 100.0 |
| Last value | dynamic | 3 | 0 | 7 | 0.462 | 2.119% | 0.284 | 100.0 |
| Last value | dynamic, no sensor check | 6 | 0 | 4 | 0.750 | 4.383% | 0.365 | 100.0 |
| NASA telemanom (published) | its own | 7 | 3 | 3 | 0.700 | 6.568% | 0.513 | 100.0 |

The CNN gives the same result without the sensor check (`results/phase6_sensor_check.csv`). No channel is flooded. Figures: `results/figures/phase6_A-4.png` and `phase6_T-1.png`.

## Two choices made after seeing results

Both were made after the first version of this table, so they are not blind choices.

1. **The sensor check for last value.** At first only the LSTM and CNN had it. Last-value scores are in sensor units too, so now last value has it as well. This favours our own model: last value drops from F1 0.750 to 0.462, and from just ahead of the LSTM (0.667) to behind it. That is why both are also shown without the check.
2. **The limits for short files.** At first they were compared with our own number of scores, which is 10 higher than telemanom's. We noticed because an event of C-2 lies in the rows that were skipped, so a label played a part. Only C-2 changes: it now skips 0 rows instead of 250. No number in the table above changes, and that event still cannot be found (see above).

Every other threshold setting is telemanom's own or was fixed before any model was run.

## What this shows

- **The dynamic threshold trades recall for precision.** The LSTM goes from 268 false alarms to none, but finds 5 events instead of 10. Its precision of 1.000 rests on only 5 alarm ranges.
- **The LSTM is level with last value or better, depending on the check.** Without it both find 6 events with no false alarm (F1 0.750), and the LSTM is ahead on row F1, 0.500 against 0.365. With it the LSTM is ahead on both: F1 0.667 against 0.462, row F1 0.341 against 0.284. With the static threshold last value has the higher event F1 (0.112 against 0.069) and the LSTM the higher row F1 (0.160 against 0.051). The check costs the LSTM a correct alarm on T-1, and last value one event on T-1 and both on D-14.
- **Isolation Forest gets no dynamic alarm because of its scale.** Pruning needs a peak 13% above the next one, relative to the peak itself. These scores sit on a base of about 0.4, so the largest step is 7.1%, and all 43 windows that crossed the threshold are pruned. This says little about the model.
- **The random detector is silent for the same reason**, so "better than random" means nothing for the dynamic rows. The chance test is the fair check there.
- **The CNN is not clearly better than chance.** With the static threshold it is below it (percentile 11.1), and with the dynamic one 7.9% of random moves score as well or better.
- Ten events on five channels are few. One event more or less moves recall by 0.1.
