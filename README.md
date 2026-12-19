# AstraSentinel

Finding anomalies in NASA spacecraft telemetry without labels: four models, two thresholds, and a strict evaluation.

<!-- AUTO:headline -->

**The best of the four models, an LSTM forecaster with NASA's dynamic threshold, is below NASA's own published result:** it finds 66 of 104 labelled events with 8 false alarms (event F1 0.742 with 4.7% of rows under alarm, row F1 0.325), and NASA's finds 86 with 13 (event F1 0.847 with 5.4% of rows under alarm, row F1 0.349).

The LSTM is ahead of the simplest possible forecast, "the next value equals this one" (event F1 0.584 with 2.5% of rows under alarm, row F1 0.161). **But that forecast comes close when the threshold's sensor check, which ignores tiny errors, is switched off:** event F1 0.701 with 4.5% of rows under alarm, against the LSTM's 0.750 with 5.8% of rows under alarm (row F1 0.248 against 0.339).

<!-- /AUTO -->

[Data](#data) · [Method](#models-and-thresholds) · [Evaluation](#evaluation) · [Results](#results) · [Failure cases](#three-failure-cases) · [Limitations](#limitations) · [Reproduce](#reproduce) · [Dashboard](#dashboard)

<!--
The parts between AUTO markers are written by `python -m src.make_readme` from the files in results/.
Change their wording in src/make_readme.py. Edits made here are overwritten.
-->

## How it works

```mermaid
flowchart LR
    train["Training file<br/>of one channel"] --> fit["First part:<br/>fit"]
    train --> val["Last part:<br/>validation"]
    fit --> models["Four models<br/>Isolation Forest, PCA,<br/>LSTM, 1D-CNN"]
    models --> scores["Anomaly score<br/>per test row"]
    test["Test file<br/>of the same channel"] --> scores
    val --> static["Static threshold"]
    scores --> static
    scores --> dynamic["Dynamic threshold<br/>(NASA's telemanom)"]
    static --> alarms["Alarms"]
    dynamic --> alarms
    alarms --> eval["Event-level and<br/>row-level scores"]
    labels["Labels"] --> eval
```

Each model learns what normal telemetry looks like from a channel's training file. It then scores every row of the test file, and a threshold turns the scores into alarms. The labels are used in the last step only, never for training or for choosing a threshold. There is one exception to admit: a rule for short files was corrected after a labelled event drew attention to it ([details](#decisions-made-after-seeing-results)).

## Data

Telemetry of two NASA spacecraft, the SMAP satellite and the Mars rover Curiosity (MSL). NASA's Jet Propulsion Laboratory released it with the paper by [Hundman et al. (KDD 2018)](https://arxiv.org/abs/1802.04431) and the [telemanom](https://github.com/khundman/telemanom) code.

<!-- AUTO:data_counts -->

81 labelled channels (54 SMAP, 27 MSL) with 104 labelled events: 61 point and 43 contextual anomalies. 489,305 test rows are scored.

<!-- /AUTO -->

- Every channel has one training file and one test file. Column 0 is a sensor. The other columns are command flags, 0 or 1. The flags are inputs only, and anomalies are looked for in the sensor.
- Flags that never change in the training rows are left out, because a model can't learn what they mean.
- P-2 has two label rows that overlap. They are merged into one event.
- T-10 has data but no labels, so it is skipped.

**Known problem: the scaling leak.** NASA scaled each sensor before the release, and says that it used the minimum and maximum of the **test** file. So the data already holds a little knowledge about the test file, and nobody can undo that. A sensor scaled this way runs from -1 to 1 in the test file.

<!-- AUTO:other_scaling -->

**11 MSL channels do not fit:** D-15, F-4, F-5, F-8, M-1, M-2, M-3, M-4, M-5, M-6, T-8.

<!-- /AUTO -->

They must have been scaled in some other way. Nothing is rescaled or dropped here. Instead, the results are shown with and without these channels.

## Models and thresholds

One model per channel, and one setting for all channels. A few choices were made after results were known. They are [listed below](#decisions-made-after-seeing-results).

| Model | Sees | Score of a row |
|---|---|---|
| Isolation Forest | the row itself | scikit-learn's anomaly score |
| PCA | the row itself | squared error after keeping 95% of the variance |
| LSTM forecaster | the 250 rows before it | distance between forecast and sensor |
| 1D-CNN autoencoder | 250 rows, ending with it | error at the last row, after squeezing the window into 32 numbers |

- **Split.** Always by time: the first 80% of the training targets are for fitting, the last 20% for validation. The first score belongs to row 250, and all detectors are scored from that row on.
- **Two sanity checks** go through the same steps: random scores (20 seeds), and *last value*, the forecast "the next value equals this one".

**Two thresholds, each used on all models.** Otherwise the table would compare thresholds instead of models.

- **Static.** The 99th percentile of the validation scores. Alarms at most 10 rows apart are joined. That gap was chosen with random scores, before any model was run.
- **Dynamic.** A port of NASA's method from [telemanom](https://github.com/khundman/telemanom), with its settings. It smooths the scores, sets a threshold for each window of 2100 rows in steps of 70, adds 100 rows on each side of an alarm and drops weak alarms. Its sensor check, which ignores errors that are tiny compared with the sensor's own spread, is used for every score in sensor units: LSTM, CNN and last value.

<!-- AUTO:port_check -->

Fed with NASA's own predictions, the port returns all 82 published alarm lists exactly (87 found, 13 false alarms, 18 missed). The log inside NASA's data folder has other counts (84 found, 11 false alarms, 21 missed). They come from a pruning bug that telemanom fixed later (commit `bbcb775`). With that bug switched on, the port gives them too.

<!-- /AUTO -->

The code is in [src/model.py](src/model.py), [src/baselines.py](src/baselines.py) and [src/thresholding.py](src/thresholding.py). Every setting is in [config.yaml](config.yaml).

## Evaluation

- **Event level.** A labelled event is found if at least one alarm touches it. An alarm that touches no event is a false alarm. Counts are summed over all channels before F1 is computed.
- **Row level.** Every row counts once: is it labelled, and is it under alarm?
- **Rows under alarm** stands beside every event-level score.

<!-- AUTO:giant_alarm -->

**Why both levels are needed:** on channel D-5, the LSTM with the static threshold raises one alarm over the whole scored file. It touches the only event and is no false alarm, so event F1 is 1.00 with 100% of rows under alarm. Row F1 is 0.014.

<!-- /AUTO -->

- **No point adjustment.** Some papers count a whole event as found, row by row, once a single row of it is flagged. That makes even random scores look excellent ([Kim et al., AAAI 2022](https://arxiv.org/abs/2109.05257)). It is not used here, so these numbers can't be compared with papers that use it.
- **Chance percentile.** The same alarms are slid along the channels 1000 times, by random distances. The percentile says how many percent of those moves have a lower row F1. About 50 means luck.

The scoring code is in [src/evaluate.py](src/evaluate.py). It gives the same counts as NASA's own for every row of their published results.

## Results

![Event F1, rows under alarm and row F1 of every detector with both thresholds](docs/img/results_overview.png)

<!-- AUTO:findings -->

- **The LSTM loses to NASA's published result.** With the dynamic threshold: event F1 0.742 against 0.847, with 4.7% against 5.4% of rows under alarm, and row F1 0.325 against 0.349.
- **With the dynamic threshold, the LSTM beats last value:** event F1 0.742 against 0.584, with 4.7% against 2.5% of rows under alarm, and row F1 0.325 against 0.161. Without the sensor check it beats it as well, by less: event F1 0.750 against 0.701, with 5.8% against 4.5% of rows under alarm, and row F1 0.339 against 0.248.
- **With the static threshold, the LSTM has a mixed result against last value:** event F1 0.068 against 0.082, with 19.6% against 6.7% of rows under alarm, and row F1 0.437 against 0.223.
- **As a plain forecaster, the LSTM is often no better than last value.** Its validation error is lower on 37 of 81 channels and not lower on 24. On the other 20 the validation sensor never changes, so last value makes no error at all.
- **The CNN beats last value with the dynamic threshold:** event F1 0.627 against 0.584, with 5.7% against 2.5% of rows under alarm, and row F1 0.304 against 0.161. Without the sensor check it has a mixed result against it: event F1 0.617 against 0.701, with 6.9% against 4.5% of rows under alarm, and row F1 0.295 against 0.248.
- **Isolation Forest is hardly better than random.** With the static threshold its row F1 is 0.068. Random scores reach 0.054 ± 0.018.
- **The static threshold raises far too many alarms.** With it the LSTM finds 98 of 104 events, but with 2,677 false alarms and 19.6% of rows under alarm. It floods 11 channels: alarms cover more than half of the normal rows there.
- **Contextual anomalies are harder for all four models.** The LSTM with the dynamic threshold finds 69% of the point events and 56% of the contextual ones, with 4.7% of rows under alarm.
- **Leaving out the channels with another scaling changes no order.** By event F1, the four models keep their places with both thresholds.

<!-- /AUTO -->

"NASA telemanom (published)" is the list of alarms that NASA published from its own run, scored with the code of this repo. It has its own threshold, so its row is the same in both tables.

<!-- AUTO:nasa_row -->

NASA's file counts 87 events found, because it lists P-2 twice. Here P-2 is one event, so it is 86.

<!-- /AUTO -->

<!-- AUTO:results_all -->

### 81 channels: all labelled channels

104 events.

**Dynamic threshold**

| Detector | Rows under alarm | Events found | Missed | False alarms | Event F1 | Row F1 | Chance percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.180% | 3 | 101 | 1 | 0.056 | 0.009 | 100.0 |
| PCA | 9.730% | 56 | 48 | 147 | 0.365 | 0.260 | 100.0 |
| LSTM forecaster | 4.698% | 66 | 38 | 8 | 0.742 | 0.325 | 100.0 |
| LSTM forecaster, no sensor check | 5.848% | 75 | 29 | 21 | 0.750 | 0.339 | 100.0 |
| 1D-CNN autoencoder | 5.659% | 63 | 41 | 34 | 0.627 | 0.304 | 100.0 |
| NASA telemanom (published) | 5.381% | 86 | 18 | 13 | 0.847 | 0.349 | 100.0 |
| Last value (sanity) | 2.467% | 45 | 59 | 5 | 0.584 | 0.161 | 100.0 |
| Last value (sanity), no sensor check | 4.464% | 69 | 35 | 24 | 0.701 | 0.248 | 100.0 |
| Random scores, mean of 20 seeds ± std | 0.029 ± 0.028% | 0.1 ± 0.2 | 104.0 ± 0.2 | 0.7 ± 0.7 | 0.001 ± 0.004 | 0.000 ± 0.001 | n/a |

**Static threshold**

| Detector | Rows under alarm | Events found | Missed | False alarms | Event F1 | Row F1 | Chance percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 3.422% | 66 | 38 | 1846 | 0.065 | 0.068 | 95.7 |
| PCA | 15.907% | 74 | 30 | 1873 | 0.072 | 0.363 | 100.0 |
| LSTM forecaster | 19.591% | 98 | 6 | 2677 | 0.068 | 0.437 | 100.0 |
| 1D-CNN autoencoder | 23.369% | 95 | 9 | 2620 | 0.067 | 0.400 | 100.0 |
| NASA telemanom (published) | 5.381% | 86 | 18 | 13 | 0.847 | 0.349 | 100.0 |
| Last value (sanity) | 6.705% | 88 | 16 | 1947 | 0.082 | 0.223 | 100.0 |
| Random scores, mean of 20 seeds ± std | 2.413 ± 0.355% | 76.8 ± 2.6 | 27.2 ± 2.6 | 4620.8 ± 232.8 | 0.032 ± 0.002 | 0.054 ± 0.018 | 56.2 ± 31.9 |

<details>
<summary>Precision, recall by anomaly class, row-level scores and flooded channels</summary>

Dynamic threshold

| Detector | Rows under alarm | Precision | Recall | F0.5 | Recall, point | Recall, contextual | Row precision | Row recall | Flooded channels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.180% | 0.750 | 0.029 | 0.125 | 0.049 | 0.000 | 0.344 | 0.005 | none |
| PCA | 9.730% | 0.276 | 0.538 | 0.306 | 0.672 | 0.349 | 0.304 | 0.227 | none |
| LSTM forecaster | 4.698% | 0.892 | 0.635 | 0.825 | 0.689 | 0.558 | 0.612 | 0.221 | none |
| LSTM forecaster, no sensor check | 5.848% | 0.781 | 0.721 | 0.768 | 0.820 | 0.581 | 0.547 | 0.246 | none |
| 1D-CNN autoencoder | 5.659% | 0.649 | 0.606 | 0.640 | 0.656 | 0.535 | 0.501 | 0.218 | none |
| NASA telemanom (published) | 5.381% | 0.869 | 0.827 | 0.860 | 0.902 | 0.721 | 0.596 | 0.246 | none |
| Last value (sanity) | 2.467% | 0.900 | 0.433 | 0.740 | 0.508 | 0.326 | 0.506 | 0.096 | none |
| Last value (sanity), no sensor check | 4.464% | 0.742 | 0.663 | 0.725 | 0.803 | 0.465 | 0.486 | 0.166 | none |
| Random scores, mean of 20 seeds ± std | 0.029 ± 0.028% | n/a | 0.000 ± 0.002 | 0.002 ± 0.010 | 0.001 ± 0.004 | 0.000 ± 0.000 | n/a | 0.000 ± 0.000 | none |

Static threshold

| Detector | Rows under alarm | Precision | Recall | F0.5 | Recall, point | Recall, contextual | Row precision | Row recall | Flooded channels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 3.422% | 0.035 | 0.635 | 0.043 | 0.721 | 0.512 | 0.164 | 0.043 | P-14 |
| PCA | 15.907% | 0.038 | 0.712 | 0.047 | 0.869 | 0.488 | 0.331 | 0.404 | A-8, A-9, D-5, M-6, M-7, P-14, P-15, R-1 |
| LSTM forecaster | 19.591% | 0.035 | 0.942 | 0.044 | 1.000 | 0.860 | 0.364 | 0.547 | A-5, A-8, A-9, C-2, D-3, D-4, D-5, D-16, M-6, P-14, P-15 |
| 1D-CNN autoencoder | 23.369% | 0.035 | 0.913 | 0.043 | 0.967 | 0.837 | 0.312 | 0.559 | A-8, A-9, C-2, D-5, D-12, D-16, M-6, P-4, P-15, R-1 |
| NASA telemanom (published) | 5.381% | 0.869 | 0.827 | 0.860 | 0.902 | 0.721 | 0.596 | 0.246 | none |
| Last value (sanity) | 6.705% | 0.043 | 0.846 | 0.053 | 0.934 | 0.721 | 0.328 | 0.169 | A-5, A-9, C-2, D-16, P-14 |
| Random scores, mean of 20 seeds ± std | 2.413 ± 0.355% | 0.016 ± 0.001 | 0.738 ± 0.025 | 0.020 ± 0.001 | 0.718 ± 0.037 | 0.766 ± 0.048 | 0.170 ± 0.037 | 0.032 ± 0.011 | D-12 (in 4 of 20 runs) |

</details>

<!-- /AUTO -->

<!-- AUTO:results_without_other_scaling -->

### 70 channels: without the channels that were scaled in another way

92 events.

**Dynamic threshold**

| Detector | Rows under alarm | Events found | Missed | False alarms | Event F1 | Row F1 | Chance percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.174% | 2 | 90 | 1 | 0.042 | 0.008 | 99.3 |
| PCA | 9.243% | 48 | 44 | 139 | 0.344 | 0.242 | 100.0 |
| LSTM forecaster | 4.615% | 61 | 31 | 7 | 0.762 | 0.333 | 100.0 |
| LSTM forecaster, no sensor check | 5.793% | 70 | 22 | 19 | 0.773 | 0.348 | 100.0 |
| 1D-CNN autoencoder | 5.403% | 57 | 35 | 30 | 0.637 | 0.311 | 100.0 |
| NASA telemanom (published) | 5.087% | 76 | 16 | 13 | 0.840 | 0.343 | 100.0 |
| Last value (sanity) | 2.275% | 40 | 52 | 4 | 0.588 | 0.163 | 100.0 |
| Last value (sanity), no sensor check | 4.363% | 64 | 28 | 23 | 0.715 | 0.255 | 100.0 |
| Random scores, mean of 20 seeds ± std | 0.030 ± 0.030% | 0.1 ± 0.2 | 92.0 ± 0.2 | 0.7 ± 0.7 | 0.001 ± 0.005 | 0.000 ± 0.001 | n/a |

**Static threshold**

| Detector | Rows under alarm | Events found | Missed | False alarms | Event F1 | Row F1 | Chance percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 3.276% | 55 | 37 | 1662 | 0.061 | 0.065 | 90.6 |
| PCA | 16.202% | 62 | 30 | 1650 | 0.069 | 0.378 | 100.0 |
| LSTM forecaster | 20.202% | 86 | 6 | 2515 | 0.064 | 0.450 | 100.0 |
| 1D-CNN autoencoder | 23.705% | 83 | 9 | 2502 | 0.062 | 0.409 | 100.0 |
| NASA telemanom (published) | 5.087% | 76 | 16 | 13 | 0.840 | 0.343 | 100.0 |
| Last value (sanity) | 6.858% | 76 | 16 | 1800 | 0.077 | 0.228 | 100.0 |
| Random scores, mean of 20 seeds ± std | 2.440 ± 0.371% | 66.8 ± 2.2 | 25.2 ± 2.2 | 4420.2 ± 239.5 | 0.029 ± 0.002 | 0.056 ± 0.019 | 56.4 ± 31.0 |

<details>
<summary>Precision, recall by anomaly class, row-level scores and flooded channels</summary>

Dynamic threshold

| Detector | Rows under alarm | Precision | Recall | F0.5 | Recall, point | Recall, contextual | Row precision | Row recall | Flooded channels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 0.174% | 0.667 | 0.022 | 0.096 | 0.035 | 0.000 | 0.287 | 0.004 | none |
| PCA | 9.243% | 0.257 | 0.522 | 0.286 | 0.702 | 0.229 | 0.287 | 0.209 | none |
| LSTM forecaster | 4.615% | 0.897 | 0.663 | 0.838 | 0.702 | 0.600 | 0.623 | 0.227 | none |
| LSTM forecaster, no sensor check | 5.793% | 0.787 | 0.761 | 0.781 | 0.842 | 0.629 | 0.555 | 0.254 | none |
| 1D-CNN autoencoder | 5.403% | 0.655 | 0.620 | 0.648 | 0.667 | 0.543 | 0.521 | 0.222 | none |
| NASA telemanom (published) | 5.087% | 0.854 | 0.826 | 0.848 | 0.895 | 0.714 | 0.599 | 0.241 | none |
| Last value (sanity) | 2.275% | 0.909 | 0.435 | 0.746 | 0.509 | 0.314 | 0.536 | 0.096 | none |
| Last value (sanity), no sensor check | 4.363% | 0.736 | 0.696 | 0.727 | 0.825 | 0.486 | 0.499 | 0.172 | none |
| Random scores, mean of 20 seeds ± std | 0.030 ± 0.030% | n/a | 0.001 ± 0.002 | 0.003 ± 0.012 | 0.001 ± 0.004 | 0.000 ± 0.000 | n/a | 0.000 ± 0.000 | none |

Static threshold

| Detector | Rows under alarm | Precision | Recall | F0.5 | Recall, point | Recall, contextual | Row precision | Row recall | Flooded channels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 3.276% | 0.032 | 0.598 | 0.040 | 0.702 | 0.429 | 0.158 | 0.041 | P-14 |
| PCA | 16.202% | 0.036 | 0.674 | 0.045 | 0.860 | 0.371 | 0.336 | 0.430 | A-8, A-9, D-5, M-7, P-14, P-15, R-1 |
| LSTM forecaster | 20.202% | 0.033 | 0.935 | 0.041 | 1.000 | 0.829 | 0.366 | 0.583 | A-5, A-8, A-9, C-2, D-3, D-4, D-5, D-16, P-14, P-15 |
| 1D-CNN autoencoder | 23.705% | 0.032 | 0.902 | 0.040 | 0.965 | 0.800 | 0.313 | 0.587 | A-8, A-9, C-2, D-5, D-12, D-16, P-4, P-15, R-1 |
| NASA telemanom (published) | 5.087% | 0.854 | 0.826 | 0.848 | 0.895 | 0.714 | 0.599 | 0.241 | none |
| Last value (sanity) | 6.858% | 0.041 | 0.826 | 0.050 | 0.930 | 0.657 | 0.324 | 0.175 | A-5, A-9, C-2, D-16, P-14 |
| Random scores, mean of 20 seeds ± std | 2.440 ± 0.371% | 0.015 ± 0.001 | 0.726 ± 0.024 | 0.019 ± 0.001 | 0.715 ± 0.036 | 0.743 ± 0.054 | 0.170 ± 0.039 | 0.034 ± 0.012 | D-12 (in 4 of 20 runs) |

</details>

<!-- /AUTO -->

The same numbers are in [results/phase7_summary.csv](results/phase7_summary.csv), and per channel in [results/phase7_per_channel.csv](results/phase7_per_channel.csv).

### One channel, two thresholds

![The sensor and the LSTM's scores on channel A-4, with the static and the dynamic threshold](docs/img/thresholds_A-4.png)

<!-- AUTO:example_caption -->

*Channel A-4, the same LSTM scores with both thresholds. Both find the event. The static threshold raises 41 false alarms on the way, the dynamic one none. Where the smoothed score touches the line without an alarm, the peak was too weak and was dropped. This channel went well. The next section shows three that did not.*

<!-- /AUTO -->

## Three failure cases

All three are failures of the LSTM. They were picked by a rule and not because they are easy to explain: the longest missed event, the longest false alarm, and the channel with the most normal rows under alarm.

![The sensor, the LSTM's score and the alarms on the three channels](docs/img/failure_cases.png)

<!-- AUTO:failures -->

1. **Missed event: A-9, rows 4569 to 8433.** In training the sensor is always close to -1 or 1. In the test file it drifts slowly between them, which the model has never seen, so its error is high from the start. During the event the sensor sinks towards -1, a level it knows, and the mean error falls from 0.171 to 0.114. To the model, the event looks more normal than the rows before it. NASA's published result misses it too.
2. **False alarm: E-13, rows 1315 to 1683.** This sensor jumps up and down, and the LSTM gets the moment of a jump wrong. Its mean error is 0.366 on jumps and 0.051 on flat rows. Together these errors lift the smoothed error to 0.150, over the threshold of 0.125. Without the errors at the jumps, the alarm is gone. 2 of the 3 real events here peak lower, so a lower limit would not separate them from this alarm.
3. **Flood: D-5, every normal row under the static threshold.** The training sensor stays between 0.999 and 1. The test sensor sits near -1. The model has learned one level, so it is wrong by about 1.65 on normal rows, while the limit is 0.010.

<!-- /AUTO -->

The first and the third have the same cause: the test sensor runs at levels that training never showed. More detail is in [docs/phase_7.md](docs/phase_7.md#three-failure-cases).

## Limitations

- **The scaling leak** described [above](#data) can't be undone.
- **The design was checked on five starter channels only:** A-4, P-1, T-1, C-1 and D-14. They are part of the results.
- **The benchmark itself is disputed.** [Wu and Keogh](https://arxiv.org/abs/2009.13807) argue that most series in the popular benchmarks, NASA's included, have flaws such as trivial anomalies or wrong labels. That a rule as simple as last value does well here fits this.
- **NASA's numbers come from its own run.** It used another model setup and other training runs, so the gap to it has more than one cause.
- **The baselines see one row at a time.** They can't notice a frozen sensor. Isolation Forest can't split on a constant column, so it does not see the sensor at all where that never changes in training.

<!-- AUTO:constant_sensor -->

In 16 channels the training sensor never changes: A-1, B-1, C-2, D-2, D-7, D-8, D-9, D-12, D-13, D-14, G-2, M-6, P-4, R-1, S-2, T-5.

<!-- /AUTO -->

<!-- AUTO:limits -->

- **One seed per model.** Each model was trained once per channel, so small gaps in the tables prove little. On the five starter channels there are two runs, laptop and Kaggle. With the dynamic threshold the LSTM finds 5 of 10 events in both, with 3.4% and 3.0% of rows under alarm, but row F1 is 0.341 in one and 0.279 in the other.
- **The GPU results are not bit-reproducible.** The laptop trains on its CPU, with another PyTorch version (2.11.0 on Kaggle, 2.15.0 on the laptop). Between it and Kaggle, the LSTM's test scores moved by 5.6% to 53.8% on average per starter channel, and the CNN's by up to 12.9%. Two complete GPU runs were never compared. Scoring is stable: 10 finished Kaggle models, scored again on the CPU, differ by at most 4.8e-06, and none of their 645 alarms changed.
- **The dynamic threshold is late.** It decides in batches, so an alarm is known up to 69 rows after its row, and up to 1,849 rows after it in the first window. 7.4% of the scored rows can never raise an alarm: the start of most files, and a few rows before the last batch. A live monitor would not see these results at that moment.
- **Telemanom's exception for one channel is left out.** Its code skips one smoothing step for C-2 by name, because the anomaly there comes early. That uses a label. Without the exception, that event can never be found. On NASA's own predictions this costs one event (86 found instead of 87).

<!-- /AUTO -->

## Decisions made after seeing results

These choices were not blind, so here they are with their reasons.

| Decision | Reason |
|---|---|
| The CNN was redesigned. | The first version never read the row that it was supposed to score. It had the better event F1 on the starter channels, and was replaced anyway. |
| The epoch limit went from 35 to 100. | Several validation losses were still falling at epoch 35. |
| Last value got the sensor check too. | Its scores are in sensor units, like those of the LSTM and the CNN. |
| The LSTM and last value are also shown without the check. | The check costs last value more than the LSTM, so showing only the checked rows would favour our own model. |
| Short files follow telemanom's own row count, not ours. | Otherwise C-2 got another rule than in telemanom. This came up because one of its events lay in the skipped rows, so a label played a part. No number on the starter channels changed. |
| The rule for picking the failure cases was written. | The results table was already known by then. |

<!-- AUTO:sensor_check_effect -->

The check for last value helps the LSTM. On the five starter channels, last value fell from event F1 0.750 with 4.4% of rows under alarm to 0.462 with 2.1% of rows under alarm. That moved it from ahead of the LSTM (0.667 with 3.4% of rows under alarm) to behind it. This is why the tables show both without the check too.

<!-- /AUTO -->

The details are in [docs/phase_5.md](docs/phase_5.md) and [docs/phase_6.md](docs/phase_6.md).

## Reproduce

The commands are for Windows PowerShell and Python 3.11.

**1. Install**

```powershell
git clone https://github.com/harshtuned/AstraSentinel.git
cd AstraSentinel
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Get the data.** It is not in this repo. Download the [NASA Anomaly Detection Dataset SMAP & MSL](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) from Kaggle and put its folders `train` and `test` into `data/`. NASA's own run, the folder `2018-05-19_15.00.10` of the data that [telemanom](https://github.com/khundman/telemanom) links to, goes there too. It is needed only to check the port of the threshold. The labels are already here, in [labeled_anomalies.csv](labeled_anomalies.csv).

**3. Run the tests.** They need the data. A few of them compare with scores that are too large for this repo, so a fresh clone skips those.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**4. Score the baselines (laptop)**

```powershell
.\.venv\Scripts\python.exe -m src.full_run baselines
```

**5. Train the LSTM and the CNN (Kaggle).** Open [notebooks/02_kaggle_full_run.ipynb](notebooks/02_kaggle_full_run.ipynb) on Kaggle, choose a T4 GPU, switch the internet on, add the dataset above and run *Save & Run All*. It runs one fixed commit, and stops if its data, code or settings differ from [the plan](results/phase7_training_plan.csv). Then download `full_run.zip` into the repo folder.

<!-- AUTO:gpu_run -->

The run behind the tables trained 162 models. Training alone took 0.25 hours on a Tesla T4, with PyTorch 2.11.0 and commit `f4de7e6`.

<!-- /AUTO -->

**6. Build the tables, the dashboard files and this README (laptop)**

```powershell
Expand-Archive full_run.zip -DestinationPath results -Force
.\.venv\Scripts\python.exe -m src.full_run report
.\.venv\Scripts\python.exe -m scripts.failure_cases
.\.venv\Scripts\python.exe -m src.export_replay
.\.venv\Scripts\python.exe -m scripts.readme_plots
.\.venv\Scripts\python.exe -m src.make_readme
```

A new training run gives slightly other numbers (see [Limitations](#limitations)). What each part does and why is in [docs/](docs), one page per step.

## Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

It works in a fresh clone, without the data and without training. It shows the results tables, the failure cases, and a replay of eight channels row by row. In the replay, an alarm appears only at the row where it is really known.

<!-- AUTO:dashboard_gif -->

*GIF not recorded yet.*

<!-- /AUTO -->

## Credits and licences

- **Data, labels, the dynamic threshold and the reference run:** NASA JPL's [telemanom](https://github.com/khundman/telemanom). Copyright (c) 2018, California Institute of Technology ("Caltech"). U.S. Government sponsorship acknowledged. Its licence text stands next to the ported code in [src/thresholding.py](src/thresholding.py) and next to the copied results file in [tests/fixtures](tests/fixtures/telemanom_LICENSE.txt).
- **Papers:** Hundman et al., [Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding](https://arxiv.org/abs/1802.04431), KDD 2018. Kim et al., [Towards a Rigorous Evaluation of Time-series Anomaly Detection](https://arxiv.org/abs/2109.05257), AAAI 2022.
- **This repo's own code:** [BSD-3-Clause](LICENSE), Copyright (c) 2026, HARSH GAUTAM. The ported threshold code and the copied results file stay under Caltech's notice and licence.

This project is not affiliated with NASA, JPL or Caltech, and not endorsed by them.
