# Phase 6 results: five starter channels, static and dynamic threshold

Channels: A-4, P-1, T-1, C-1, D-14 (10 labelled events). Scored rows: W = 250 to the end of each test file.
Written by `python -m src.compare report`; every number comes from `phase6_starters_summary.csv`, `phase6_starters_per_channel.csv` and `phase6_sensor_check.csv`. The scores are the saved ones of Phases 4 and 5, and the static rows equal the Phase 5 table.

Chance test: the alarms of each row are slid along every channel by 1000 random offsets. "Row F1 by chance" is the mean row F1 of the moved alarms. "Chance percentile" is the percentage of moves that score below the real row F1: about 50 means no better than luck.

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Row F1 by chance | Chance percentile | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 8 | 125 | 2 | 0.060 | 0.800 | 0.112 | 0.074 | 0.750 | 0.833 | 1.557% | 0.078 | 0.012 | 0.021 | 0.024 | 46.7 | none |
| Isolation Forest | dynamic | 0 | 0 | 10 | n/a | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000% | n/a | 0.000 | 0.000 | 0.000 | n/a | none |
| PCA | static | 5 | 170 | 5 | 0.029 | 0.500 | 0.054 | 0.035 | 0.750 | 0.333 | 3.322% | 0.267 | 0.087 | 0.132 | 0.046 | 99.7 | none |
| PCA | dynamic | 3 | 7 | 7 | 0.300 | 0.300 | 0.300 | 0.300 | 0.500 | 0.167 | 5.687% | 0.288 | 0.161 | 0.206 | 0.055 | 99.5 | none |
| LSTM forecaster | static | 10 | 268 | 0 | 0.036 | 1.000 | 0.069 | 0.045 | 1.000 | 1.000 | 3.125% | 0.340 | 0.104 | 0.160 | 0.044 | 100.0 | none |
| LSTM forecaster | dynamic | 5 | 0 | 5 | 1.000 | 0.500 | 0.667 | 0.833 | 0.500 | 0.500 | 3.447% | 0.673 | 0.228 | 0.341 | 0.058 | 100.0 | none |
| LSTM forecaster | dynamic, no sensor check | 6 | 0 | 4 | 1.000 | 0.600 | 0.750 | 0.882 | 0.750 | 0.500 | 4.952% | 0.763 | 0.371 | 0.500 | 0.089 | 100.0 | none |
| 1D-CNN autoencoder | static | 9 | 290 | 1 | 0.030 | 0.900 | 0.058 | 0.037 | 1.000 | 0.833 | 17.052% | 0.101 | 0.169 | 0.126 | 0.194 | 11.1 | none |
| 1D-CNN autoencoder | dynamic | 3 | 2 | 7 | 0.600 | 0.300 | 0.400 | 0.500 | 0.250 | 0.333 | 3.960% | 0.305 | 0.119 | 0.171 | 0.063 | 92.1 | none |
| Random scores (20 seeds, mean ± std) | static | 7.2 ± 1.2 | 272.4 ± 37.6 | 2.8 ± 1.2 | 0.026 ± 0.005 | 0.720 ± 0.115 | 0.050 ± 0.009 | 0.032 ± 0.006 | 0.700 ± 0.131 | 0.733 ± 0.166 | 1.869% ± 0.408 | 0.107 ± 0.032 | 0.019 ± 0.007 | 0.033 ± 0.011 | 0.030 ± 0.006 | 60.1 ± 24.5 | none |
| Random scores (20 seeds, mean ± std) | dynamic | 0.0 ± 0.0 | 0.0 ± 0.0 | 10.0 ± 0.0 | n/a ± n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000% ± 0.000 | n/a ± n/a | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | n/a ± n/a | none |
| Last value (sanity) | static | 10 | 159 | 0 | 0.059 | 1.000 | 0.112 | 0.073 | 1.000 | 1.000 | 1.082% | 0.263 | 0.028 | 0.051 | 0.017 | 100.0 | none |
| Last value (sanity) | dynamic | 3 | 0 | 7 | 1.000 | 0.300 | 0.462 | 0.682 | 0.250 | 0.333 | 2.119% | 0.823 | 0.172 | 0.284 | 0.035 | 100.0 | none |
| Last value (sanity) | dynamic, no sensor check | 6 | 0 | 4 | 1.000 | 0.600 | 0.750 | 0.882 | 0.750 | 0.500 | 4.383% | 0.605 | 0.261 | 0.365 | 0.063 | 100.0 | none |
| NASA telemanom (published) | telemanom dynamic (published) | 7 | 3 | 3 | 0.700 | 0.700 | 0.700 | 0.700 | 0.750 | 0.667 | 6.568% | 0.653 | 0.422 | 0.513 | 0.092 | 100.0 | none |

"Dynamic" uses telemanom's sensor check for every score in sensor units: LSTM forecaster, 1D-CNN autoencoder, Last value (sanity). It ignores errors that are small compared with the sensor's own spread. Last value did not have it in the first version of this table. It was added after those results were seen, so the LSTM and last value are also shown without it.

Per channel, event TP/FP/FN and rows under alarm:

| Method | Threshold | A-4 | P-1 | T-1 | C-1 | D-14 |
|---|---|---|---|---|---|---|
| Isolation Forest | static | 0/37/1, 0.92% | 3/35/0, 1.18% | 1/13/1, 0.18% | 2/8/0, 2.98% | 2/32/0, 8.63% |
| Isolation Forest | dynamic | 0/0/1, 0.00% | 0/0/3, 0.00% | 0/0/2, 0.00% | 0/0/2, 0.00% | 0/0/2, 0.00% |
| PCA | static | 1/54/0, 1.71% | 1/56/2, 1.97% | 0/4/2, 0.51% | 1/16/1, 4.87% | 2/40/0, 21.89% |
| PCA | dynamic | 0/4/1, 7.09% | 1/3/2, 5.57% | 0/0/2, 0.00% | 1/0/1, 14.20% | 1/0/1, 14.27% |
| LSTM forecaster | static | 1/56/0, 1.57% | 3/139/0, 2.87% | 2/32/0, 0.67% | 2/13/0, 4.02% | 2/28/0, 17.01% |
| LSTM forecaster | dynamic | 1/0/0, 0.89% | 1/0/2, 2.54% | 1/0/1, 1.51% | 1/0/1, 12.31% | 1/0/1, 14.32% |
| LSTM forecaster | dynamic, no sensor check | 1/0/0, 0.89% | 1/0/2, 2.54% | 2/0/0, 6.70% | 1/0/1, 12.31% | 1/0/1, 14.32% |
| 1D-CNN autoencoder | static | 1/100/0, 3.33% | 2/54/1, 1.39% | 2/120/0, 41.45% | 2/11/0, 8.29% | 2/5/0, 38.23% |
| 1D-CNN autoencoder | dynamic | 1/0/0, 2.68% | 0/1/3, 0.85% | 1/0/1, 3.35% | 0/1/2, 12.07% | 1/0/1, 14.27% |
| 1D-CNN autoencoder | dynamic, no sensor check | 1/0/0, 2.68% | 0/1/3, 0.85% | 1/0/1, 3.35% | 0/1/2, 12.07% | 1/0/1, 14.27% |
| Last value (sanity) | static | 1/48/0, 1.14% | 3/80/0, 1.84% | 2/18/0, 0.57% | 2/13/0, 0.94% | 2/0/0, 0.17% |
| Last value (sanity) | dynamic | 1/0/0, 1.79% | 1/0/2, 2.77% | 0/0/2, 0.00% | 1/0/1, 12.02% | 0/0/2, 0.00% |
| Last value (sanity) | dynamic, no sensor check | 1/0/0, 1.79% | 1/0/2, 2.77% | 1/0/1, 0.84% | 1/0/1, 12.21% | 2/0/0, 24.38% |
| NASA telemanom (published) | telemanom dynamic (published) | 1/0/0, 3.54% | 3/1/0, 6.90% | 1/2/1, 6.70% | 1/0/1, 12.81% | 1/0/1, 9.64% |

## What pruning removes

A range survives only if its peak is at least 13% above the next one, measured relative to the peak itself. The last column is the largest gap between a window's highest alarm and its highest non-alarm score.

| Method | Windows with a range over the threshold | Still there after pruning | Largest peak step |
|---|---|---|---|
| Isolation Forest | 43 | 0 | 7.1% |
| PCA | 42 | 11 | 83.5% |
| LSTM forecaster | 39 | 8 | 81.1% |
| 1D-CNN autoencoder | 52 | 10 | 79.6% |
| Random scores (all 20 seeds together) | 1308 | 0 | 9.7% |
| Last value (sanity) | 29 | 4 | 52.0% |

## The remaining detector without the sensor check

`phase6_sensor_check.csv` holds all three detectors without it. Two of them are in the table above. The third one:

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Row F1 by chance | Chance percentile | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1D-CNN autoencoder | dynamic, no sensor check | 3 | 2 | 7 | 0.600 | 0.300 | 0.400 | 0.500 | 0.250 | 0.333 | 3.960% | 0.305 | 0.119 | 0.171 | 0.063 | 92.1 | none |

Figures: `figures/phase6_A-4.png`, `figures/phase6_T-1.png`.
