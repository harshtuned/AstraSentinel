# Phase 5 results: five starter channels, static threshold

Channels: A-4, P-1, T-1, C-1, D-14 (10 labelled events). Scored rows: W = 250 to the end of each test file.
Written by `python -m src.train report`; every number comes from `phase5_starters_summary.csv`, `phase5_starters_per_channel.csv`, `phase5_lstm_vs_last_value.csv` and `phase5_training_summary.csv`. Isolation Forest and PCA use their saved Phase 4 scores (not refitted) and match the Phase 4 table; the random-detector rows are copied from it.

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 8 | 125 | 2 | 0.060 | 0.800 | 0.112 | 0.074 | 0.750 | 0.833 | 1.557% | 0.078 | 0.012 | 0.021 | none |
| PCA | static | 5 | 170 | 5 | 0.029 | 0.500 | 0.054 | 0.035 | 0.750 | 0.333 | 3.322% | 0.267 | 0.087 | 0.132 | none |
| LSTM forecaster | static | 10 | 268 | 0 | 0.036 | 1.000 | 0.069 | 0.045 | 1.000 | 1.000 | 3.125% | 0.340 | 0.104 | 0.160 | none |
| 1D-CNN autoencoder | static | 9 | 290 | 1 | 0.030 | 0.900 | 0.058 | 0.037 | 1.000 | 0.833 | 17.052% | 0.101 | 0.169 | 0.126 | none |
| Random scores (20 seeds, mean ± std) | static | 7.2 ± 1.2 | 272.4 ± 37.6 | 2.8 ± 1.2 | 0.026 ± 0.005 | 0.720 ± 0.115 | 0.050 ± 0.009 | 0.032 ± 0.006 | 0.700 ± 0.131 | 0.733 ± 0.166 | 1.869% ± 0.408 | 0.107 ± 0.032 | 0.019 ± 0.007 | 0.033 ± 0.011 | none |
| Last value (sanity) | static | 10 | 159 | 0 | 0.059 | 1.000 | 0.112 | 0.073 | 1.000 | 1.000 | 1.082% | 0.263 | 0.028 | 0.051 | none |
| NASA telemanom (published) | telemanom dynamic (published) | 7 | 3 | 3 | 0.700 | 0.700 | 0.700 | 0.700 | 0.750 | 0.667 | 6.568% | 0.653 | 0.422 | 0.513 | none |

Per channel, event TP/FP/FN and rows under alarm:

| Method | A-4 | P-1 | T-1 | C-1 | D-14 |
|---|---|---|---|---|---|
| Isolation Forest | 0/37/1, 0.92% | 3/35/0, 1.18% | 1/13/1, 0.18% | 2/8/0, 2.98% | 2/32/0, 8.63% |
| PCA | 1/54/0, 1.71% | 1/56/2, 1.97% | 0/4/2, 0.51% | 1/16/1, 4.87% | 2/40/0, 21.89% |
| LSTM forecaster | 1/56/0, 1.57% | 3/139/0, 2.87% | 2/32/0, 0.67% | 2/13/0, 4.02% | 2/28/0, 17.01% |
| 1D-CNN autoencoder | 1/100/0, 3.33% | 2/54/1, 1.39% | 2/120/0, 41.45% | 2/11/0, 8.29% | 2/5/0, 38.23% |
| Last value (sanity) | 1/48/0, 1.14% | 3/80/0, 1.84% | 2/18/0, 0.57% | 2/13/0, 0.94% | 2/0/0, 0.17% |
| NASA telemanom (published) | 1/0/0, 3.54% | 3/1/0, 6.90% | 1/2/1, 6.70% | 1/0/1, 12.81% | 1/0/1, 9.64% |

## LSTM against the last-value forecast (validation rows of the training file)

| Channel | Sensor constant in training | Validation rows | LSTM val MSE | Last-value val MSE | LSTM / last value | LSTM beats last value? | CNN val MSE (last position) | CNN beats last value? |
|---|---|---|---|---|---|---|---|---|
| A-4 | no | 2202-2689 | 0.0164 | 0.0304 | 0.54 | yes | 0.0136 | yes |
| P-1 | no | 2347-2871 | 0.0254 | 0.0474 | 0.54 | yes | 0.0521 | **no** |
| T-1 | no | 2350-2874 | 0.00166 | 0.00698 | 0.24 | yes | 0.000653 | yes |
| C-1 | no | 1776-2157 | 0.000928 | 0.00594 | 0.16 | yes | 0.0212 | **no** |
| D-14 | yes | 2990-3674 | 6.1e-06 | 0 | n/a (last value is exact) | **no** | 9.01e-05 | **no** |

The LSTM and the last-value rule both forecast row t without seeing it. The CNN's window includes row t, so its column is a reconstruction error and not a forecast error.

## Training

| Model | Channel | F | Parameters | Train / val windows | Best epoch | Epochs run | Best val MSE | Seconds |
|---|---|---|---|---|---|---|---|---|
| lstm | A-4 | 18 | 83921 | 1952 / 488 | 15 | 19 | 0.0164 | 85.9 |
| lstm | P-1 | 16 | 83281 | 2097 / 525 | 54 | 54 | 0.0254 | 348.3 |
| lstm | T-1 | 3 | 79121 | 2100 / 525 | 38 | 44 | 0.00166 | 223.7 |
| lstm | C-1 | 15 | 82961 | 1526 / 382 | 49 | 51 | 0.000928 | 213.5 |
| lstm | D-14 | 18 | 83921 | 2740 / 685 | 9 | 12 | 6.1e-06 | 77.8 |
| cnn | A-4 | 18 | 21105 | 1952 / 488 | 36 | 37 | 0.0136 | 15.3 |
| cnn | P-1 | 16 | 20785 | 2097 / 525 | 29 | 39 | 0.0521 | 14.7 |
| cnn | T-1 | 3 | 18705 | 2100 / 525 | 46 | 51 | 0.000653 | 15.0 |
| cnn | C-1 | 15 | 20625 | 1526 / 382 | 32 | 42 | 0.0212 | 9.2 |
| cnn | D-14 | 18 | 21105 | 2740 / 685 | 17 | 18 | 9.01e-05 | 7.2 |

Figures: `figures/phase5_loss_curves.png`, `figures/phase5_A-4_lstm.png`, `figures/phase5_A-4_cnn.png`.
