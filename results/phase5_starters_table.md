# Phase 5 results: five starter channels, static threshold

Channels: A-4, P-1, T-1, C-1, D-14 (10 labelled events). Scored rows: W = 250 to the end of each test file.
Written by `python -m src.train report`; every number comes from `phase5_starters_summary.csv`, `phase5_starters_per_channel.csv`, `phase5_lstm_vs_last_value.csv` and `phase5_training_summary.csv`. Isolation Forest and PCA use their saved Phase 4 scores (not refitted) and match the Phase 4 table; the random-detector rows are copied from it.

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 8 | 125 | 2 | 0.060 | 0.800 | 0.112 | 0.074 | 0.750 | 0.833 | 1.557% | 0.078 | 0.012 | 0.021 | none |
| PCA | static | 5 | 170 | 5 | 0.029 | 0.500 | 0.054 | 0.035 | 0.750 | 0.333 | 3.322% | 0.267 | 0.087 | 0.132 | none |
| LSTM forecaster | static | 9 | 222 | 1 | 0.039 | 0.900 | 0.075 | 0.048 | 1.000 | 0.833 | 2.972% | 0.348 | 0.102 | 0.157 | none |
| 1D-CNN autoencoder | static | 8 | 119 | 2 | 0.063 | 0.800 | 0.117 | 0.077 | 1.000 | 0.667 | 2.348% | 0.396 | 0.091 | 0.149 | none |
| Random scores (20 seeds, mean ± std) | static | 7.2 ± 1.2 | 272.4 ± 37.6 | 2.8 ± 1.2 | 0.026 ± 0.005 | 0.720 ± 0.115 | 0.050 ± 0.009 | 0.032 ± 0.006 | 0.700 ± 0.131 | 0.733 ± 0.166 | 1.869% ± 0.408 | 0.107 ± 0.032 | 0.019 ± 0.007 | 0.033 ± 0.011 | none |
| Last value (sanity) | static | 10 | 159 | 0 | 0.059 | 1.000 | 0.112 | 0.073 | 1.000 | 1.000 | 1.082% | 0.263 | 0.028 | 0.051 | none |
| NASA telemanom (published) | telemanom dynamic (published) | 7 | 3 | 3 | 0.700 | 0.700 | 0.700 | 0.700 | 0.750 | 0.667 | 6.568% | 0.653 | 0.422 | 0.513 | none |

Per channel, event TP/FP/FN and rows under alarm:

| Method | A-4 | P-1 | T-1 | C-1 | D-14 |
|---|---|---|---|---|---|
| Isolation Forest | 0/37/1, 0.92% | 3/35/0, 1.18% | 1/13/1, 0.18% | 2/8/0, 2.98% | 2/32/0, 8.63% |
| PCA | 1/54/0, 1.71% | 1/56/2, 1.97% | 0/4/2, 0.51% | 1/16/1, 4.87% | 2/40/0, 21.89% |
| LSTM forecaster | 1/56/0, 1.57% | 3/111/0, 2.41% | 2/14/0, 0.43% | 1/13/1, 4.72% | 2/28/0, 17.01% |
| 1D-CNN autoencoder | 1/47/0, 1.12% | 2/28/1, 0.97% | 2/0/0, 0.33% | 1/6/1, 1.69% | 2/38/0, 18.82% |
| Last value (sanity) | 1/48/0, 1.14% | 3/80/0, 1.84% | 2/18/0, 0.57% | 2/13/0, 0.94% | 2/0/0, 0.17% |
| NASA telemanom (published) | 1/0/0, 3.54% | 3/1/0, 6.90% | 1/2/1, 6.70% | 1/0/1, 12.81% | 1/0/1, 9.64% |

## LSTM against the last-value forecast (validation rows of the training file)

| Channel | Sensor constant in training | Validation rows | LSTM val MSE | Last-value val MSE | LSTM / last value | LSTM beats last value? | CNN val MSE (last position) | CNN beats last value? |
|---|---|---|---|---|---|---|---|---|
| A-4 | no | 2202-2689 | 0.0164 | 0.0304 | 0.54 | yes | 0.0312 | **no** |
| P-1 | no | 2347-2871 | 0.0268 | 0.0474 | 0.57 | yes | 0.155 | **no** |
| T-1 | no | 2350-2874 | 0.00176 | 0.00698 | 0.25 | yes | 0.0359 | **no** |
| C-1 | no | 1776-2157 | 0.00155 | 0.00594 | 0.26 | yes | 0.0343 | **no** |
| D-14 | yes | 2990-3674 | 6.1e-06 | 0 | n/a (last value is exact) | **no** | 2.74e-05 | **no** |

## Training

| Model | Channel | F | Parameters | Train / val windows | Best epoch | Epochs run | Best val MSE | Seconds |
|---|---|---|---|---|---|---|---|---|
| lstm | A-4 | 18 | 83921 | 1952 / 488 | 15 | 19 | 0.0164 | 89.8 |
| lstm | P-1 | 16 | 83281 | 2097 / 525 | 34 | 35 | 0.0268 | 210.2 |
| lstm | T-1 | 3 | 79121 | 2100 / 525 | 34 | 35 | 0.00176 | 212.0 |
| lstm | C-1 | 15 | 82961 | 1526 / 382 | 33 | 35 | 0.00155 | 160.1 |
| lstm | D-14 | 18 | 83921 | 2740 / 685 | 9 | 12 | 6.1e-06 | 86.4 |
| cnn | A-4 | 18 | 9865 | 1952 / 488 | 35 | 35 | 0.0312 | 18.6 |
| cnn | P-1 | 16 | 9417 | 2097 / 525 | 35 | 35 | 0.155 | 31.0 |
| cnn | T-1 | 3 | 6505 | 2100 / 525 | 34 | 35 | 0.0359 | 11.0 |
| cnn | C-1 | 15 | 9193 | 1526 / 382 | 35 | 35 | 0.0343 | 8.0 |
| cnn | D-14 | 18 | 9865 | 2740 / 685 | 24 | 24 | 2.74e-05 | 10.4 |

Figures: `figures/phase5_loss_curves.png`, `figures/phase5_A-4_lstm.png`, `figures/phase5_A-4_cnn.png`.
