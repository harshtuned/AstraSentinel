# Phase 7 results: every labelled channel, static and dynamic threshold

Scored rows: W = 250 to the end of each test file. Written by `python -m src.full_run report`; every number comes from `phase7_summary.csv`, `phase7_per_channel.csv`, `phase7_training_summary.csv`, `phase7_lstm_vs_last_value.csv`, `phase7_starters_twice.csv` and `phase7_starter_scores_match.csv`. The per-channel file leaves out the random detector, whose 20 seeds are summed up in the table. No point adjustment. The columns are explained in `phase6_starters_table.md`.

## All labelled channels

81 channels, 104 events (61 point, 43 contextual).

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Row F1 by chance | Chance percentile | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 66 | 1846 | 38 | 0.035 | 0.635 | 0.065 | 0.043 | 0.721 | 0.512 | 3.422% | 0.164 | 0.043 | 0.068 | 0.047 | 95.7 | P-14 |
| Isolation Forest | dynamic | 3 | 1 | 101 | 0.750 | 0.029 | 0.056 | 0.125 | 0.049 | 0.000 | 0.180% | 0.344 | 0.005 | 0.009 | 0.001 | 100.0 | none |
| PCA | static | 74 | 1873 | 30 | 0.038 | 0.712 | 0.072 | 0.047 | 0.869 | 0.488 | 15.907% | 0.331 | 0.404 | 0.363 | 0.216 | 100.0 | D-5 R-1 A-8 A-9 M-6 P-15 P-14 M-7 |
| PCA | dynamic | 56 | 147 | 48 | 0.276 | 0.538 | 0.365 | 0.306 | 0.672 | 0.349 | 9.730% | 0.304 | 0.227 | 0.260 | 0.143 | 100.0 | none |
| LSTM forecaster | static | 98 | 2677 | 6 | 0.035 | 0.942 | 0.068 | 0.044 | 1.000 | 0.860 | 19.591% | 0.364 | 0.547 | 0.437 | 0.267 | 100.0 | D-3 D-4 D-5 A-5 A-8 A-9 M-6 P-15 C-2 P-14 D-16 |
| LSTM forecaster | dynamic | 66 | 8 | 38 | 0.892 | 0.635 | 0.742 | 0.825 | 0.689 | 0.558 | 4.698% | 0.612 | 0.221 | 0.325 | 0.086 | 100.0 | none |
| LSTM forecaster | dynamic, no sensor check | 75 | 21 | 29 | 0.781 | 0.721 | 0.750 | 0.768 | 0.820 | 0.581 | 5.848% | 0.547 | 0.246 | 0.339 | 0.090 | 100.0 | none |
| 1D-CNN autoencoder | static | 95 | 2620 | 9 | 0.035 | 0.913 | 0.067 | 0.043 | 0.967 | 0.837 | 23.369% | 0.312 | 0.559 | 0.400 | 0.244 | 100.0 | D-5 P-4 D-12 R-1 A-8 A-9 M-6 P-15 C-2 D-16 |
| 1D-CNN autoencoder | dynamic | 63 | 34 | 41 | 0.649 | 0.606 | 0.627 | 0.640 | 0.656 | 0.535 | 5.659% | 0.501 | 0.218 | 0.304 | 0.090 | 100.0 | none |
| Random scores (20 seeds, mean ± std) | static | 76.8 ± 2.6 | 4620.8 ± 232.8 | 27.2 ± 2.6 | 0.016 ± 0.001 | 0.738 ± 0.025 | 0.032 ± 0.002 | 0.020 ± 0.001 | 0.718 ± 0.037 | 0.766 ± 0.048 | 2.413% ± 0.355 | 0.170 ± 0.037 | 0.032 ± 0.011 | 0.054 ± 0.018 | 0.054 ± 0.017 | 56.2 ± 31.9 | D-12 4/20 |
| Random scores (20 seeds, mean ± std) | dynamic | 0.1 ± 0.2 | 0.7 ± 0.7 | 104.0 ± 0.2 | n/a ± n/a | 0.000 ± 0.002 | 0.001 ± 0.004 | 0.002 ± 0.010 | 0.001 ± 0.004 | 0.000 ± 0.000 | 0.029% ± 0.028 | n/a ± n/a | 0.000 ± 0.000 | 0.000 ± 0.001 | 0.001 ± 0.002 | n/a ± n/a | none |
| Last value (sanity) | static | 88 | 1947 | 16 | 0.043 | 0.846 | 0.082 | 0.053 | 0.934 | 0.721 | 6.705% | 0.328 | 0.169 | 0.223 | 0.152 | 100.0 | A-5 A-9 C-2 P-14 D-16 |
| Last value (sanity) | dynamic | 45 | 5 | 59 | 0.900 | 0.433 | 0.584 | 0.740 | 0.508 | 0.326 | 2.467% | 0.506 | 0.096 | 0.161 | 0.031 | 100.0 | none |
| Last value (sanity) | dynamic, no sensor check | 69 | 24 | 35 | 0.742 | 0.663 | 0.701 | 0.725 | 0.803 | 0.465 | 4.464% | 0.486 | 0.166 | 0.248 | 0.075 | 100.0 | none |
| NASA telemanom (published) | telemanom dynamic (published) | 86 | 13 | 18 | 0.869 | 0.827 | 0.847 | 0.860 | 0.902 | 0.721 | 5.381% | 0.596 | 0.246 | 0.349 | 0.078 | 100.0 | none |

## Without the channels whose test sensor does not span [-1, 1]

70 channels, 92 events (57 point, 35 contextual).

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Row F1 by chance | Chance percentile | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 55 | 1662 | 37 | 0.032 | 0.598 | 0.061 | 0.040 | 0.702 | 0.429 | 3.276% | 0.158 | 0.041 | 0.065 | 0.044 | 90.6 | P-14 |
| Isolation Forest | dynamic | 2 | 1 | 90 | 0.667 | 0.022 | 0.042 | 0.096 | 0.035 | 0.000 | 0.174% | 0.287 | 0.004 | 0.008 | 0.001 | 99.3 | none |
| PCA | static | 62 | 1650 | 30 | 0.036 | 0.674 | 0.069 | 0.045 | 0.860 | 0.371 | 16.202% | 0.336 | 0.430 | 0.378 | 0.224 | 100.0 | D-5 R-1 A-8 A-9 P-15 P-14 M-7 |
| PCA | dynamic | 48 | 139 | 44 | 0.257 | 0.522 | 0.344 | 0.286 | 0.702 | 0.229 | 9.243% | 0.287 | 0.209 | 0.242 | 0.133 | 100.0 | none |
| LSTM forecaster | static | 86 | 2515 | 6 | 0.033 | 0.935 | 0.064 | 0.041 | 1.000 | 0.829 | 20.202% | 0.366 | 0.583 | 0.450 | 0.275 | 100.0 | D-3 D-4 D-5 A-5 A-8 A-9 P-15 C-2 P-14 D-16 |
| LSTM forecaster | dynamic | 61 | 7 | 31 | 0.897 | 0.663 | 0.762 | 0.838 | 0.702 | 0.600 | 4.615% | 0.623 | 0.227 | 0.333 | 0.086 | 100.0 | none |
| LSTM forecaster | dynamic, no sensor check | 70 | 19 | 22 | 0.787 | 0.761 | 0.773 | 0.781 | 0.842 | 0.629 | 5.793% | 0.555 | 0.254 | 0.348 | 0.090 | 100.0 | none |
| 1D-CNN autoencoder | static | 83 | 2502 | 9 | 0.032 | 0.902 | 0.062 | 0.040 | 0.965 | 0.800 | 23.705% | 0.313 | 0.587 | 0.409 | 0.250 | 100.0 | D-5 P-4 D-12 R-1 A-8 A-9 P-15 C-2 D-16 |
| 1D-CNN autoencoder | dynamic | 57 | 30 | 35 | 0.655 | 0.620 | 0.637 | 0.648 | 0.667 | 0.543 | 5.403% | 0.521 | 0.222 | 0.311 | 0.091 | 100.0 | none |
| Random scores (20 seeds, mean ± std) | static | 66.8 ± 2.2 | 4420.2 ± 239.5 | 25.2 ± 2.2 | 0.015 ± 0.001 | 0.726 ± 0.024 | 0.029 ± 0.002 | 0.019 ± 0.001 | 0.715 ± 0.036 | 0.743 ± 0.054 | 2.440% ± 0.371 | 0.170 ± 0.039 | 0.034 ± 0.012 | 0.056 ± 0.019 | 0.055 ± 0.018 | 56.4 ± 31.0 | D-12 4/20 |
| Random scores (20 seeds, mean ± std) | dynamic | 0.1 ± 0.2 | 0.7 ± 0.7 | 92.0 ± 0.2 | n/a ± n/a | 0.001 ± 0.002 | 0.001 ± 0.005 | 0.003 ± 0.012 | 0.001 ± 0.004 | 0.000 ± 0.000 | 0.030% ± 0.030 | n/a ± n/a | 0.000 ± 0.000 | 0.000 ± 0.001 | 0.001 ± 0.002 | n/a ± n/a | none |
| Last value (sanity) | static | 76 | 1800 | 16 | 0.041 | 0.826 | 0.077 | 0.050 | 0.930 | 0.657 | 6.858% | 0.324 | 0.175 | 0.228 | 0.156 | 100.0 | A-5 A-9 C-2 P-14 D-16 |
| Last value (sanity) | dynamic | 40 | 4 | 52 | 0.909 | 0.435 | 0.588 | 0.746 | 0.509 | 0.314 | 2.275% | 0.536 | 0.096 | 0.163 | 0.029 | 100.0 | none |
| Last value (sanity) | dynamic, no sensor check | 64 | 23 | 28 | 0.736 | 0.696 | 0.715 | 0.727 | 0.825 | 0.486 | 4.363% | 0.499 | 0.172 | 0.255 | 0.078 | 100.0 | none |
| NASA telemanom (published) | telemanom dynamic (published) | 76 | 13 | 16 | 0.854 | 0.826 | 0.840 | 0.848 | 0.895 | 0.714 | 5.087% | 0.599 | 0.241 | 0.343 | 0.075 | 100.0 | none |

Left out of the second table (11): M-6, M-1, M-2, M-3, M-4, M-5, F-4, F-5, T-8, D-15, F-8. NASA says the sensor was scaled with the test file's minimum and maximum. That gives a range of exactly [-1, 1], which these channels do not have.

The training sensor never changes in 16 channels: A-1, D-2, G-2, D-7, P-4, D-8, D-9, D-12, B-1, R-1, D-13, M-6, S-2, T-5, C-2, D-14. They are in both tables unless listed above, and marked in `phase7_per_channel.csv`.

Check: 40 rows of the starter channels (Isolation Forest, PCA, last value, NASA) are identical to `phase6_starters_per_channel.csv`.

## The CNN without the sensor check

All channels first, then without the channels listed above.

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Row F1 by chance | Chance percentile | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1D-CNN autoencoder | dynamic, no sensor check | 70 | 53 | 34 | 0.569 | 0.673 | 0.617 | 0.587 | 0.770 | 0.535 | 6.928% | 0.424 | 0.226 | 0.295 | 0.105 | 100.0 | none |
| 1D-CNN autoencoder | dynamic, no sensor check | 64 | 49 | 28 | 0.566 | 0.696 | 0.624 | 0.588 | 0.789 | 0.543 | 6.736% | 0.433 | 0.230 | 0.301 | 0.106 | 100.0 | none |

## LSTM against the last-value forecast (validation rows)

- On 20 channels the sensor does not change in the validation rows. Last value makes no error there, so the LSTM cannot beat it: A-1, D-2, G-2, D-7, P-4, G-3, D-8, D-9, D-12, B-1, R-1, D-13, M-6, S-2, T-5, C-2, D-14, T-8, D-16, M-7.
- On the other 61, the LSTM has the lower validation MSE on 37. It does not beat last value on 24: E-3, E-6, D-1, D-3, D-4, D-5, G-4, T-3, D-11, G-6, A-5, A-6, A-8, A-9, F-3, M-2, P-10, M-4, P-15, T-12, T-13, F-5, P-14, P-11.

Both errors of every channel are in `phase7_lstm_vs_last_value.csv`.

## The starter channels, trained twice

The tables above use the full run. The laptop results are those of `phase6_starters_table.md`: same settings and code, but other hardware and another PyTorch version (2.11.0 on Kaggle, 2.15.0 on the laptop). The two causes can't be told apart here.

| Method | Threshold | Laptop TP/FP/FN | Laptop rows under alarm | Laptop row F1 | Full run TP/FP/FN | Full run rows under alarm | Full run row F1 |
|---|---|---|---|---|---|---|---|
| LSTM forecaster | static | 10/268/0 | 3.125% | 0.160 | 9/244/1 | 3.666% | 0.153 |
| LSTM forecaster | dynamic | 5/0/5 | 3.447% | 0.341 | 5/0/5 | 2.951% | 0.279 |
| LSTM forecaster | dynamic, no sensor check | 6/0/4 | 4.952% | 0.500 | 6/0/4 | 4.463% | 0.449 |
| 1D-CNN autoencoder | static | 9/290/1 | 17.052% | 0.126 | 9/298/1 | 12.595% | 0.136 |
| 1D-CNN autoencoder | dynamic | 3/2/7 | 3.960% | 0.171 | 3/2/7 | 3.974% | 0.171 |

The scores themselves, row by row. The LSTM can't match exactly, because its dropout masks come from the GPU's own random generator. The CNN has no dropout. Its differences start as rounding, from the other hardware and the other PyTorch version, and grow during training.

0 of 10 models give exactly the laptop's scores.

| Model | Channel | Identical | Test rows that differ | Mean difference | Largest difference | Laptop mean score | Mean difference / mean score | Best epoch, laptop / this run |
|---|---|---|---|---|---|---|---|---|
| LSTM forecaster | A-4 | **no** | 7830 of 7830 | 0.0142 | 0.0527 | 0.102 | 13.9% | 15 / 9 |
| LSTM forecaster | P-1 | **no** | 8255 of 8255 | 0.0234 | 0.209 | 0.109 | 21.5% | 54 / 57 |
| LSTM forecaster | T-1 | **no** | 8362 of 8362 | 0.00846 | 0.101 | 0.0474 | 17.8% | 38 / 54 |
| LSTM forecaster | C-1 | **no** | 2014 of 2014 | 0.0136 | 0.0671 | 0.0254 | 53.8% | 49 / 46 |
| LSTM forecaster | D-14 | **no** | 2375 of 2375 | 0.00732 | 0.0758 | 0.131 | 5.57% | 9 / 13 |
| 1D-CNN autoencoder | A-4 | **no** | 7830 of 7830 | 0.00878 | 0.0779 | 0.094 | 9.34% | 36 / 41 |
| 1D-CNN autoencoder | P-1 | **no** | 8255 of 8255 | 0.0206 | 0.114 | 0.164 | 12.6% | 29 / 29 |
| 1D-CNN autoencoder | T-1 | **no** | 8362 of 8362 | 0.0102 | 0.107 | 0.0791 | 12.9% | 46 / 41 |
| 1D-CNN autoencoder | C-1 | **no** | 2014 of 2014 | 0.0182 | 0.0942 | 0.161 | 11.4% | 32 / 32 |
| 1D-CNN autoencoder | D-14 | **no** | 2122 of 2375 | 5.29e-07 | 1.07e-06 | 0.178 | 0.000298% | 17 / 17 |

## Training

162 models, all trained on one kind of GPU (Tesla T4), 0.25 hours of training in total. 158 stopped early, the others ran all 100 epochs. Sessions, versions and GPU: `full_run/run_info.json`.
