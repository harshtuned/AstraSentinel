# Phase 4 results: five starter channels

Channels: A-4, P-1, T-1, C-1, D-14 (10 labelled events). Scored rows: W = 250 to the end of each test file.
Written by `python -m src.baselines`; every number comes from `phase4_starters_summary.csv` and `phase4_starters_per_channel.csv`.

| Method | Threshold | TP | FP | FN | Precision | Recall | F1 | F0.5 | Recall point | Recall contextual | Rows under alarm | Row precision | Row recall | Row F1 | Flooded channels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Isolation Forest | static | 8 | 125 | 2 | 0.060 | 0.800 | 0.112 | 0.074 | 0.750 | 0.833 | 1.557% | 0.078 | 0.012 | 0.021 | none |
| PCA | static | 5 | 170 | 5 | 0.029 | 0.500 | 0.054 | 0.035 | 0.750 | 0.333 | 3.322% | 0.267 | 0.087 | 0.132 | none |
| Random scores (20 seeds, mean ± std) | static | 7.2 ± 1.2 | 272.4 ± 37.6 | 2.8 ± 1.2 | 0.026 ± 0.005 | 0.720 ± 0.115 | 0.050 ± 0.009 | 0.032 ± 0.006 | 0.700 ± 0.131 | 0.733 ± 0.166 | 1.869% ± 0.408 | 0.107 ± 0.032 | 0.019 ± 0.007 | 0.033 ± 0.011 | none |
| NASA telemanom (published) | telemanom dynamic (published) | 7 | 3 | 3 | 0.700 | 0.700 | 0.700 | 0.700 | 0.750 | 0.667 | 6.568% | 0.653 | 0.422 | 0.513 | none |

Per channel, event TP/FP/FN and rows under alarm:

| Method | A-4 | P-1 | T-1 | C-1 | D-14 |
|---|---|---|---|---|---|
| Isolation Forest | 0/37/1, 0.92% | 3/35/0, 1.18% | 1/13/1, 0.18% | 2/8/0, 2.98% | 2/32/0, 8.63% |
| PCA | 1/54/0, 1.71% | 1/56/2, 1.97% | 0/4/2, 0.51% | 1/16/1, 4.87% | 2/40/0, 21.89% |
| NASA telemanom (published) | 1/0/0, 3.54% | 3/1/0, 6.90% | 1/2/1, 6.70% | 1/0/1, 12.81% | 1/0/1, 9.64% |
