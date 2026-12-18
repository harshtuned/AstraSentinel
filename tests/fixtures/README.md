# Test fixtures

Two files copied unchanged from NASA JPL's telemanom repository,
<https://github.com/khundman/telemanom>, master branch at commit
`2e6c5b6c3558e7835601519b7bdef37c649bdbdc`, downloaded on 2026-12-18.

| File here | Path in telemanom | SHA-256 as downloaded (LF line endings) |
|---|---|---|
| `2018-05-19_15.00.10.csv` | `results/2018-05-19_15.00.10.csv` (last changed in commit `05517ad`) | `8fbdd251aa6b07b626e2d6c2a3101100ba0bd0c7cb8524273785d2a0d4d0df5a` |
| `telemanom_LICENSE.txt` | `LICENSE.txt` | `c07845edc684553474630ec71bb22bbdf44221cbe8df805100fe6ea0ba30691d` |

`2018-05-19_15.00.10.csv` holds the detections of telemanom's published run: one row per row of
`labeled_anomalies.csv` (82 rows, P-2 twice), with the ranges it predicted (`tp_sequences`,
`fp_sequences`) and its own TP, FP and FN counts. `tests/test_evaluate.py` feeds those ranges
through `src/evaluate.py` and checks that our scoring gives the same counts.
`tests/test_reference.py` checks that `src/reference.py` reads it the same way.

It is used for three things only: testing the scoring code, checking our port of telemanom's
dynamic threshold (`python -m src.compare nasa`), and the "NASA reference" row of our results
tables, where its ranges are scored with our own code next to our models. No model, score,
threshold or setting in this project is built from it.

The port itself is in `src/thresholding.py`, written from `telemanom/errors.py` at the same
commit. The licence text is repeated there.

Its `num_test_values` column is 260 less than the length of each test file: it counts the rows
NASA's model scored (the first 250 rows fill the first input window, and the last 10 have no
prediction).

`.gitattributes` marks this folder `-text`, so Git never changes the line endings and the files
keep the SHA-256 above on every system.

Copyright (c) 2018, California Institute of Technology ("Caltech"). U.S. Government sponsorship
acknowledged. Redistributed under the licence in `telemanom_LICENSE.txt`.
