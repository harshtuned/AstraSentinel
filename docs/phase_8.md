# Phase 8: Dashboard

**Goal:** show the saved results in a browser, and replay eight channels row by row without showing anything that a live monitor could not have known yet. Nothing is trained or scored here.

## How to run it

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

It opens http://localhost:8501. A fresh clone is enough: no `data/`, no checkpoints, no saved scores. The replay files are already in the repo. `python -m src.export_replay` writes them again, and needs the data and the scores of the full run.

## What each part does, and why

| Part | What it does | Why this way |
|---|---|---|
| `src/export_replay.py` | Writes one file per channel to `results/replay/`: the sensor, the labelled events, and for five detectors and two thresholds the scores, thresholds, alarms and the row at which each alarm is known. 8 files, 1.75 MB. | The full scores are too large for the repo. The eight channels are the five starters and the three failure cases. |
| `check_against_report` | Counts the alarms again and stops if one count differs from `phase7_per_channel.csv`. | The replay can never show other alarms than the results table. |
| `static_alarm_known_at`, `dynamic_alarm_known_at` | For every alarm row, the row at which it is known to be an alarm. | See "When is an alarm known?". |
| `app.py`, Results | The tables for 81 and 70 channels, with a threshold switch. *Rows under alarm* is pinned beside the detector's name. | One alarm over a whole file gets a perfect event score, so event scores are never on screen without it. |
| `app.py`, Replay | Channel, detector, threshold and a row slider. Top: the sensor and the labels. Bottom: score, threshold and the alarms known at that row. | Shows how late the dynamic threshold is. |
| `app.py`, Failure cases | Text, figure and numbers of Phase 7, read from `docs/phase_7.md` and the results folder. | One source, so the page and the document cannot differ. |
| `app.py`, About | Data source, scaling leak, scoring, link to the README. | Someone who only sees the page must learn these limits too. |
| `.streamlit/config.toml` | Light page, no usage statistics, no e-mail question at the first start. | The plots have a white background. |

`app.py` imports nothing from `src/`. Even the small helper files there load PyTorch, which a page that only shows files does not need. A missing file gives an error on the page.

## When is an alarm known?

- **Static:** a row over the threshold is known at once. A row that is an alarm only because it lies between two of them (at most 10 rows apart) is known when the second one arrives.
- **Dynamic:** a batch of 70 rows is part of the window that sets its own threshold. So its alarms are known at the last row of the batch, 0 to 69 rows later. In the first window (2100 rows, or the whole file if it is shorter) they are known at its end, which can be more than a thousand rows later.
- **An alarm over several batches grows.** Example: the LSTM's alarm on T-1, rows 6550 to 6673, is first known at row 6619, and only up to row 6619. The rest appears at row 6689.

Checked by experiment on all eight channels and five detectors, 2590 windows: changing every score after a window's last row never changed its threshold or its alarms, and raising the last score always moved the threshold.

## Choices worth knowing

- **Scores are rounded to float32** to keep the files small. They equal the full run's scores after the same rounding, bit for bit. The alarms come from the original scores. This matters on D-14, where 360 Isolation Forest scores and 1202 PCA scores equal the static threshold exactly, and on E-13, where 2 Isolation Forest scores do: rounding only the scores would move them over it.
- **The smoothed score is stored too**, because the dynamic threshold is compared with it and not with the raw score. Its first 250 values are an average of the first 500, so the replay shows them only from row 749 on.
- **Labels are drawn from the start.** They are for the viewer. No detector uses them.
- **A whole-file result appears only at the last row**, because it needs the labels of rows that have not arrived yet.

## Tests

Run `.\.venv\Scripts\python.exe -m pytest -q` (554 tests). New: `tests/test_export_replay.py`, `tests/test_app.py`, and three tests in `tests/test_failure_cases.py`.

- The app runs in its own process from a copy of the files in git. It must load neither PyTorch nor scikit-learn, and open only the files named above.
- Every cell of the Results tab equals its cell in `phase7_summary.csv`, and the text around the tables holds no other number than the two channel counts.
- Static alarms at a row equal those of the file cut off at that row. Dynamic alarms at a row stay the same when all later scores are replaced.
- `alarm_without()`, which says what an alarm becomes without some of its scores, had no test that noticed when the wrong scores were left out. Now it has.
- 24 lines of the new code and of `alarm_without()` were broken on purpose, one at a time. A test failed for 23 of them. The last one, an axis that moves with the slider, showed that a test used the wrong channel. With another channel it fails too.
- In a fresh clone, 8 tests are skipped: they compare the replay with the full run's scores, which are too large for the repo. There, the alarms are computed again from the replay files instead.

**Not checked:** other browsers than Edge, small screens, and running it on a server. The README that the About tab links to is written in Phase 9. Until then the link opens the repo page.
