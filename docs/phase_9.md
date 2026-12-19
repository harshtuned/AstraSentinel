# Phase 9: README

**Goal:** a README that a visitor understands in two minutes and a researcher can check in ten, in which no result is typed in. Nothing is trained or scored here.

## How to run it

```powershell
.\.venv\Scripts\python.exe -m scripts.readme_plots
.\.venv\Scripts\python.exe -m src.make_readme
```

Both need only committed files: no `data/`, no checkpoints, no saved scores. The first one draws the plots in `docs/img/`, the second one writes the marked parts of `README.md`.

**To add the dashboard recording:** save it as `docs/img/dashboard.gif` (at most 3 MB) and run the second command again. Until then the README says "GIF not recorded yet".

## What each part does, and why

| Part of `src/make_readme.py` | What it does | Why this way |
|---|---|---|
| `fill` | Replaces what stands between `<!-- AUTO:name -->` and `<!-- /AUTO -->`. A missing, double or unknown marker is an error. | The rest of the README can be edited as usual. The markers stand on lines of their own, because GitHub does not format Markdown on a line that starts with a comment. |
| `headline` | The main result: the LSTM is below NASA's published result, and last value comes close without the sensor check. | A reader who stops after the first lines should know the weak points too. |
| `verdict` | Gives the word for a comparison: "beats" or "loses to" only if event F1 **and** row F1 agree at three decimals, otherwise "has a mixed result against". | Nobody can choose the kinder word. If the numbers change, the word changes. |
| `claim` | Guards every other statement, for example "comes close": the gap in event F1 must be less than half of the gap with the check. It stops the script when the numbers no longer support the sentence. | A sentence can become wrong just like a number. |
| `event_f1`, `against` | Write an event F1 together with the rows under alarm. | One alarm over a whole file gets a perfect event F1. |
| `table`, `group_tables` | The tables for 81 and 70 channels, both thresholds. Short ones first, all other columns in a part that folds out. | 16 columns in one table are hard to read on a page. |
| `failures`, `limits`, `sensor_check_effect` | Texts with numbers from the Phase 6 and 7 files. | The weak points need exact numbers as much as the good results do. |

## The three plots, and why each one is there

| Plot | What only this plot shows |
|---|---|
| `results_overview.png` | Every detector on event F1, rows under alarm and row F1 at once. The static threshold's high row F1 and its flood of alarms are visible side by side, and so is how close last value comes without the sensor check (hatched bars). |
| `thresholds_A-4.png` | Why the choice of threshold matters so much: the same LSTM scores on one channel, with many false alarms under one threshold and none under the other. The caption says that this channel went well. |
| `failure_cases.png` | What going wrong looks like: a missed event, a false alarm and a flood. It balances the plot before it. It is a copy of the Phase 7 figure. |

Loss curves and more channels were left out. They are in `results/figures/` and in the dashboard.

## Choices worth knowing

- **Decisions made after seeing results have their own section.** One of them, the sensor check for last value, helps our own model. The README says so and gives the numbers without it.
- **A published criticism of the benchmark is listed as a limitation** (Wu and Keogh, arXiv 2009.13807).
- **"Not bit-reproducible" is measured between the laptop and Kaggle.** Two complete GPU runs were never compared, and the README says that.

## Tests

`tests/test_make_readme.py` (58 tests):

- Running the script again changes nothing. A number that was edited is put right.
- Every table cell equals its cell in `phase7_summary.csv`. The test has its own list of columns.
- Every number outside the generated parts and code blocks is on a list of settings and data facts. The settings are compared with `config.yaml`, the data facts with the label file. The script's own sentences must not hold a number either.
- Each of the 26 guarded statements has a wrong result that makes it untrue. The script must stop with exactly that statement.
- Every relative link, anchor and image exists. The images are PNG files under 300 KB. The recording is shown as soon as the file exists, and one over 3 MB is an error.
- The plots draw the numbers of the results files.

**Also checked:**

- All 613 tests pass. In a fresh clone with the data copied in, 605 pass and 8 are skipped, because they compare with scores that are too large for the repo.
- Steps 4 and 6 of the README were followed in another fresh clone, with the models of the Kaggle run. Every table, the replay files, the plots and the README came out with the same content as the committed ones.
- Each of the 26 guards was switched off, one at a time, and a test noticed every time. Before that, the scripts and the README were broken in 26 other ways. The tests caught 25. The one they missed was a guard without a test, and 10 more guards had none either. Now all have one.
- Every web link in the README answers. The largest file in the repo is the first notebook, 1.8 MB.

**Not checked:** how GitHub itself shows the page and the diagram, the installation from an empty Python environment, and the download from Kaggle. The dashboard GIF is not recorded yet.

**Licence:** the repo's own code is under BSD-3-Clause ([LICENSE](../LICENSE)). Telemanom's licence has the same three conditions, and part of the code is ported from it, so one set of conditions holds for the whole repo. Telemanom's own notice stays next to the ported code.

## Small corrections to Phase 8

- `app.py`: an alarm that is never known (-1) is now left out on its own line too. No alarm in the replay files has that value, so the page looks the same. A new test covers it.
- `docs/phase_8.md` now names the 2 exact ties on E-13 beside those on D-14, and a test comment about the sensor was wrong and is corrected.
