# Phase 3: Event-level scoring

**Goal:** one scoring function that every model and threshold goes through, checked against NASA's published results before any model exists.
Run: `.\.venv\Scripts\python.exe -m pytest -v` (128 tests, 69 of them in `tests/test_evaluate.py`).

All the code is in `src/evaluate.py`. It takes **ranges only**: `(start, end)` pairs of raw test-file rows, inclusive at both ends, the same convention as the labels. It never sees scores, thresholds or models, so it can't be changed to suit one of them. Mapping score `i` back to raw row `i + W` happens before a range reaches it.

## The rules

- **TP**: a labelled event that at least one predicted range overlaps. Several predictions on one event count once.
- **FN**: a labelled event that no prediction overlaps.
- **FP**: a predicted range that overlaps no event.
- Two ranges overlap if they share at least one row: `(100, 200)` and `(200, 210)` overlap; `(100, 200)` and `(201, 210)` don't. One prediction covering two events gives two TPs.
- TP, FP and FN are **summed over channels first**, then precision, recall, F1 and F0.5 are computed once from the totals.

## What each function does, and why

| Function | What it does | Why this way |
|---|---|---|
| `count_channel(events, predicted, n_rows, chan=None)` | Counts one channel. TP and FN are split by class. | Every range is checked first: start not after end, inside rows `0..n_rows-1`, and no overlap with another range in the same list. A bad range means a bug upstream, such as forgetting to add `W` back, so it raises an error and is never clipped. Overlapping predictions could count one stretch twice. P-2's two label rows overlap, so they raise until they are merged into one event. Neither input list is changed. |
| `Counts` | `fp`, plus `tp` and `fn` per class. `tp` and `fn` are sums of the class fields. `a + b` adds two. | A false alarm matches no event, so it has no class. Keeping only the class fields means the totals can never disagree with them. |
| `sum_counts(list)` | Adds the counts of several channels. Raises an error if the list is empty. | Scoring zero channels is a bug, for example a filter that matched nothing. |
| `compute_scores(list)` | Sums the list, then gives precision, recall, F1, F0.5 and recall for point and for contextual events. | It only accepts a list and always sums it, so per-channel F1 can't be averaged by accident. Averaging would give a channel with one event the same weight as one with three. There is no precision per class, because a false alarm has no class. |
| `f_beta(tp, fp, fn, beta)` | `(1 + b²)·TP / ((1 + b²)·TP + b²·FN + FP)` | Working from counts means "no predictions" gives 0, not `nan`. |
| `format_metric(x)` | Three decimals; `nan` becomes "n/a". | Every table shows undefined values the same way. |

**When a value is 0/0.** Precision is `nan` with no predictions at all. Recall is `nan` only with no events, for example contextual recall on a set of channels that has no contextual events. F-scores are `nan` only when TP, FP and FN are all 0.

**No point adjustment.** It marks a whole event as found if one of its rows is flagged and then counts rows, which makes even random scores look strong (Kim et al., AAAI 2022). It is not computed here. Overlap counting is also generous to very wide ranges, so a random-score detector will go through the same pipeline as a sanity row.

## Checked against NASA's published detections

`tests/fixtures/` holds telemanom's results file for run `2018-05-19_15.00.10` and its licence (see the README there). The tests use each of its 82 rows as it is (P-2 stays as two rows) with `tp_sequences + fp_sequences` as the predictions.

| Set | TP | FP | FN | Precision | Recall | F1 | F0.5 |
|---|---|---|---|---|---|---|---|
| All 82 rows | 87 | 13 | 18 | 0.870 | 0.829 | 0.849 | 0.861 |
| SMAP | 62 | 12 | 7 | | | | |
| MSL | 25 | 1 | 11 | | | | |
| Starter channels (our reference row) | 7 | 3 | 3 | | | | |

Recall by class over all rows: point 56/62, contextual 31/43. Every one of the 82 rows also gives the same TP, FP and FN as the counts NASA wrote beside it, so the totals don't match by chance. Telemanom's README prints F0.5 = 0.71 next to precision 87.5% and recall 80.0%, but those two give about 0.86, so that number is not used here.
