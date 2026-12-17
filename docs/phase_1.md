# Phase 1: Data loading

**Goal:** read NASA's files and labels safely, and turn one channel into windows and splits that never use the future.
Run: `.\.venv\Scripts\python.exe -m pytest -v` (59 tests) and `.\.venv\Scripts\python.exe -m src.dataset` (summary).

`config.yaml` holds every setting. `src/utils.py` has `load_config` and `set_seed`. Everything else is in `src/dataset.py`.

## What each function does, and why

| Function | What it does | Why this way |
|---|---|---|
| `load_config(path)` | Reads `config.yaml` and makes every path absolute, starting from the config's folder. | Works from any folder, and on Kaggle you only change the config. Small floats are written `1.0e-8`, because PyYAML reads `1e-8` as text. |
| `set_seed(seed)` | Seeds Python's `random`, NumPy and torch. | The same run gives the same numbers. |
| `parse_labels(csv, merge_p2)` | Reads the labels into `{channel: ChannelLabels}`. Each `Event` has `start`, `end` and `cls`. | `class` has no quotes, so it is split by hand. Class *i* stays with range *i*. Each range must fit inside rows `0..num_values-1`, using `num_values` from the CSV. It doesn't open the test file; a test checks that `num_values` matches each test file. P-2's two rows become one event, `[5300, 6575]`. |
| `count_events`, `list_channels` | Count events by class. List the channels that have a label row and both files. | T-10 has no labels, so it is printed and skipped. A missing file raises an error. |
| `load_channel(...)` | Loads one file as a new float32 array. | Raises an error for a missing file, a wrong shape, NaN or infinity. It never rescales and never writes to `data/`. |
| `time_split(n, W, 0.2)` | Returns the training and validation **target** rows. | The first 80% of targets are for training and the last 20% for validation. Exact fractions mean rounding can't move a row. |
| `baseline_split(n, W, 0.2)` | Returns the **row** ranges `0..cut-1` (fit) and `cut..n-1` (validation), where `cut = W + train targets`. | The baselines see the same rows as the deep models. A-4: 2202/488. D-12: 299/13. |
| `constant_columns(rows, tol)` | True for each column whose `max - min < tol`. | It doesn't use `std`: rounding can give a single-valued column a std that isn't 0. In float32, R-1's fit rows have a std of about 6e-8 (A-1's is 0), and both full training files about 1.2e-7. |
| `sensor_is_constant(rows, tol)` | Is column 0 constant in training? | It finds exactly the 16 labelled channels whose training sensor never changes, including the starter D-14. |
| `channel_feature_mask(cfg, chan)` | Loads the channel's training file itself and keeps column 0 plus every flag that changes in the fit rows `0..cut-1`. | Nobody can pass test rows in by mistake, and all four models use it. Kept: A-4 17/24, P-1 15/24, T-1 2/24, C-1 14/54, D-14 17/54. Test rows would change four of these, and the whole training file would give D-14 19. |
| `WindowDataset(arr, W, mode=...)` | Item *k* is the score for raw row `t = target_rows[k]`. *forecast*: `X = arr[t-W:t]`, `y = arr[t,0]`. *reconstruct*: `X = arr[t-W+1:t+1]`, `y = X[:,0]`. | With the default targets (all rows `W..T-1`), `t = k + W`. With a split range, *k* counts from that range's first row. It stores only the original 2-D array: A-4's test windows as one array would be about 196 MB. |
