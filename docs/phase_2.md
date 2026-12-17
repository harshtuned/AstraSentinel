# Phase 2: EDA notebook

**Goal:** look at the five starter channels before building anything. They are A-4, P-1 and T-1 from SMAP and C-1 and D-14 from MSL, listed in `config.yaml`: a small set from both spacecraft that every step is checked on before the full run. The notebook is for looking only: it sets no model setting and no threshold, and fits nothing.
Run it top to bottom with a fresh kernel (about 40 seconds):
`.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks\01_eda_smap_msl.ipynb`

Every number in it is printed by code. The markdown cells only say what to look for. All data comes through `src/dataset.py` (`parse_labels`, `list_channels`, `load_channel`, `baseline_split`, `channel_feature_mask`, `sensor_is_constant`, `count_events`). There is no new loading code.

## What each function does, and why

| Function | What it does | Why this way |
|---|---|---|
| `find_repo_root` | Starts from the current working folder (`Path.cwd()`) and walks up to the first folder that has `config.yaml`. | Jupyter usually starts the kernel in the notebook's folder (`notebooks/`), but the working folder can also be the repo root or a Kaggle folder, and walking up works in each case. It raises an error if nothing is found. |
| `Starter` | Holds one channel's labels, train and test arrays, fit and validation rows, and mask. | Each file is loaded once. The plots read these arrays and never change them. |
| `sensor_constant` | Is column 0 constant in the fit rows? | Same rows and same `max - min` test as the feature mask in `src/dataset.py`. `max - min` is used instead of `std` because float rounding can give a column that holds one value a tiny std that is not 0. |
| `show_summary` | Prints shapes, spacecraft, split rows, the constant check, the sensor range, kept flags, dropped flags that change in test, and the events in label-file order. | These are the facts needed to read the plots. The sensor range also shows the scaling leak described under C-1 below. |
| `plot_train` | Training sensor, with a grey line at the first validation row. | You can see whether validation looks like training. Later the static threshold comes from validation scores. |
| `plot_test` | Test sensor. Events are shaded (orange = point, aqua = contextual) and numbered. A grey line marks row `W`. | Numbers follow the label file. P-1's events are listed out of time order there, and numbering in file order keeps each range with its own class. Row `W` is the first row any model scores, because the first window needs `W` earlier rows. |
| `plot_event_zooms` | One figure per event: the sensor with `W` rows of context on each side, and below it every flag that is set in that span. | Kept flags are blue. Dropped flags are grey and labelled "dropped", so colour is never the only cue. The context comes from the config, not a hand-picked number. |
| `shade_events` | Shades from `start - 0.5` to `end + 0.5`. | Label ranges include both end rows (NASA's scoring uses `range(start, end + 1)`), so a one-row event still gets a visible band. |
| `sensor_ylim`, `runs`, `marker_line`, `class_handles` | Shared y-range, stretches of a flag being on, grey marker lines with legend entries, and legend entries only for classes that are shown. | Train and test share one y-axis, so their levels compare directly. Labels sit in the legend, so they never cover data. |

Colours are the first three slots of a palette checked for colour-blind readers. Blue, orange and aqua pass every pair. Violet next to blue failed, so it is not used.

## What the plots show (observations only, nothing was tuned on them)

- **A-4**: the contextual event is a stretch where the sensor holds one value it often visits normally. One row at a time it looks normal, which matters for the single-row baselines.
- **P-1**: the events are flat stretches. Some flat stretches also start just before a shaded range or sit just outside one.
- **T-1**: no flag is set near either event. The tops of the normal test cycles sit lower than in training, and inside the point event they rise to about the training level. If train and test share one scale (see C-1 below), a model trained on T-1 may find normal test rows odd and the event ordinary. This is a likely failure case to study once the models have run on every channel.
- **C-1**: the training sensor goes above the test maximum. NASA says it scaled the sensor with the test set's min and max. A training file scaled with its own min and max could never go past 1, so train and test appear to share one scale. That is why each channel's two sensor plots share one y-axis. This is inferred from the data: NASA does not say how the training files were scaled. Scaling with the test set's min and max also leaks a little test information into the released data.
- **D-14**: the training sensor is flat. In the test plot the sensor leaves that value only inside the shaded events.
