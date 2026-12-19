# AstraSentinel site

Static project report for [AstraSentinel](https://github.com/harshtuned/AstraSentinel): unsupervised anomaly detection on NASA SMAP and MSL spacecraft telemetry.

Plain HTML, CSS and a small amount of vanilla JavaScript. No framework, no build step, no third-party scripts or external font CDNs. Every result number is read from the project repo's saved result files by `scripts/build_numbers.py`.

## Preview locally

Open `index.html` directly in a browser, or run a local static server from this folder:

```powershell
python -m http.server 8000
```

Then open `http://localhost:8000/`.

## Update or verify numbers

With the [AstraSentinel](https://github.com/harshtuned/AstraSentinel) repo checked out beside this folder (`../AstraSentinel`):

```powershell
python scripts/build_numbers.py
python scripts/build_numbers.py --check
```

`build_numbers.py` reads the repo's `results/` and `config.yaml` files (read-only), writes `data/numbers.js`, and updates every `[data-num]` element, bar width, and templated meta/ARIA attribute in `index.html`. `--check` exits with a non-zero status if anything in `data/numbers.js` or `index.html` differs from the repo files.

## Licences

- Site code: BSD-3-Clause, Copyright (c) 2026, Harsh Gautam.
- Self-hosted fonts (`assets/fonts/`): Source Serif 4 and IBM Plex Mono, both under the SIL Open Font License 1.1 (licence texts included beside the WOFF2 files).
- Telemetry dataset, labels and dynamic threshold reference: NASA JPL's [telemanom](https://github.com/khundman/telemanom), Copyright (c) 2018, California Institute of Technology ("Caltech").
