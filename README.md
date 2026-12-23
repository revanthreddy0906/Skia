# Skia

Finds periodic dips in TESS light curves and sorts them into transit, eclipse, blend or other.
Semester mini project based on problem 7 of ISRO's Bharatiya Antariksh Hackathon 2026.

**Status:** week 1 skeleton. Nothing is trained yet.

## Where things run

| Where | What |
|---|---|
| Mac | Code, tests, small processed files |
| Kaggle | Downloads and heavy processing. Each raw file is deleted once its extract is saved |

## Set up on the Mac

```bash
uv sync
uv run pytest
```

This installs only the light packages. Lightkurve and wotan are in the `data` extra, which Kaggle installs.

The Kaggle command-line tool comes with `uv sync`. Sign in once, in your browser:

```bash
uv run kaggle auth login
```

Never commit a Kaggle token. `kaggle.json` and `.env` are ignored by git.

## Week 1

1. Fill in `select_targets()` in `src/skia/catalogs.py`.
2. Fill in `clean()`, `detrend()` and `fold()` in `src/skia/preprocess.py`.
3. Push, then import `notebooks/week1_kaggle.ipynb` into Kaggle, turn on Internet, and run it.

Done when 50 TOIs and 50 eclipsing binaries are processed, and there are raw, detrended and
folded plots for one clear planet and one eclipsing binary.

## Layout

```
src/skia/config.py       paths for Mac and Kaggle
src/skia/catalogs.py     label tables, target selection (TODO)
src/skia/download.py     fetch one star, keep a small extract, delete the raw file
src/skia/preprocess.py   clean, detrend, fold (TODO)
src/skia/plots.py        three-panel figure
scripts/week1.py         command line steps
notebooks/               Kaggle notebook
```

## Data credits

- This research has made use of the NASA Exoplanet Archive.
- Light curves: TESS mission, from MAST.
- Eclipsing binaries: Prša et al. 2022, [doi:10.17909/t9-9gm4-fx30](https://dx.doi.org/10.17909/t9-9gm4-fx30), CC BY 4.0.
