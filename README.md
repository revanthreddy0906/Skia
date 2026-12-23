# Skia

Finds repeating dips in TESS light curves and sorts them into transit, eclipse, blend or other.
Semester mini project based on problem 7 of ISRO's Bharatiya Antariksh Hackathon 2026.
*Skia* is Greek for shadow.

**Status:** the full pipeline and the web app work on real TESS stars. No model has been trained
yet, so the app classifies with fixed rules and shows no probabilities.

## How it works

1. **Fetch** one star's 2-minute light curve from MAST's public storage (about a second).
2. **Clean and detrend** with a biweight filter that never clips dips.
3. **Search** with Transit Least Squares. Sharpen the period, fix half and double periods, repeat.
4. **Describe** each signal as six views (whole orbit, dip, half an orbit later, odd dips, even
   dips, centroid) and 19 numbers.
5. **Classify** with an ensemble of small networks, with calibrated probabilities.
6. **Fit** transits with batman and emcee: period, depth and duration with 68% ranges.

## Run the app

```bash
uv sync --extra data --extra ml --extra fit --extra app
uv run uvicorn skia.server:app
```

Open http://127.0.0.1:8000. PyTorch is most of the install: expect roughly 1 GB on a Mac (an estimate). Each star analysed
adds about 0.5 MB to `data/`. The first analysis after installing is slower, while the search code compiles.

There is also a `Dockerfile` (port 7860, which is what Hugging Face Spaces expects). It has not been
built or deployed yet.

## Train the models, on Kaggle

Your Mac only sends the notebooks and receives a few MB back.

```bash
uv run kaggle auth login                                   # once
uv run python scripts/kaggle_run.py build --user YOU       # dataset, CPU
uv run python scripts/kaggle_run.py train --user YOU       # models, GPU, after build finishes
uv run python scripts/kaggle_run.py fetch --user YOU       # model and scores into models/
```

The first two start running on Kaggle at once. Both clone the `main` branch, so push first.
Never commit a Kaggle token: `kaggle.json` and `.env` are ignored by git.

## Choices worth defending

- **Blend labels do not use the centroid.** They come from follow-up observers' notes on ExoFOP. The
  centroid is a model input, so labelling with it as well would be circular. The team's final verdict
  beats guesses made before it, and a comment that only guesses gives no label.
- **Training uses our own search's period,** not the catalogue's, because that is what the app has.
- **Splits are by star,** with several whole sectors held out, enough for about 30 stars of each class. Models are chosen on validation stars.
- **Kepler pretraining uses Kepler rows only.** The public file also has TESS stars, some of which
  would be in our test set.
- **Ablations remove the numbers along with the view.** Hiding only the centroid picture would leave
  the centroid offset in the scalars.

## Known limits

- One 27-day sector at a time, so periods from 0.4 to 13 days.
- The eclipsing binary catalogue contains some blends. The build prints how many of its dips sit
  over a pixel from the target, and leaves the labels alone.
- "Other" examples are the strongest noise peaks of stars in neither catalogue. A few could be real.
- Planet fits use one sector and assume a circular orbit. A fit whose chains did not settle is marked.
- TRICERATOPS false-positive probabilities are not included.

## Layout

```
src/skia/catalogs.py     label catalogues and the four-class rules
src/skia/download.py     light curves and pixels from MAST
src/skia/preprocess.py   clean, detrend, fold
src/skia/search.py       TLS or BLS search, significance, period aliases
src/skia/centroid.py     which star dimmed: centroids and difference image
src/skia/views.py        one signal -> network inputs (shared by training and the app)
src/skia/vetting.py      rule-based checks
src/skia/dataset.py      build examples in parallel, freeze the splits
src/skia/model.py        multi-view CNN, and the transformer experiment
src/skia/train.py        Kepler pretraining, fine-tuning, ensemble, calibration
src/skia/baseline.py     boosted trees on the numbers only
src/skia/evaluate.py     per-class scores, intervals, calibration, figures
src/skia/transit_fit.py  batman + emcee
src/skia/inject.py       hide planets in real stars and count how many are found
src/skia/pipeline.py     one star, start to finish
src/skia/server.py       the API; web/ is the front end
scripts/                 command-line steps
kaggle/                  the notebooks
```

Tests: `uv sync --all-extras && uv run pytest`

## Credits

- This research has made use of the NASA Exoplanet Archive and ExoFOP.
- Light curves: TESS mission, from MAST.
- Eclipsing binaries: Prša et al. 2022, [doi:10.17909/t9-9gm4-fx30](https://dx.doi.org/10.17909/t9-9gm4-fx30), CC BY 4.0.
- Kepler pretraining set: [bingbangboom/exoplanet-transit-detection](https://huggingface.co/datasets/bingbangboom/exoplanet-transit-detection), CC BY 4.0.
- Search: Hippke & Heller 2019 (TLS). Detrending: Hippke et al. 2019 (wotan).
- Bundled in the app: uPlot (MIT), Familjen Grotesk and Atkinson Hyperlegible Next (OFL).
