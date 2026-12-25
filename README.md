# Skia

Finds repeating dips in TESS light curves and sorts them into transit, eclipse, blend or other.
Semester mini project based on problem 7 of ISRO's Bharatiya Antariksh Hackathon 2026.
*Skia* is Greek for shadow.

**Try it:** https://whitedevilop-skia.hf.space (free hosting: after a quiet spell it sleeps, and the
next visit waits while it starts).

**Status:** the full pipeline, the trained models and the web app work on real TESS stars. The app
reads `models/skia.pt`. Without that file it falls back to fixed rules and shows no probabilities.

## How it works

1. **Fetch** one star's 2-minute light curve from MAST's public storage (about a second).
2. **Clean and detrend** with a biweight filter that never clips dips.
3. **Search** one sector with Transit Least Squares, or several together with our own noise-weighted
   search, which finds smaller planets. Sharpen the period, fix half and double periods, repeat.
4. **Describe** each signal as six views (whole orbit, dip, half an orbit later, odd dips, even
   dips, centroid) and 19 numbers.
5. **Classify** with an ensemble of small networks, with calibrated probabilities. Below 84%
   confidence the app says "not sure" and shows which way it leans.
6. **Explain** the answer: what counted for and against it, and which part of the curve mattered.
7. **Fit** transits with batman and emcee: period, depth and duration with 68% ranges.

## Run the app

```bash
uv sync --extra data --extra ml --extra fit --extra app
uv run uvicorn skia.server:app
```

Open http://127.0.0.1:8000. PyTorch is most of the install: expect roughly 1 GB on a Mac (an estimate). Each star analysed
adds about 0.5 MB to `data/`. The first analysis after installing is slower, while the search code compiles.

The public copy runs on a free Hugging Face Space from the files in `space/`. It downloads the code
and the model from this repository at the commit named by `REVISION` in `space/app.py`. To publish a
new model, push it here, then change `REVISION` in that file and in the Space's own copy of it.

There is also a `Dockerfile` (port 7860) for other hosts. It has not been built or tried yet.

## Train the models, on Kaggle

Your Mac only sends the notebooks and receives a few MB back.

```bash
uv run kaggle auth login                                   # once
uv run python scripts/kaggle_run.py build --user YOU       # dataset, CPU
uv run python scripts/kaggle_run.py more --user YOU        # extra training data, CPU (needed by train)
uv run python scripts/kaggle_run.py train --user YOU       # models, GPU, after both finish
uv run python scripts/kaggle_run.py fetch --user YOU       # model and scores into models/
```

The first three start running on Kaggle at once and clone the `main` branch, so push first.
`train --first-data-only` skips the extra data. `fetch` replaces the app's model, so compare first.
Never commit a Kaggle token: `kaggle.json` and `.env` are ignored by git.

## Results

Four classes, 3,046 signals. Test stars were never used to train or choose a model. Sectors 14, 34
and 55 were held out completely. Brackets are 95% ranges from resampling stars.

| Model | Macro F1, 361 test signals | Macro F1, 205 signals in unseen sectors | Blends found (39 in test) |
|---|---|---|---|
| Fixed rules | 0.57 (0.52 to 0.62) | 0.51 (0.44 to 0.59) | 15% |
| Boosted trees | 0.82 (0.78 to 0.87) | 0.74 (0.67 to 0.80) | 67% |
| Transformer, pretrained on Kepler | 0.80 (0.75 to 0.84) | 0.71 (0.63 to 0.77) | 67% |
| CNN | 0.86 (0.82 to 0.89) | 0.74 (0.66 to 0.80) | 82% |
| **CNN, pretrained on Kepler (used in the app)** | **0.87 (0.83 to 0.91)** | **0.79 (0.72 to 0.85)** | 82% |

- **The networks clearly beat the rules, but not the trees:** those ranges overlap.
- **False positives nobody has explained** (408, never trained on): the app's model calls 12% of them
  transits, the fixed rules 70%.
- **Shallow transits are the weak spot.** In the unseen sectors the model finds 16 of 17 transits
  deeper than 0.5%, but only 10 of 24 shallower ones. For 10 of its 15 misses, our search had not
  found the signal either.
- **Search:** it finds the right period for 82% of known planets. Of planets hidden in real light
  curves it finds 34% at 2 Earth radii, 63% at 3 and 81% at 4. On light curves turned upside down,
  which hold no planets, 7% give a false alarm.
- **Without the centroid or the secondary-eclipse view** the test score falls by 0.02 to 0.03, which
  is within the uncertainty.

### Several sectors together

A small planet shows too few dips in one 27-day sector. The app can search up to eight sectors of a
star as one. To measure the gain, the same planets were hidden in every sector of 106 quiet training
stars that have at least three sectors (median five):

| Planet radius | Found in one sector | Found in any sector, each searched alone | Found with sectors combined |
|---|---|---|---|
| 1 Earth | 2% | 7% | 13% |
| 1.5 Earths | 21% | 28% | 43% |
| **2 Earths** | **49%** (38 to 59) | 62% | **74%** (64 to 82) |
| 2.5 Earths | 58% | 72% | 78% |
| 3 Earths | 67% | 73% | 76% |
| 4 Earths | 77% | 83% | 83% |
| False alarms, stars turned upside down | 6.6% | 29% | 5.7% |

Brackets are 95% ranges, with 83 to 91 planets per row. The one-sector figure at 2 Earth radii is
higher than the 34% above because stars with many sectors are a different sample: compare within
this table only. The thresholds were chosen on 60 other stars. From 3 Earth radii up, one sector
already does most of the work. `scripts/measure_sectors.py` repeats the measurement.

### A model for dips too faint for one sector

The first model learned from single sectors, so its answers on joined ones were a guess. A second
one learned from both: the 1,709 training signals, 1,547 views of real ones in several sectors
at once, and quiet stars with something faint hidden in every sector. Hidden were made-up planets of
1 to 4 Earth radii, and real eclipses and blends scaled down until they were faint.

It was compared with the app on 1,014 signals of unseen stars that the combined search shows. The
rule for using it was written into `scripts/train_sectors.py` before any score was seen. It had to
lower the log loss (how far the probabilities are from the truth) by more than chance.

| Faint dips, under two clear sectors | Log loss, before | Log loss, new | Change for the better (95% range) |
|---|---|---|---|
| All 199 | 1.73 | 0.87 | 0.86 (0.69 to 1.04) |
| 83 without the scaled-down eclipses and blends | 0.68 | 0.75 | -0.08 (-0.24 to +0.07) |
| 14 real ones only | 0.36 | 0.66 | -0.31 (-0.59 to +0.00) |

- **It meets the rule, so the app uses it for faint dips.** It calls 7 of the 137 faint signals that
  are not planets transits, where the first model called 28.
- **The gain is about eclipses and blends, not planets.** Both models recognise 36 of 53 hidden
  planets. Nearly all of the gain is on scaled-down copies, made the same way as those in training.
  On real faint signals there is no sign of a gain, and only 14 to judge by.
- **Skia still says "not sure" for every faint dip.** On 85 validation signals no level of confidence
  was right 95% of the time: above 90% it was right for 17 of 20.
- **Clear dips stay with the first model,** judged sector by sector and averaged. On 338 real ones the
  new model changes macro F1 by -0.01 (-0.11 to +0.09).
- The mix of planets, eclipses and blends among faint dips was chosen by us, and nobody knows the
  true one. The probabilities depend on it.

## Unconfirmed candidates, ranked

NASA lists 5,284 TESS signals that nobody has settled yet. Skia searched the 3,721 of them that have
a usable period and 2-minute data (3,663 stars, up to eight sectors each), without being told the
period, and scored what it found. **These are candidates, not discoveries.** A high score says
"looks like the planets Skia knows"; only follow-up observations can settle one.

The ranking was first checked on 811 settled stars the model never trained on. The scoring was chosen
on validation stars, and "top" was fixed at 0.9 before any result was seen.

| Score | Share that are real planets (322 settled signals) |
|---|---|
| **0.9 and up** | **90%** of 50 (79 to 96) |
| 0.7 to 0.9 | 89% of 38 |
| 0.4 to 0.7 | 64% of 53 |
| 0.1 to 0.4 | 35% of 37 |
| below 0.1 | 9% of 144 |

A second check used the candidates themselves, since the list lags behind the literature:

| Group | Score 0.9 or more |
|---|---|
| Published as planets since, still listed as candidates | 30% of 154 (23 to 38) |
| Still open | 11% of 3,449 (10 to 12) |
| Notes name a binary or a neighbouring star | 5% of 114 (2 to 11) |

The final list has 2,889 candidates, 381 of them at 0.9 or more. Read it with these limits:

- **Expect fewer than 90% of the top 381 to be planets.** Settled signals are easier than open ones.
- **A low score is not a verdict.** The top band holds only a third of the known planets.
- **It favours giants.** Only 36 of the 381 are 4 Earth radii or smaller. A dip the size of Jupiter's
  can also be a small star, which a light curve alone cannot tell apart.
- **One sector is weaker evidence.** 106 of the 381 have a single sector. In the settled check only
  3 of 5 such top scorers were planets, against 42 of 45 with two or more clear sectors.
- 112 very faint dips are listed apart, scored by the second model. 16 of them reach 0.9, where the
  first model had put 38. Only 12 settled signals were this faint, too few to say which is right.
- Published planets, noted binaries, training stars and signals the search missed are left out.

`models/candidates.csv` is the list and `models/candidates.json` holds the checks. The app shows both
under Candidates, with a one-page summary for each that prints on A4. To repeat it, run
`scripts/rank_candidates.py` with `settled`, `candidates`, then `rank`; the first two take hours and
pick up where they stopped. `faint` scores only the faint dips again, in about two minutes.

## Did more training data help? No

We added 4,221 real examples and 739 made-up planets to the 1,709 training signals, then trained
every model again. The validation, test and unseen-sector stars were exactly the same as before.
Each row compares a model with the same recipe trained on the first dataset alone, in the same run.

| Model | Macro F1, test | Macro F1, unseen sectors | Change on both together (95% range) |
|---|---|---|---|
| CNN, pretrained, first data | 0.86 | 0.76 | |
| + real examples | 0.85 | 0.77 | -0.004 (-0.031 to +0.025) |
| + real examples and hidden planets | 0.85 | 0.77 | -0.003 (-0.030 to +0.023) |

- **The app keeps its first model.** Against that exact model (0.87 and 0.79), the best new one
  changes macro F1 by -0.017 (-0.045 to +0.010). It also calls 22% of the unexplained false
  positives transits, where the app's model calls 12%.
- **Shallow transits did not improve:** 11 of 24 found in the unseen sectors, against 10 before.
- **Rerunning the same recipe moved the scores by 0.01 to 0.03,** so gaps that small mean nothing here.
- Blends for training went from 182 to 1,064. The new ones are stars 6 to 63 arcsec from a known
  eclipsing binary whose period our search finds in their light curve. The centroid was not used.

Full numbers are in `models/more-data/`. To repeat it, run `kaggle_run.py more`, then `train`.

## Did pretraining on unlabelled stars help? Not enough to switch

Labels are scarce, but TESS has 2-minute data on almost 600,000 stars. We ran our search on one random
sector of 20,000 of them and kept 20,795 signals with no label. A network then learned to restore hidden
parts of each signal: 40% of every view, some whole views and some of the numbers. After that it was
trained on the same 1,709 labelled signals as the app's model.

Validation, test, unseen-sector and unexplained-false-positive stars were left out of the unlabelled
data, with everything within 3 arcmin of them and sectors 14, 34 and 55. The score is macro F1.

| Model | Pretrained on | Test | Unseen sectors | Change from the app's model (95% range) | Unexplained false positives called transits |
|---|---|---|---|---|---|
| **CNN in the app** | Kepler | **0.87** | **0.79** | | **12%** |
| CNN, same recipe again | Kepler | 0.84 | 0.77 | -0.021 (-0.045 to +0.001) | 15% |
| CNN | unlabelled TESS | 0.84 | 0.79 | -0.012 (-0.040 to +0.013) | 17% |
| CNN | unlabelled TESS, then Kepler | 0.85 | 0.82 | +0.001 (-0.026 to +0.028) | 17% |
| Transformer | Kepler | 0.80 | 0.73 | -0.057 (-0.092 to -0.024) | 17% |
| Transformer | unlabelled TESS | 0.85 | 0.74 | -0.025 (-0.053 to +0.005) | 18% |
| Transformer | unlabelled TESS, then Kepler | 0.83 | 0.75 | -0.036 (-0.065 to -0.007) | 14% |
| Large transformer | Kepler | 0.81 | 0.73 | -0.050 (-0.082 to -0.019) | 13% |
| Large transformer | unlabelled TESS | 0.84 | 0.78 | -0.021 (-0.055 to +0.011) | 21% |
| Large transformer | unlabelled TESS, then Kepler | 0.83 | 0.75 | -0.032 (-0.065 to +0.002) | 20% |

- **The app keeps its model.** The rule was fixed before any score was seen: the network that is best
  on validation (the transformer pretrained on unlabelled TESS) had to gain more than chance on test
  and unseen sectors together, and call at most 2 points more unexplained false positives transits. It
  fails both.
- **It probably helps a little.** All six pretrained networks scored above the same network pretrained
  on Kepler alone, by 0.009 to 0.032. No single gain is clearly more than chance: the largest, for the
  transformer, has a range of 0.000 to 0.064. The six share data and test stars, so they are not six
  separate confirmations.
- **It closes most of the transformer's gap to the CNN,** which suggests that too little data was
  part of its problem. It does not put it ahead.
- **More false planets is the cost.** Five of the six call more unexplained false positives transits
  than their Kepler-only twin.
- **Learning worked:** the CNN's error on hidden parts fell to 0.108, against 0.221 for always answering
  with the average signal (transformer 0.111, large transformer 0.115).
- The large transformer's pretraining was repeated once at a lower learning rate, because its first run
  had stopped early. No label had been used by then.

Full numbers are in `models/unlabelled/`. To repeat it, run `scripts/build_unlabelled.py`, then
`scripts/compare_unlabelled.py`. No GPU is needed: collecting took about 1.7 hours and training 6 to
7 on four CPU cores.

## When it says "not sure"

The app names a cause only when its highest probability is 84% or more. That is the lowest level at
which the answers given to **validation** stars are right at least 95% of the time. The other two
columns had no part in choosing it. Brackets are 95% ranges from resampling stars.

| | Validation, 363 | Test, 361 | Unseen sectors, 205 |
|---|---|---|---|
| Right if every signal gets a label | 87% | 88% | 83% |
| Says "not sure" | 25% | 29% | 25% |
| Right when it names a cause | 95% (93 to 97) | 95% (93 to 98) | 89% (84 to 93) |
| Best guess right when not sure | 62% (53 to 72) | 70% (62 to 79) | 65% (52 to 78) |

- **On test stars, confidence can be taken at its word:** answers given 80 to 90% are right 85% of
  the time, and those above 95% are right 99% of the time.
- **In unseen sectors it is too confident between 80% and 95%:** it says about 90% and is right 62%
  of the time (45 signals). Above 95% it is right 98% of the time.
- **Part of that gap is planets the search never found.** Of the 17 confident mistakes there, 7 are
  planets called "other", and for 5 of them our search had missed the dip. In the app those stars
  show no such signal at all.
- **Unexplained false positives** called transits with confidence: 3%, down from 12%.
- **Even some easy planets get "not sure".** WASP-121 b in sector 7 scores 68% transit, 27% eclipse.
- **Several sectors together:** an average over clear sectors is held to the same line, though the
  line was not measured on averages. A dip too faint for that always gets "not sure": see
  "A model for dips too faint for one sector".
- The line was measured on single sectors, with this model. `models/confidence.json` holds it, and
  the app ignores that file if it belongs to another model.

Training writes the file. After swapping a model in by hand, run
`uv run python scripts/check_confidence.py`. It needs only `predictions.csv` and takes seconds.

## Why it decided

The app shows two things for every signal, both measured by changing the model's inputs and asking
it again (Shapley values, in `src/skia/explain.py`):

- **What counted.** Seven kinds of evidence cover every input exactly once. Each is swapped for that
  of 40 real training signals, ten per class, in all 128 combinations. The bars add up exactly to
  how far this signal's log-odds sit from the average with everything swapped.
- **Where on the curve.** The folded curve is cut into stretches a third of a dip long, and they are
  flattened in 32 random orders. The measured numbers stay as they are.

Do they reflect the model? Checked on 116 signals from test stars and unseen sectors:

| Change to the input | Average probability of the chosen class |
|---|---|
| None | 87% |
| Flatten the marked stretches (four on average) | 57% |
| Flatten as many random stretches | 85% |
| Flatten everything except the marked stretches | 82% |
| Flatten everything except as many random stretches | 59% |

- **Planted causes are named.** In 23 real transits a second eclipse, unequal dips or a
  moving centre of light was added. The matching evidence moved most in 23, 20 and 23 of them.
- **It depends on what the network learned.** Networks with random weights give unrelated
  highlights (correlation 0.0). A second run with other random orders agrees (0.95).
- **Eclipses are decided by the numbers more than by the picture.** Flattening every curve
  only lowers their score from 94% to 88%. The app says so when that happens.
- **A planted centroid shift of 2 pixels usually made the model say eclipse, not blend** (18 of 23).
  The explanation shows this faithfully. It is a weakness of the model.

An explanation says what the model used, not whether it is right. Flattened curves are also unlike
anything seen in training, so read the percentages as a guide. `scripts/check_explanations.py`
repeats the check in the table on the full dataset.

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

- Periods from 0.4 to 13 days, also when sectors are combined.
- Combined sectors have two judges. A dip that single sectors show clearly is judged in each of them
  and averaged, and the reasons shown are those of the sector most sure of the answer. A fainter one
  is judged from the joined data by a second model, tested mostly on made-up signals.
- Combining needs a steady rhythm: a planet whose transits come early or late by hours is smeared out.
- The eclipsing binary catalogue contains some blends. The build prints how many of its dips sit
  over a pixel from the target, and leaves the labels alone.
- "Other" examples are the strongest noise peaks of stars in neither catalogue. A few could be real.
- Planet fits use one sector and assume a circular orbit. A fit whose chains did not settle is marked.
  In 299 planets hidden in real light curves, the 68% ranges held the true duration 70% of the time
  and the true depth 70% (`scripts/check_fit_ranges.py` repeats this kind of check).
- Catalogue values agree less often. In 88 known planets the ranges held the catalogue's duration 35%
  of the time and its depth 41%, or 56% and 47% once the catalogue's own errors are added. Entries
  whose depth is a whole number of ppm disagree most. Do not read a range as agreement with the catalogue.
- There are few blends: 182 to train on, 39 in test and 31 in the unseen sectors.
- TRICERATOPS false-positive probabilities are not included.

## Layout

```
src/skia/catalogs.py     label catalogues and the four-class rules
src/skia/download.py     light curves and pixels from MAST
src/skia/preprocess.py   clean, detrend, fold
src/skia/search.py       TLS or BLS search, significance, period aliases
src/skia/multisector.py  search several sectors of one star together
src/skia/sector_examples.py  faint training signals seen in several sectors
src/skia/centroid.py     which star dimmed: centroids and difference image
src/skia/views.py        one signal -> network inputs (shared by training and the app)
src/skia/vetting.py      rule-based checks
src/skia/dataset.py      build examples in parallel, freeze the splits
src/skia/extra.py        more training examples, kept away from the test stars
src/skia/unlabelled.py   signals of ordinary stars without labels, kept away from the test stars
src/skia/masked.py       pretraining: hide parts of a signal and restore them
src/skia/model.py        multi-view CNN, and the transformer experiment
src/skia/train.py        Kepler pretraining, fine-tuning, ensemble, calibration
src/skia/explain.py      what drove each answer
src/skia/confidence.py   when to say "not sure"
src/skia/candidates.py   score a listed signal, for ranking unconfirmed candidates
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
- Known variable stars: AAVSO VSX, through [juliensimon/aavso-vsx-variable-stars](https://huggingface.co/datasets/juliensimon/aavso-vsx-variable-stars). It includes Gaia DR3 binaries (ESA/Gaia/DPAC).
- Search: Hippke & Heller 2019 (TLS). Detrending: Hippke et al. 2019 (wotan).
- Bundled in the app: uPlot (MIT), Familjen Grotesk and Atkinson Hyperlegible Next (OFL).
