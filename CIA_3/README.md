# Early Warning for Himalayan Forest Fires

**Mission Earth · ML for Social Good Challenge (CIA 3)**
CHRIST (Deemed to be University) · Department of Computer Science · MCA
MCA 521-4 Machine Learning · Register No. **2547158**

---

## What this is

A next-day forest-fire early-warning system for the Uttarakhand / western-Himalaya forest
belt. For each 0.25° (~28 km) grid cell, it predicts whether a satellite will detect a
vegetation fire there **tomorrow**, using only information observable by the end of today.

It exists to answer one operational question: **given a limited number of crews, where
should they stand at dawn?**

### The data is operational, not a teaching dataset

| Source | What it is | Why it counts |
|---|---|---|
| **NASA FIRMS** | VIIRS S-NPP 375 m active-fire detections, India, 2018–2024 | The system NASA LANCE, the Forest Survey of India and fire agencies worldwide use for wildfire monitoring. Also serves a live 7-day near-real-time feed, which the demo calls. |
| **ECMWF ERA5** | Daily reanalysis weather via the Open-Meteo archive API | The reanalysis national meteorological services run on. |

Both are accessible **without an API key**, and both are called live by `app.py`.

---

## Quick start

```bash
brew install libomp
```

macOS only, and required: XGBoost and LightGBM link against the OpenMP runtime, which is
not bundled with their wheels. Without it, importing them fails with
`Library not loaded: @rpath/libomp.dylib`.

```bash
pip install -r requirements.txt
```

```bash
python src/download.py
```

Downloads and caches ~300 MB of FIRMS archives plus ERA5 weather for 36 grid cells
(~15 minutes on a first run; a second run is a no-op served from cache).

```bash
jupyter lab 2547158_CIA3_Mission_Earth.ipynb
```

Run all cells. Writes every figure to `figures/`, the results table to
`data/processed/results_test.csv`, and the trained artifact to
`models/fire_risk_pipeline.joblib`.

```bash
python app.py
```

Launches the Gradio demo at `http://127.0.0.1:7860`.

---

## Reproducibility

- **Seeded.** `RANDOM_STATE = 42` throughout (`src/config.py`); re-running gives identical
  metrics.
- **Cached.** Every network response is written to `data/raw/`. After `download.py`, the
  notebook makes **zero** network calls — it re-runs offline and deterministically. This
  also keeps the project inside Open-Meteo's free tier.
- **Verified on:** Python 3.14.3, scikit-learn 1.9.0, XGBoost 3.4.0, LightGBM 4.7.0,
  SHAP 0.52.0, pandas 3.0.2, numpy 2.4.4, macOS (Apple silicon).
- **Resumable.** `download.py` caches one file per cell and backs off on HTTP 429, so an
  exhausted daily API quota resumes on the next run rather than restarting.

Two failure modes are guarded in code because both were hit during development:

- **FIRMS archives must be downloaded sequentially.** In parallel they silently truncate —
  the CSV parses fine but stops in April. Every year is verified to span January to
  December before it is accepted.
- **One grid-binning rule, shared.** Cell centres are defined once in
  `features.cell_centre()`. Defining them as `arange(lo, hi, res) + res/2` in one place and
  `floor(x/res)*res + res/2` in another yields grids offset by half a cell, which matches
  zero detections to zero cells with no error raised.

---

## Layout

```
CIA_3/
├── 2547158_CIA3_Mission_Earth.ipynb   main deliverable (Q1–Q5)
├── build_notebook.py                  regenerates the notebook from source
├── app.py                             Gradio live demo
├── src/
│   ├── config.py                      all study parameters in one place
│   ├── download.py                    FIRMS + ERA5 fetch, verified and cached
│   ├── features.py                    feature engineering + leakage guards
│   └── live.py                        live scoring against both APIs
├── data/raw/                          cached FIRMS + ERA5 (gitignored, ~300 MB)
├── data/processed/                    selected grid cells, results table
├── models/                            trained artifact
├── figures/                           all generated figures
├── ETHICS.md                          responsible-use statement
├── VIDEO_SCRIPT.md                    3-minute pitch shot list
└── requirements.txt
```

---

## Method

**Problem.** Binary classification. Unit of analysis: one **cell-day**. Target: does a
VIIRS vegetation-fire detection occur in this cell **tomorrow**?

**Study region.** Western-Himalaya forest belt (29.4–31.6 °N, 77.6–81.2 °E), restricted to
cells with mean elevation 600–4000 m. The lower bound removes the Punjab/Haryana plains,
and with them the autumn crop-residue burning signal, which is a different phenomenon with
different drivers; the upper bound removes terrain above the treeline. 36 cells ×
2,557 days = **92,052 cell-days**.

**The negative class is constructed, not observed.** FIRMS publishes only detections, so
negatives come from the complete cell × day cross-product. Those zeros are treated as
**noisy**: a cell-day with no detection may be a genuine no-fire day, or a cloud-obscured
overpass. This is the central caveat, and it is carried through to the ethics discussion
rather than dropped.

**Features.** Same-day weather; vapour pressure deficit; drought and fuel-dryness terms
(days since rain, rolling precipitation/temperature/humidity over 3/7/15/30 days, ET₀
sums); fire-history lags and rolling counts; neighbouring-cell fire activity; elevation,
coordinates and cyclical seasonality. All computable at the end of day D.

**Leakage control.** Three guards, all executed:
1. The target is only trusted where the next row is genuinely the next calendar day for
   the same cell.
2. `features.assert_no_leakage()` rebuilds every feature from the raw inputs with all
   observations after day D deleted and requires the day-D values to come out identical.
3. The split is strictly temporal — train 2018–2022, validate 2023, test 2024 — and the
   notebook **measures** how much a random split would have inflated the score.

**Models.** Persistence rule and Logistic Regression / Decision Tree as baselines; Random
Forest (bagging); XGBoost and LightGBM (boosting); Stacking (LR + RF + XGB → LR
meta-learner) and soft Voting. All tuned with `RandomizedSearchCV` over `TimeSeriesSplit`,
scored on PR-AUC. The same `TimeSeriesSplit` is passed as `cv=` to `StackingClassifier`, so
meta-features come only from out-of-fold predictions on past folds.

**Operating point.** Probabilities are isotonically calibrated, and two operating points
are reported: an F1-optimal threshold, and **top-k% alerting** — alert the k% highest-risk
cells each night, mirroring a real dispatch budget. These answer different questions rather
than one being better: top-k fixes the alert *volume*, but its recall is bounded by the
budget, so in peak season a small roster caps achievable recall by arithmetic. The
deliverable is therefore the **dispatch-budget curve**, not a single k.

---

## Results

The test window (2024, 13,140 cell-days) is scored **exactly once**; nothing was selected
using it. Saved to `data/processed/results_test.csv`; figures in `figures/`.

| model | ROC-AUC | PR-AUC | precision | recall | F1 |
|---|---|---|---|---|---|
| **LightGBM** (best) | **0.9197** | **0.6827** | 0.535 | 0.804 | **0.6423** |
| Voting (soft) | 0.9196 | 0.6641 | 0.477 | 0.877 | 0.6178 |
| Stacking | 0.9190 | 0.6657 | 0.475 | 0.878 | 0.6167 |
| Logistic Regression *(baseline)* | 0.9184 | 0.6796 | 0.478 | 0.864 | 0.6156 |
| Random Forest | 0.9180 | 0.6605 | 0.489 | 0.856 | 0.6220 |
| XGBoost | 0.9177 | 0.6563 | 0.468 | 0.888 | 0.6132 |
| Decision Tree *(baseline)* | 0.9115 | 0.6343 | 0.534 | 0.781 | 0.6345 |
| **Persistence rule** *(domain baseline)* | 0.7739 | 0.4535 | 0.624 | 0.625 | 0.6243 |

**Does the ensemble beat the baseline?** Yes, but the interesting part is by how much and
against what:

- **Against the persistence rule, decisively:** +0.146 ROC-AUC (0.774 → 0.920) and
  +0.229 PR-AUC. The learned model ranks far better than "it burned here today."
- **Against Logistic Regression, only slightly:** +0.0014 ROC-AUC and +0.0030 PR-AUC.
  A well-regularised linear model on well-engineered features is very nearly as good as
  gradient boosting here. Reported as measured rather than dressed up — the honest reading
  is that on this problem **the feature engineering did most of the work, not the ensemble.**

Three further findings worth stating plainly:

- **A random split would have inflated ROC-AUC by +0.018** (0.9154 → 0.9335). Measured in
  §2.6 rather than asserted.
- **The two seasons are different problems.** Fire season (Feb–Jun, 30.6% prevalence):
  ROC-AUC 0.849, PR-AUC 0.716. Off season (7.4% prevalence): ROC-AUC 0.955 but PR-AUC
  0.557. A single pooled number hides both.
- **Recall is capped by dispatch capacity, not by the model.** Alerting 4 cells of 36 per
  night catches 18% of next-day fires; 11 cells catches 45%; 18 cells catches 68%. In peak
  season far more cells burn than any realistic roster covers, so the binding constraint is
  resourcing. That is why the deliverable is the dispatch-budget curve
  (`figures/13_dispatch_budget.png`).

The most instructive single result is the **false negative** in §4.2: 7 October 2024, a
cell with 269 mm of rain in the preceding 30 days, 60% humidity and no recent fire
activity. The model scored it 0.000 — and a fire was detected the next day. Nothing in the
weather record could have predicted it, which is exactly what a human-ignition-driven
hazard looks like, and exactly why this is decision support rather than an oracle.

---

## Limitations

Stated in full in [ETHICS.md](ETHICS.md). The three that most change how the numbers should
be read:

- **The labels are satellite detections, not fire.** VIIRS misses fires under cloud,
  between its two daily overpasses, and below its 375 m resolution. Cloud correlates with
  fire-suppressing humidity, so the missingness is *structured*, not random. **Reported
  recall is therefore optimistic.**
- **The model answers confidently about weather that cannot happen.** Setting the demo to
  80% afternoon humidity after three weeks without rain returns a risk of **1.000** — and
  that combination occurs in **zero** of the 7,560 real April cell-days on record.
  Gradient-boosted trees extrapolate badly and give no signal that they are doing so, which
  is why `app.py` counts how many real cell-days resemble a query and flags the answer as
  off-manifold when fewer than 25 do. In deployment the same check should gate alerts,
  since a faulty sensor feed produces exactly this kind of impossible input.
- **This is decision support, never an automated trigger.** It ranks where to look
  tonight; a divisional forest officer decides what to do. It must not be used for
  enforcement or to attribute blame for ignitions.

One known inconsistency, stated rather than hidden: training uses the **S-NPP** VIIRS
archive while the live demo feed is **NOAA-20**. Same instrument and algorithm, different
platform and overpass times, so live recent-fire counts are not strictly identical to the
trained ones. NOAA-20 is the forward path — NASA ends S-NPP product delivery in
November 2026.

---

## Data citation and acknowledgement

> **NASA FIRMS.** VIIRS S-NPP 375 m Active Fire / Thermal Anomalies product, India country
> extract, 2018–2024. NASA Fire Information for Resource Management System (FIRMS), part of
> NASA's Land, Atmosphere Near real-time Capability for EOS (LANCE).
> <https://firms.modaps.eosdis.nasa.gov/>
>
> *We acknowledge the use of data and imagery from LANCE FIRMS, operated by NASA's Earth
> Science Data and Information System (ESDIS) with funding provided by NASA Headquarters.*

> **ECMWF ERA5.** ERA5 daily aggregated reanalysis, served via the Open-Meteo Historical
> Weather API (CC BY 4.0). Hersbach, H. et al. (2020), *The ERA5 global reanalysis*,
> Q. J. R. Meteorol. Soc., 146, 1999–2049. <https://open-meteo.com/>

**No personally identifiable or confidential data is used.** Both sources are physical
measurements over land.

### External code and assets

No borrowed code. The pipeline is built on scikit-learn, XGBoost, LightGBM, SHAP,
imbalanced-learn, pandas, NumPy, Matplotlib, Seaborn and Gradio, each used through its
public API and listed in `requirements.txt`. All figures are generated by the notebook.
