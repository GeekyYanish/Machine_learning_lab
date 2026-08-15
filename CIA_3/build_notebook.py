"""Generate the CIA 3 Mission Earth solution notebook.

Run:  python build_notebook.py
Then: jupyter nbconvert --execute --inplace 2547158_CIA3_Mission_Earth.ipynb
"""
import json
from pathlib import Path

cells = []


def md(source):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": source.splitlines(keepends=True)})


def code(source):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": source.strip("\n").splitlines(keepends=True)})


# ==========================================================================
# Title
# ==========================================================================
md("""# CIA 3 — ML for Social Good: **Mission Earth**
## Early warning for Himalayan forest fires

**CHRIST (Deemed to be University)** · Department of Computer Science · MCA
**Course:** MCA 521-4 Machine Learning · **Register No.:** 2547158

---

### What this notebook builds

A next-day forest-fire early-warning system for the Uttarakhand / western-Himalaya
forest belt, trained on two **operational** data sources — not teaching datasets:

| Source | What it is | Why it counts as real |
|---|---|---|
| **NASA FIRMS** | VIIRS S-NPP active-fire detections, 2018–2024 | The system NASA LANCE, the Forest Survey of India and fire agencies worldwide actually use for wildfire monitoring. Also serves a live 7-day near-real-time feed, which this notebook's demo calls. |
| **ECMWF ERA5** | Daily reanalysis weather, via the Open-Meteo archive API | The reanalysis national meteorological services run on. |

Both are freely accessible without an API key, and every byte is cached under
`data/raw/`, so this notebook re-runs offline and deterministically.

### How the notebook maps onto the assessment

| Question | Marks | Section |
|---|---|---|
| Q1 Real-world impact framing | 5 | §1 |
| Q2 Data wrangling & feature engineering | 6 | §2 |
| Q3 Ensemble architecture, tuning, comparison | 8 | §3 |
| Q4 Model explainability & ethics | 4 | §4 |
| Q5 Pitch & live demo | 2 | §5 + `app.py` + `VIDEO_SCRIPT.md` |
""")

# ==========================================================================
# Q1
# ==========================================================================
md("""---
# §1 · Real-World Impact Framing  <span style="float:right">Q1 — 5 marks · CO5 / L2</span>

## 1.1 The problem

Every pre-monsoon season (roughly February to June) the oak and chir-pine forests of
the western Himalaya burn. The fires are overwhelmingly human-ignited — escaped
agricultural burns, grazing fires, discarded cigarettes on hill roads — but whether an
ignition *takes hold* is decided by fuel moisture, which is set by weeks of accumulated
weather. Response today is largely **reactive**: crews move after smoke is seen or a
satellite hotspot is reported, by which time the fire is already established on a slope
where access is slow and water is scarce.

The scarce resource is not water or manpower in the abstract. It is **where a limited
number of crews stand at dawn.**

## 1.2 Prediction target and unit of analysis

- **Unit of analysis:** one **cell-day** — a 0.25° (~28 km) grid cell on one calendar day.
- **Target:** will **at least one VIIRS vegetation-fire detection** occur in this cell
  **tomorrow**?
- **Information constraint:** only data observable by the **end of today** may be used.
  This is what makes the output actionable — it is available in time to change where
  crews are positioned overnight.

Binary rather than a count, because the operational decision is binary: does this cell
get a crew tonight or not.

## 1.3 Intended beneficiaries

1. **Forest Department fire crews and divisional officers** — the direct users, who get a
   ranked list of cells the evening before instead of a map of where fire already is.
2. **Hill communities inside the fire belt** — villages where forest fire threatens fodder,
   fuelwood and, in bad years, homes.
3. **The wider downwind population** — Himalayan fire smoke degrades air quality across the
   Indo-Gangetic plain.
4. **Forest ecology itself** — repeated early-season burning suppresses oak regeneration and
   shifts these forests toward fire-prone pine monoculture.

## 1.4 Measurable impact

The system is measured on the decision it supports, not on abstract accuracy:

- **Lead time:** ~24 hours between the alert and the fire window.
- **Targeting efficiency:** with a crew budget of *k* cells per day, what fraction of
  next-day fires fall inside the *k* cells the model ranks highest? This is reported
  directly in §3.6 as **top-k% alerting**, because it is the metric that maps onto a
  real dispatch budget.
- **Lift over current practice:** the honest yardstick is not a random guess, it is the
  rule a duty officer already applies — *"it burned here today, so watch here tomorrow."*
  That **persistence baseline** is evaluated head-to-head throughout.

## 1.5 Why machine learning is the right tool

Operational fire-danger systems are largely **fixed threshold rules** on same-day weather.
Learning is justified here because the actual signal is neither same-day nor univariate:

1. **Fuel moisture is a memory process.** What matters is the *integral* of drying over
   days to weeks — the same afternoon can be benign after rain or critical after a
   three-week dry spell. Rolling and cumulative features capture this; a same-day
   threshold cannot.
2. **The drivers interact non-linearly.** Wind matters enormously when fuels are dry and
   barely at all when they are wet. Trees represent this interaction natively; an
   additive rule does not.
3. **Regimes are local.** A 1,000 m oak slope and a 3,000 m fir stand respond to identical
   weather differently, so the model needs elevation and location as conditioning
   variables.
4. **It is empirically testable.** ML is only warranted if it beats the simple rule, so
   §3 measures exactly that and reports the answer either way.

## 1.6 Dataset sources and citation

> **NASA FIRMS.** *VIIRS S-NPP 375 m Active Fire / Thermal Anomalies product (VNP14IMGTDL_NRT
> and the corresponding standard-quality archive), India country extract, 2018–2024.*
> NASA Fire Information for Resource Management System (FIRMS), part of NASA's Land,
> Atmosphere Near real-time Capability for EOS (LANCE).
> <https://firms.modaps.eosdis.nasa.gov/>
> *We acknowledge the use of data and imagery from LANCE FIRMS, operated by NASA's Earth
> Science Data and Information System (ESDIS) with funding provided by NASA Headquarters.*

> **ECMWF ERA5.** *ERA5 daily aggregated reanalysis*, served via the Open-Meteo Historical
> Weather API. Hersbach, H. et al. (2020), *The ERA5 global reanalysis*, Q. J. R.
> Meteorol. Soc., 146, 1999–2049. <https://open-meteo.com/> · Open-Meteo data is provided
> under CC BY 4.0.

**No personally identifiable or confidential data is used.** Both sources are physical
measurements over land: satellite-observed thermal anomalies and gridded reanalysis
weather. No individual, household or landholding is identified anywhere in the pipeline.

## 1.7 Responsible-use limitations, stated up front

These are developed with evidence in §4, but belong in the framing:

- **The labels are biased, not ground truth.** VIIRS gets roughly two overpasses a day.
  Fires under cloud, fires that start and die between passes, and small understorey fires
  below the ~375 m detection floor are simply absent. **"No detection" is not "no fire."**
- **This is decision support, never an automated trigger.** The output ranks where to look;
  a human officer decides what to do.
- **It is valid only for the belt and season it was trained on.** Different fuels, terrain
  or fire regimes require retraining and revalidation.
- **A frozen model decays.** Fire prevalence in this region moves substantially year to
  year, and §3.7 measures exactly how much that degrades performance.
""")

# ==========================================================================
# Setup
# ==========================================================================
md("""---
# §2 · Data Wrangling and Feature Engineering  <span style="float:right">Q2 — 6 marks · CO2 / L3</span>

## 2.0 Environment and reproducibility
""")

code("""
import sys, json, warnings, textwrap
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, "src")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import config as C
import features as F
from download import load_firms, verify_firms_year

RNG = C.RANDOM_STATE
np.random.seed(RNG)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.titleweight"] = "600"

def savefig(name):
    plt.savefig(C.FIGURES_DIR / f"{name}.png")

import sklearn, xgboost, lightgbm, shap
print("python      ", sys.version.split()[0])
for m in (np, pd, sklearn, xgboost, lightgbm, shap):
    print(f"{m.__name__:12s}", m.__version__)
print("\\nrandom seed ", RNG)
""")

md("""## 2.1 Ingest audit — verify the raw archives before trusting them

FIRMS yearly archives are large files served over a slow connection. During development
**four of nine downloads silently truncated** — the CSV parsed cleanly but simply stopped
in April or May. Nothing raised an error. That is exactly the kind of fault that produces
a quietly wrong model, so ingestion asserts full January-to-December coverage before any
year is accepted.
""")

code("""
print("FIRMS archive integrity")
print("-" * 68)
for year in C.YEARS:
    ok, msg = verify_firms_year(C.FIRMS_DIR / f"viirs-snpp_{year}_India.csv", year)
    print(f"  {year}  {'PASS' if ok else 'FAIL'}  {msg}")
    assert ok, f"{year} unusable: {msg} -- run `python src/download.py`"
""")

code("""
cells = pd.read_csv(C.DATA_PROCESSED / "cells.csv")
weather = pd.concat(
    [pd.read_csv(p) for p in sorted(C.WEATHER_DIR.glob("era5_*.csv"))],
    ignore_index=True,
).rename(columns={"time": "date"})
weather["date"] = pd.to_datetime(weather["date"])
weather[["cell_lat", "cell_lon"]] = weather[["cell_lat", "cell_lon"]].round(3)

print(f"grid cells modelled : {len(cells)}")
print(f"elevation range     : {cells.elevation.min():.0f} - {cells.elevation.max():.0f} m")
print(f"weather rows        : {len(weather):,}")
print(f"date span           : {weather.date.min().date()} .. {weather.date.max().date()}")

# The weather grid IS the cell x day cross-product; it must be complete and unique.
n_cells = weather.groupby(["cell_lat", "cell_lon"]).ngroups
n_days = weather["date"].nunique()
assert not weather.duplicated(["cell_lat", "cell_lon", "date"]).any(), "duplicate cell-days"
assert len(weather) == n_cells * n_days, "weather panel is not a complete grid"
print(f"\\ncomplete balanced panel: {n_cells} cells x {n_days} days = {len(weather):,} rows")
""")

md("""### Filtering the detections, and why

FIRMS publishes every thermal anomaly it sees. Two filters are applied in
`download.load_firms()`:

- **`type == 0`** keeps *presumed vegetation fires* and drops active volcanoes (1), other
  static land sources such as gas flares and industrial heat (2), and offshore
  detections (3). Those are persistent hot pixels, not fire events — leaving them in would
  teach the model that a few cells "burn" every single day.
- **`confidence != 'l'`** drops low-confidence hotspots, the dominant false-positive class
  in VIIRS. This trades a little recall on marginal fires for materially cleaner labels;
  since labels *define* the target, label noise is more damaging here than a slightly
  smaller positive class.
""")

code("""
fire = load_firms()
print(f"detections in study region, after filtering : {len(fire):,}")
print(f"date span                                   : "
      f"{fire.acq_date.min().date()} .. {fire.acq_date.max().date()}")
print()
print("detections per year:")
print(fire.groupby(fire.acq_date.dt.year).size().to_string())
""")

md("""### Grid construction — one binning rule, used everywhere

Cell centres are defined **once**, in `features.cell_centre()`, as
`floor(x / res) * res + res/2`.

This is not a stylistic choice. During development the grid was built with
`arange(lo, hi, res) + res/2` in one place and the floor rule in another. The two grids
are offset by exactly half a cell, so **every detection fell outside every cell and the
join returned zero rows** — with no error. A single shared helper makes that class of bug
impossible, and the round-trip is asserted below.
""")

code("""
# Round-trip proof: a detection's coordinates must land in the cell whose centre
# is nearest to them.
probe = fire.sample(2000, random_state=RNG)
centres = np.c_[F.cell_centre(probe.latitude), F.cell_centre(probe.longitude)]
offsets = np.abs(np.c_[probe.latitude, probe.longitude] - centres)
assert (offsets <= C.GRID_RES / 2 + 1e-9).all(), "point binned outside its own cell"
print(f"grid round-trip ok: max offset from cell centre = {offsets.max():.4f} deg "
      f"(half-cell = {C.GRID_RES/2})")
""")

md("""### The forest-belt elevation mask

The study box is clipped to cells with mean elevation between **600 m and 4000 m**.

- The **lower bound** removes the Terai and the Punjab/Haryana plains. Without it the
  model would be dominated by the October–November crop-residue burning signal, which is
  a completely different phenomenon with different drivers — and calling it "forest fire"
  would be simply wrong.
- The **upper bound** removes terrain above the treeline, where there is no fuel.

Cells are then ranked by historical fire activity and the top *N* are modelled, because
the Open-Meteo free tier is a real constraint (§2.2).
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

axes[0].scatter(cells.cell_lon, cells.cell_lat, c=cells.elevation,
                s=170, marker="s", cmap="terrain", edgecolor="white", linewidth=.6)
axes[0].set(title="Modelled cells — elevation (m)", xlabel="longitude", ylabel="latitude")
plt.colorbar(axes[0].collections[0], ax=axes[0], label="elevation (m)")

sc = axes[1].scatter(cells.cell_lon, cells.cell_lat, c=cells.n_detections,
                     s=170, marker="s", cmap="YlOrRd", edgecolor="white", linewidth=.6)
axes[1].set(title="Modelled cells — VIIRS detections 2018–2024", xlabel="longitude")
plt.colorbar(sc, ax=axes[1], label="detections")

plt.suptitle("Study region: western-Himalaya forest belt", y=1.03, fontsize=13)
savefig("01_study_region"); plt.show()
""")

md("""## 2.2 Constructing the negative class — the key modelling decision

**FIRMS only publishes detections.** There is no such thing as a "no fire" record in the
raw data. The negative class therefore has to be *constructed*, and how that is done
defines the entire problem.

The choice made here: take the **complete cell × day cross-product** (which is exactly
what the ERA5 panel is), and label every cell-day with no matching detection as `0`.

This deserves scrutiny rather than silent acceptance, because those zeros are **noisy
negatives**. A cell-day with no detection can mean:

- there genuinely was no fire (the common case); **or**
- there was a fire, but cloud blocked both overpasses; **or**
- a fire burned and died entirely between the two passes; **or**
- the fire was too small or too cool to trigger the 375 m detector.

So the model does not learn "where fire occurs." It learns **"where VIIRS detects fire,"**
which is a biased proxy. The consequence — that measured recall is an *optimistic* estimate
of true recall, because undetected fires are scored as correct negatives — is carried
through to the ethics discussion in §4.4 rather than being quietly dropped here.
""")

code("""
panel = F.build_features(weather, fire)
print(f"panel: {len(panel):,} cell-days x {panel.shape[1]} columns")

rate = panel.fire_today.mean()
print(f"\\ncell-days with >=1 detection : {panel.fire_today.sum():,}  ({rate:.2%})")
print(f"cell-days with no detection  : {(1-panel.fire_today).sum():,.0f}  ({1-rate:.2%})")
""")

md("""## 2.3 Missing values, duplicates, invalid data, outliers

Audited in that order, with the action taken justified in each case.
""")

code("""
print("MISSINGNESS (raw ERA5 + joined detections)")
print("-" * 68)
miss = (panel[C.DAILY_VARS + ["elevation", "n_detections"]].isna().mean() * 100)
print(miss.round(3).to_string())
print()
print("ERA5 is a reanalysis: it is gap-free by construction, which is a large part of")
print("why it was chosen over station observations for an operational pipeline.")
""")

code("""
print("DUPLICATES")
print("-" * 68)
dups = panel.duplicated(["cell_lat", "cell_lon", "date"]).sum()
print(f"duplicate (cell, date) keys: {dups}")
assert dups == 0

print()
print("INVALID / PHYSICALLY IMPOSSIBLE VALUES")
print("-" * 68)
checks = {
    "precipitation_sum < 0": (panel.precipitation_sum < 0).sum(),
    "relative_humidity_2m_min outside 0-100": (~panel.relative_humidity_2m_min.between(0, 100)).sum(),
    "wind_speed_10m_max < 0": (panel.wind_speed_10m_max < 0).sum(),
    "temperature_2m_max < temperature_2m_min": (panel.temperature_2m_max < panel.temperature_2m_min).sum(),
    "et0 < 0": (panel.et0_fao_evapotranspiration < 0).sum(),
    "frp_sum < 0": (panel.frp_sum < 0).sum(),
}
for label, n in checks.items():
    print(f"  {label:45s} {n}")
assert sum(checks.values()) == 0, "physically invalid values present"
print("\\nno invalid values -- nothing to clip or repair")
""")

md("""### Outliers are **kept**, deliberately

Fire radiative power is extremely heavy-tailed: a handful of cell-days carry orders of
magnitude more energy than the median.

Those extremes are not measurement error. **They are the events the system exists to
anticipate.** Winsorising or trimming them would delete the signal and optimise the model
for quiet days — precisely inverting the operational priority. They are retained, and
handled instead through model choice: tree ensembles are invariant to monotone
transformations of the inputs, so a heavy tail costs them nothing, while the scaled
linear baseline gets a `StandardScaler` inside its pipeline.
""")

code("""
burn = panel[panel.fire_today == 1]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
axes[0].hist(burn.frp_sum, bins=80, color="#c2410c")
axes[0].set(title="Daily total fire radiative power (cell-days with fire)",
            xlabel="FRP sum (MW)", ylabel="cell-days", yscale="log")
axes[1].hist(burn.n_detections, bins=range(1, 40), color="#7c2d12")
axes[1].set(title="Detections per burning cell-day", xlabel="detections", yscale="log")
plt.suptitle("Heavy tails are the target phenomenon, not noise", y=1.02)
savefig("02_outliers"); plt.show()

q = burn.frp_sum.quantile([.5, .9, .99, 1.0])
print("FRP sum quantiles on burning cell-days:")
print(q.round(1).to_string())
print(f"\\nthe largest cell-day is {q.loc[1.0]/q.loc[0.5]:.0f}x the median -- retained.")
""")

md("""## 2.4 Exploratory data analysis""")

code("""
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# (a) seasonality
monthly = panel.groupby("month").fire_today.mean() * 100
axes[0, 0].bar(monthly.index, monthly.values, color="#ea580c")
axes[0, 0].set(title="(a) Fire probability by month",
               xlabel="month", ylabel="% of cell-days with fire", xticks=range(1, 13))
axes[0, 0].axvspan(1.5, 6.5, color="#fed7aa", alpha=.45, zorder=0)
axes[0, 0].text(4, monthly.max() * .88, "pre-monsoon\\nfire season",
                ha="center", fontsize=9, color="#7c2d12")

# (b) prevalence drift across years
yearly = panel.groupby(panel.date.dt.year).fire_today.mean() * 100
axes[0, 1].plot(yearly.index, yearly.values, "o-", color="#b91c1c", lw=2)
axes[0, 1].set(title="(b) Fire prevalence drifts year to year",
               xlabel="year", ylabel="% of cell-days with fire")
for x, y in yearly.items():
    axes[0, 1].annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8)

# (c) drought
bins = [0, 1, 3, 7, 14, 30, 1000]
lab = ["0", "1-2", "3-6", "7-13", "14-29", "30+"]
tmp = panel.assign(b=pd.cut(panel.days_since_rain, bins=bins, labels=lab, right=False))
dry = tmp.groupby("b", observed=True).fire_today.mean() * 100
axes[1, 0].bar(dry.index.astype(str), dry.values, color="#a16207")
axes[1, 0].set(title="(c) Fire probability vs days since rain",
               xlabel="consecutive days with <1 mm rain", ylabel="% cell-days with fire")

# (d) elevation
tmp = panel.assign(b=pd.cut(panel.elevation, bins=6))
ele = tmp.groupby("b", observed=True).fire_today.mean() * 100
axes[1, 1].barh([f"{int(i.left)}-{int(i.right)}" for i in ele.index], ele.values,
                color="#166534")
axes[1, 1].set(title="(d) Fire probability vs elevation",
               xlabel="% of cell-days with fire", ylabel="elevation band (m)")

plt.tight_layout(); savefig("03_eda_drivers"); plt.show()
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
pairs = [("vpd", "vapour pressure deficit (kPa)"),
         ("relative_humidity_2m_min", "minimum relative humidity (%)"),
         ("precip_sum_30d", "30-day cumulative rainfall (mm)")]
for ax, (col, label) in zip(axes, pairs):
    for flag, name, colour in [(0, "no fire tomorrow", "#2563eb"),
                               (1, "fire tomorrow", "#dc2626")]:
        s = panel.loc[panel.y == flag, col].dropna()
        if col == "precip_sum_30d":
            s = s.clip(upper=s.quantile(.98))
        ax.hist(s, bins=50, density=True, alpha=.55, label=name, color=colour)
    ax.set(title=label, ylabel="density")
    ax.legend(fontsize=8)
plt.suptitle("Conditional distributions: the classes genuinely separate", y=1.03)
plt.tight_layout(); savefig("04_conditional_distributions"); plt.show()
""")

code("""
drivers = ["vpd", "temperature_2m_max", "relative_humidity_2m_min", "wind_speed_10m_max",
           "precipitation_sum", "days_since_rain", "precip_sum_30d", "rhmin_mean_7d",
           "et0_sum_30d", "elevation", "fire_count_7d", "neighbour_fires"]
plt.figure(figsize=(9.5, 7.5))
sns.heatmap(panel[drivers].corr(), cmap="RdBu_r", center=0, annot=True,
            fmt=".2f", annot_kws={"size": 7}, square=True, cbar_kws={"shrink": .8})
plt.title("Correlation among engineered drivers")
savefig("05_correlation"); plt.show()
""")

md("""## 2.5 Engineered features and the reasoning behind them

Every feature below is computable from data available at the **end of day D**.

| Group | Features | Domain reasoning |
|---|---|---|
| **Same-day weather** | max/min temperature, min RH, max wind, precipitation, ET₀, shortwave radiation, dew point | The proximate ignition-and-spread environment. |
| **Vapour pressure deficit** | `vpd` | Temperature and humidity combined into the atmosphere's actual drying power. Physically the right variable for fine-fuel moisture; neither input expresses it alone. |
| **Drought / fuel dryness** | `days_since_rain`, `precip_sum_{3,7,15,30}d`, `tmax_mean_*`, `rhmin_mean_*`, `vpd_mean_*`, `et0_sum_{7,30}d` | Fuel moisture is a **memory process**. The same hot afternoon is benign after rain and critical after three dry weeks. This is the group a same-day threshold rule structurally cannot represent. |
| **Fire history** | `fire_lag{1,2,3}`, `fire_count_{3,7,15,30}d`, `frp_sum_7d` | Fires burn for days, and ignition pressure (people, activity, land use) persists in a place. Also encodes the persistence baseline, so the ensembles are strictly better informed than it is. |
| **Spatial** | `neighbour_fires`, `neighbour_fires_7d` | Fire crosses cell boundaries and its drivers are regional. What is burning next door **today** is legitimate information tonight. |
| **Terrain & season** | `elevation`, `cell_lat`, `cell_lon`, `doy_sin/cos`, `month`, `is_fire_season` | Conditions the weather response on local regime. Day-of-year is encoded cyclically so 31 Dec sits next to 1 Jan. |
""")

code("""
FEATURES = F.feature_columns(panel)
print(f"{len(FEATURES)} model features\\n")
groups = {
    "same-day weather": [c for c in FEATURES if c in C.DAILY_VARS] + ["vpd", "temp_range", "is_dry_day"],
    "drought / dryness": [c for c in FEATURES if any(k in c for k in
                          ("days_since_rain", "precip_sum", "tmax_mean", "rhmin_mean", "vpd_mean", "et0_sum"))],
    "fire history":     [c for c in FEATURES if any(k in c for k in ("fire_lag", "fire_count", "frp_sum"))],
    "spatial":          [c for c in FEATURES if "neighbour" in c],
    "lagged weather":   [c for c in FEATURES if c.startswith(("rhmin_lag", "precip_lag"))],
    "terrain / season": ["elevation", "cell_lat", "cell_lon", "doy_sin", "doy_cos", "month", "is_fire_season"],
}
for name, cols in groups.items():
    cols = [c for c in dict.fromkeys(cols) if c in FEATURES]
    print(f"  {name:20s} ({len(cols):2d})  {', '.join(cols)}")
""")

md("""## 2.6 Leakage control

Three distinct guards, each executed rather than asserted in prose.

**(1) The target is strictly next-day, and only trusted across a genuine one-day step.**
`y = groupby(cell).fire_today.shift(-1)` is only valid where the following row really is
the next calendar day for the *same* cell. At a cell's final observation, or across any
gap in coverage, `shift(-1)` would otherwise borrow a label from the wrong period.
Those rows are dropped.

**(2) No feature may see the future.** `features.assert_no_leakage()` proves this
empirically rather than by assertion: it rebuilds every feature from the raw inputs with
**all observations after day D deleted**, and requires the day-D values to come out
bit-identical. Any feature that peeked forward would change.

The truncation is purely *temporal* and keeps every cell. That detail matters — an earlier
version of this probe also sliced down to a single cell and duly "caught leakage" in
`neighbour_fires_7d`, which was simply the spatial feature having no neighbours left to
see. A probe that is wrong in the strict direction is still wrong.

**(3) The split is temporal, never random.** Demonstrated below.
""")

code("""
model_df = F.prepare_modelling_table(panel)
print(f"usable rows: {len(model_df):,} of {len(panel):,} "
      f"({len(panel) - len(model_df):,} dropped: last day per cell / coverage gaps)")
print(f"positive rate: {model_df.y.mean():.2%}")
print()
F.assert_no_leakage(weather, fire, panel)
""")

code("""
train = model_df[model_df.date <= C.TRAIN_END]
val   = model_df[(model_df.date > C.TRAIN_END) & (model_df.date <= C.VAL_END)]
test  = model_df[model_df.date > C.VAL_END]

F.assert_temporal_split(train, val, test)

split_summary = pd.DataFrame({
    "split": ["train", "validation", "test (untouched)"],
    "period": [f"{train.date.min().date()} .. {train.date.max().date()}",
               f"{val.date.min().date()} .. {val.date.max().date()}",
               f"{test.date.min().date()} .. {test.date.max().date()}"],
    "cell-days": [len(train), len(val), len(test)],
    "positive rate": [f"{s.y.mean():.2%}" for s in (train, val, test)],
})
display(split_summary)

X_tr, y_tr = train[FEATURES], train.y.astype(int)
X_va, y_va = val[FEATURES],   val.y.astype(int)
X_te, y_te = test[FEATURES],  test.y.astype(int)
""")

md("""### Why not a random split — measured, not asserted

Cell-days are strongly autocorrelated in time and space. A random split puts 4 May in
train and 5 May in test *for the same cell*, so the model can effectively look up a
neighbouring day's answer. The result is an optimistic score that would not survive
deployment, where tomorrow is genuinely unseen.

The cell below quantifies the inflation on this exact dataset.
""")

code("""
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

probe = RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                               n_jobs=-1, random_state=RNG)

# (a) the wrong way: random split
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
    model_df[FEATURES], model_df.y.astype(int),
    test_size=.25, random_state=RNG, shuffle=True)
auc_random = roc_auc_score(yr_te, probe.fit(Xr_tr, yr_tr).predict_proba(Xr_te)[:, 1])

# (b) the honest way: temporal split
auc_temporal = roc_auc_score(y_te, probe.fit(X_tr, y_tr).predict_proba(X_te)[:, 1])

print(f"random   split ROC-AUC : {auc_random:.4f}   <- leaks, not deployable")
print(f"temporal split ROC-AUC : {auc_temporal:.4f}   <- honest")
print(f"\\ninflation from leakage : {auc_random - auc_temporal:+.4f} AUC")
print("\\nEvery number reported from here on uses the temporal split.")
""")

md("""## 2.7 Class imbalance — cost-sensitive learning, not synthetic oversampling

The positive class is the minority, and its prevalence **drifts between years**, which
matters more than the raw ratio.

Two options were compared on the validation window:

- **Cost-sensitive learning** (`class_weight="balanced"`, `scale_pos_weight`) — reweights
  the loss, touches no data.
- **SMOTE** — synthesises new minority rows by interpolating between neighbours.

**SMOTE is the wrong tool here** and is rejected on principle as well as on the numbers:
interpolating two cell-days fabricates a record that is spatiotemporally impossible — a
day that never existed, at a place with no coherent weather history, whose lag and rolling
features contradict its own neighbours. It also breaks the temporal ordering the whole
design depends on. The comparison is run anyway, because "we tried it and here is what
happened" is stronger than an unsupported claim.
""")

code("""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

base = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]

variants = {
    "no handling":        Pipeline(base + [("clf", LogisticRegression(max_iter=3000))]),
    "class_weight=bal.":  Pipeline(base + [("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
    "SMOTE":              ImbPipeline(base + [("smote", SMOTE(random_state=RNG)),
                                              ("clf", LogisticRegression(max_iter=3000))]),
}
rows = []
for name, pipe in variants.items():
    pipe.fit(X_tr, y_tr)
    p = pipe.predict_proba(X_va)[:, 1]
    rows.append({"strategy": name,
                 "val ROC-AUC": roc_auc_score(y_va, p),
                 "val PR-AUC": average_precision_score(y_va, p)})
imb = pd.DataFrame(rows).round(4)
display(imb)
print("Cost-sensitive weighting is carried forward: comparable or better than SMOTE,")
print("with no fabricated records and no violation of the temporal design.")
""")

# ==========================================================================
# Q3
# ==========================================================================
md("""---
# §3 · Ensemble Architecture, Tuning and Comparison  <span style="float:right">Q3 — 8 marks · CO2, CO3 / L3</span>

## 3.1 What is being compared

| Role | Model |
|---|---|
| Domain baseline | **Persistence** — "fire here today ⇒ fire here tomorrow" |
| Required baseline | **Logistic Regression**, and a **Decision Tree** |
| (a) Bagging | **Random Forest** |
| (b) Boosting | **XGBoost**, and **LightGBM** as a second boosting family |
| (c) Heterogeneous | **Stacking** (LR + RF + XGB → LR meta-learner), and **soft Voting** |

Every model is evaluated on the **same untouched test window**, scored exactly once.

**On cross-validation.** All tuning uses `TimeSeriesSplit`, never `KFold`. Ordinary k-fold
would train on 2024 and validate on 2020, which is both leakage and a scenario that can
never occur in deployment. The same `TimeSeriesSplit` is passed as `cv=` to
`StackingClassifier`, so the meta-learner is fitted on out-of-fold predictions generated
**only from past folds** — the specific leakage trap in stacked generalisation.
""")

code("""
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_curve, precision_recall_curve,
                             brier_score_loss)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

tscv = TimeSeriesSplit(n_splits=5)
pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
print(f"TimeSeriesSplit folds : {tscv.get_n_splits()}")
print(f"scale_pos_weight      : {pos_weight:.2f}")
print()

# Each fold must move FORWARD in time. TimeSeriesSplit cuts on row position, so
# this only holds because prepare_modelling_table() sorts by date -- on the
# cell-major frame that build_features produces, every fold would print the same
# range and the "time series" CV would silently be a split by cell.
for i, (a, b) in enumerate(tscv.split(X_tr), 1):
    tr_d, va_d = train.date.iloc[a], train.date.iloc[b]
    print(f"  fold {i}: train {tr_d.min().date()}..{tr_d.max().date()}"
          f"  ->  val {va_d.min().date()}..{va_d.max().date()}")
    assert tr_d.max() <= va_d.min(), "fold is not forward in time"
print("\\n  all folds verified forward-in-time")
""")

md("""## 3.2 Hyper-parameter tuning

`RandomizedSearchCV` with `TimeSeriesSplit`, scored on **average precision** (PR-AUC).
PR-AUC rather than accuracy or ROC-AUC because the positive class is the minority and the
operational question is about the quality of the *alerts raised*, which is exactly what
the precision-recall curve describes.
""")

code("""
import time, hashlib, joblib

TUNED_DIR = C.MODELS_DIR / "tuned"
TUNED_DIR.mkdir(exist_ok=True)

def tune(name, estimator, grid, n_iter=12, prescale=False):
    \"\"\"Randomised search over TimeSeriesSplit folds, with a result cache.

    Two practical details:

    * **Parallelism.** The SEARCH gets n_jobs=-1 and each estimator is pinned to
      a single thread. Letting both parallelise oversubscribes the CPU -- 10
      concurrent fits each spawning 10 threads on a 10-core machine drove load
      average past 90 and made the search several times slower than this.
    * **Caching.** The full search takes ~15 minutes, so the fitted result is
      cached. The cache key hashes the model name, the search grid, the feature
      list and the training-set shape, so any change to the data or the search
      space refits automatically rather than silently serving a stale model.
    \"\"\"
    # The fingerprint hashes the training DATA, not just its shape -- a change
    # in row ordering alters the CV folds without altering the shape, so a
    # shape-only key would happily serve a stale model.
    fingerprint = hashlib.md5(
        pd.util.hash_pandas_object(X_tr, index=False).to_numpy().tobytes()
    ).hexdigest()[:8]
    key = hashlib.md5(
        f"{name}|{sorted(grid.items(), key=str)}|{n_iter}|{prescale}"
        f"|{sorted(FEATURES)}|{X_tr.shape}|{fingerprint}".encode()
    ).hexdigest()[:12]
    cache = TUNED_DIR / f"{name.replace(' ', '_')}_{key}.joblib"
    if cache.exists():
        best = joblib.load(cache)
        print(f"{name:16s} loaded from cache ({cache.name})")
        return best

    steps = [("impute", SimpleImputer(strategy="median"))]
    if prescale:
        steps.append(("scale", StandardScaler()))
    pipe = Pipeline(steps + [("clf", estimator)])
    t0 = time.time()
    search = RandomizedSearchCV(
        pipe, {f"clf__{k}": v for k, v in grid.items()},
        n_iter=n_iter, cv=tscv, scoring="average_precision",
        random_state=RNG, n_jobs=-1, refit=True, error_score="raise")
    search.fit(X_tr, y_tr)
    print(f"{name:16s} best PR-AUC(cv)={search.best_score_:.4f}  [{time.time()-t0:.0f}s]")
    print(f"{'':16s} {({k.replace('clf__',''): v for k, v in search.best_params_.items()})}")
    joblib.dump(search.best_estimator_, cache)
    return search.best_estimator_

tuned = {}

tuned["Decision Tree"] = tune("Decision Tree",
    DecisionTreeClassifier(class_weight="balanced", random_state=RNG),
    {"max_depth": [4, 6, 8, 12, None], "min_samples_leaf": [5, 20, 50, 200],
     "min_samples_split": [2, 10, 50]})

tuned["Logistic Regression"] = tune("LogReg",
    LogisticRegression(max_iter=5000, class_weight="balanced"),
    {"C": np.logspace(-3, 2, 12)}, n_iter=8, prescale=True)
""")

code("""
tuned["Random Forest"] = tune("Random Forest",
    RandomForestClassifier(class_weight="balanced_subsample", n_jobs=1, random_state=RNG),
    {"n_estimators": [300, 500], "max_depth": [10, 16, None],
     "min_samples_leaf": [2, 5, 15], "max_features": [.3, "sqrt"]}, n_iter=10)
""")

code("""
tuned["XGBoost"] = tune("XGBoost",
    XGBClassifier(scale_pos_weight=pos_weight, eval_metric="aucpr",
                  tree_method="hist", random_state=RNG, verbosity=0, n_jobs=1),
    {"n_estimators": [300, 600], "max_depth": [3, 5, 7],
     "learning_rate": [.02, .05, .1], "subsample": [.7, .9, 1.],
     "colsample_bytree": [.6, .8, 1.], "min_child_weight": [1, 5, 20],
     "reg_lambda": [1., 5., 20.]})

tuned["LightGBM"] = tune("LightGBM",
    LGBMClassifier(class_weight="balanced", random_state=RNG, verbose=-1, n_jobs=1),
    {"n_estimators": [300, 600], "num_leaves": [15, 31, 63],
     "learning_rate": [.02, .05, .1], "subsample": [.7, .9],
     "colsample_bytree": [.6, .8, 1.], "min_child_samples": [10, 30, 80]})
""")

md("""## 3.3 The heterogeneous ensembles

The stack's base learners are deliberately **diverse in inductive bias** — a linear model,
a bagged tree ensemble, and a boosted tree ensemble. Stacking three similar models mostly
averages away variance; stacking dissimilar ones lets the meta-learner exploit the fact
that they fail on *different* rows.

### Why sklearn's `StackingClassifier` cannot be used here

The brief asks specifically to *"use cross-validation correctly and prevent leakage in
meta-learning."* Attempting the obvious thing fails outright:

```python
StackingClassifier(estimators=..., cv=TimeSeriesSplit(5)).fit(X_train, y_train)
ValueError: cross_val_predict only works for partitions
```

`StackingClassifier` builds its meta-features with `cross_val_predict`, which requires the
splitter to be a **partition** — every sample must land in exactly one test fold.
`TimeSeriesSplit` is deliberately *not* a partition: the earliest block is only ever
training data and never gets an out-of-fold prediction. So the built-in stack cannot accept
a time-series CV at all.

The tempting workaround — passing `cv=KFold(5)` — is exactly the leakage the brief warns
about: the meta-learner would be trained on base predictions produced by models that had
already seen 2024 while predicting 2020.

`src/stacking.py` therefore implements the correct thing:

1. Walk the `TimeSeriesSplit` folds; fit each base learner on the past block and predict
   the future block. Every meta-feature is generated **only from data that precedes it**.
2. Fit the meta-learner on the rows that received meta-features. The earliest block is
   dropped — that is the honest cost of respecting time, and it is reported below.
3. Refit the base learners on the full training set for inference.
""")

code("""
from stacking import TimeSeriesStackingClassifier

base_learners = [
    ("lr",  tuned["Logistic Regression"]),
    ("rf",  tuned["Random Forest"]),
    ("xgb", tuned["XGBoost"]),
]

# Demonstrate the failure rather than just asserting it.
try:
    StackingClassifier(estimators=base_learners,
                       final_estimator=LogisticRegression(max_iter=100),
                       cv=tscv).fit(X_tr.head(2000), y_tr.head(2000))
    print("unexpected: sklearn accepted a TimeSeriesSplit")
except ValueError as exc:
    print(f"sklearn StackingClassifier + TimeSeriesSplit -> ValueError: {exc}")

stack = TimeSeriesStackingClassifier(
    estimators=base_learners,
    final_estimator=LogisticRegression(max_iter=3000, class_weight="balanced"),
    cv=tscv,
)
stack.fit(X_tr, y_tr)
tuned["Stacking"] = stack

print(f"\\nmeta-learner trained on {stack.n_meta_rows_:,} rows; "
      f"{stack.n_dropped_rows_:,} earliest rows dropped (never predicted out-of-fold)")
print("meta-learner coefficients (one per base learner):")
for (name, _), coef in zip(base_learners, stack.final_estimator_.coef_[0]):
    print(f"  {name:5s} {coef:+.3f}")
""")

code("""
vote = VotingClassifier(estimators=base_learners, voting="soft", n_jobs=-1)
vote.fit(X_tr, y_tr)
tuned["Voting (soft)"] = vote
print("soft VotingClassifier fitted "
      "(no meta-learner, so no cross-validation leakage risk to control)")
""")

md("""## 3.4 Calibration and the choice of operating point

A ranking model still needs a **decision rule**, and this is where a naive approach fails
on this dataset. Fire prevalence drifts substantially between years, so a threshold tuned
on one year is systematically wrong for the next — during development this alone dragged
tuned F1 below the persistence baseline even though the models ranked far better.

Two operating points are therefore derived **on the validation window only**, and both are
reported:

1. **F1-optimal threshold** — the conventional choice; sensitive to prevalence drift.
2. **Top-k% alerting** — each day, alert the *k*% highest-risk cells, with *k* fixed on
   validation. This mirrors a real dispatch budget ("we can cover four cells tonight").

These answer **different questions**, and the second is not simply a better version of the
first. Top-k fixes the *alert volume*, which is what a crew roster actually constrains, and
in that sense it is unaffected by prevalence drift. But its recall is **bounded by the
budget**: if eleven cells burn tomorrow and only four can be visited, recall cannot exceed
about 36% however good the ranking is. Its F1 will therefore look far worse than the
threshold rule's, and that is arithmetic, not a modelling failure.

The useful deliverable is consequently not a single *k* but the **dispatch-budget curve**
in §4.3, which shows what each level of nightly capacity buys.

Probabilities are additionally isotonically calibrated so that a "0.3" means something a
duty officer can reason about.

**Splitting the validation window without breaking seasonality.** Calibrating and then
choosing a threshold on the *same* rows would let the threshold overfit the calibrator.
The validation year is therefore split by **odd and even day-of-year** — calibrate on one
half, pick the threshold on the other. Splitting the year in half by date would have put
the fire season entirely in one part and the monsoon in the other, which would have made
both halves useless for their purpose; the odd/even split keeps each half seasonally
complete.
""")

code("""
from sklearn.frozen import FrozenEstimator

# Both halves span the whole validation year, so neither is seasonally skewed.
va_doy = val.date.dt.dayofyear
cal_mask = (va_doy % 2 == 0).to_numpy()
X_cal, y_cal = X_va[cal_mask], y_va[cal_mask]
X_thr, y_thr_true = X_va[~cal_mask], y_va[~cal_mask]
print(f"calibration half: {len(X_cal):,} rows (prevalence {y_cal.mean():.2%})")
print(f"threshold half  : {len(X_thr):,} rows (prevalence {y_thr_true.mean():.2%})")

def f1_optimal_threshold(y_true, scores):
    grid = np.linspace(.01, .99, 197)
    f1s = [f1_score(y_true, (scores >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))]), float(np.max(f1s))

def topk_predictions(frame, scores, k_frac):
    \"\"\"Alert the top k fraction of cells each DAY (a daily dispatch budget).\"\"\"
    s = pd.Series(np.asarray(scores), index=frame.index)
    out = pd.Series(0, index=frame.index)
    for _, idx in frame.groupby("date").groups.items():
        day = s.loc[idx]
        n = max(1, int(round(k_frac * len(day))))
        out.loc[day.nlargest(n).index] = 1
    return out.to_numpy()

calibrated, operating = {}, {}
print()
for name, model in tuned.items():
    # FrozenEstimator: calibrate the already-fitted model rather than refitting
    # it inside a CV loop. For the stack that would mean refitting three base
    # learners five times over, for no statistical gain here.
    cal = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
    cal.fit(X_cal, y_cal)
    calibrated[name] = cal

    p_thr = cal.predict_proba(X_thr)[:, 1]
    thr, f1_thr = f1_optimal_threshold(y_thr_true, p_thr)
    operating[name] = {"threshold": thr, "val_f1": f1_thr,
                       "brier": brier_score_loss(y_thr_true, p_thr)}
    print(f"{name:20s} threshold={thr:.3f}  val F1={f1_thr:.4f}  "
          f"Brier={operating[name]['brier']:.4f}")

K_FRAC = float(y_va.mean())
print(f"\\ndaily alerting budget k = {K_FRAC:.1%} of cells "
      f"(= validation prevalence, {max(1, round(K_FRAC*len(cells)))} of {len(cells)} cells/night)")
""")

md("""## 3.5 Results on the untouched test set

This is the **only** time the test window is scored. Nothing above was selected using it.
""")

code("""
def evaluate(name, y_true, scores, frame, threshold):
    y_thr = (scores >= threshold).astype(int)
    y_topk = topk_predictions(frame, scores, K_FRAC)
    row = {
        "model": name,
        "ROC-AUC": roc_auc_score(y_true, scores),
        "PR-AUC": average_precision_score(y_true, scores),
        "precision": precision_score(y_true, y_thr, zero_division=0),
        "recall": recall_score(y_true, y_thr, zero_division=0),
        "F1": f1_score(y_true, y_thr, zero_division=0),
        "F1 @top-k": f1_score(y_true, y_topk, zero_division=0),
        "recall @top-k": recall_score(y_true, y_topk, zero_division=0),
    }
    return row, y_thr

results, preds, thr_preds = [], {}, {}

# --- domain baseline: persistence -----------------------------------------
p_persist = test.fire_today.to_numpy(dtype=float)
row, _ = evaluate("Persistence (rule)", y_te, p_persist, test, .5)
results.append(row); preds["Persistence (rule)"] = p_persist

# --- learned models --------------------------------------------------------
for name, cal in calibrated.items():
    s = cal.predict_proba(X_te)[:, 1]
    row, yhat = evaluate(name, y_te, s, test, operating[name]["threshold"])
    results.append(row); preds[name] = s; thr_preds[name] = yhat

results_df = (pd.DataFrame(results)
              .sort_values("PR-AUC", ascending=False)
              .reset_index(drop=True))
display(results_df.round(4).style
        .background_gradient(cmap="Greens", subset=["ROC-AUC", "PR-AUC", "F1 @top-k"])
        .format({c: "{:.4f}" for c in results_df.columns if c != "model"}))
results_df.to_csv(C.DATA_PROCESSED / "results_test.csv", index=False)
""")

code("""
best_name = results_df.iloc[0]["model"]
best_model = calibrated[best_name]
best_scores = preds[best_name]
baseline_row = results_df[results_df.model == "Logistic Regression"].iloc[0]
persist_row = results_df[results_df.model == "Persistence (rule)"].iloc[0]
best_row = results_df.iloc[0]

print(f"best model by PR-AUC: {best_name}\\n")
print(f"{'':22s} {'ROC-AUC':>9s} {'PR-AUC':>9s} {'F1':>8s} {'F1@top-k':>9s}")
for label, r in [("persistence rule", persist_row),
                 ("LogReg baseline", baseline_row),
                 (f"best: {best_name}", best_row)]:
    print(f"{label:22s} {r['ROC-AUC']:9.4f} {r['PR-AUC']:9.4f} {r['F1']:8.4f} {r['F1 @top-k']:9.4f}")

print(f"\\nlift over persistence : {best_row['ROC-AUC']-persist_row['ROC-AUC']:+.4f} ROC-AUC, "
      f"{best_row['F1 @top-k']-persist_row['F1 @top-k']:+.4f} F1@top-k")
print(f"lift over LogReg      : {best_row['ROC-AUC']-baseline_row['ROC-AUC']:+.4f} ROC-AUC, "
      f"{best_row['PR-AUC']-baseline_row['PR-AUC']:+.4f} PR-AUC")
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
palette = sns.color_palette("husl", len(preds))

for (name, s), colour in zip(preds.items(), palette):
    fpr, tpr, _ = roc_curve(y_te, s)
    axes[0].plot(fpr, tpr, lw=1.9, color=colour,
                 label=f"{name} ({roc_auc_score(y_te, s):.3f})")
    pr, rc, _ = precision_recall_curve(y_te, s)
    axes[1].plot(rc, pr, lw=1.9, color=colour,
                 label=f"{name} ({average_precision_score(y_te, s):.3f})")

axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=.5)
axes[0].set(title="ROC — test window", xlabel="false positive rate", ylabel="true positive rate")
axes[0].legend(fontsize=8, loc="lower right")
axes[1].axhline(y_te.mean(), color="k", ls="--", lw=1, alpha=.5)
axes[1].set(title="Precision–Recall — test window", xlabel="recall", ylabel="precision")
axes[1].legend(fontsize=8, loc="upper right")
plt.suptitle("Model comparison on the untouched test set", y=1.02, fontsize=13)
plt.tight_layout(); savefig("06_roc_pr"); plt.show()
""")

code("""
show = ["Persistence (rule)", "Logistic Regression", "Random Forest", "XGBoost", "Stacking"]
show = [s for s in show if s in preds]
fig, axes = plt.subplots(1, len(show), figsize=(3.5 * len(show), 3.6))
for ax, name in zip(np.atleast_1d(axes), show):
    yhat = (preds[name] >= .5).astype(int) if name == "Persistence (rule)" else thr_preds[name]
    cm = confusion_matrix(y_te, yhat)
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["no fire", "fire"], yticklabels=["no fire", "fire"])
    ax.set(title=f"{name}\\nF1={f1_score(y_te, yhat, zero_division=0):.3f}",
           xlabel="predicted", ylabel="actual" if ax is np.atleast_1d(axes)[0] else "")
plt.suptitle("Confusion matrices at each model's own operating point", y=1.06)
plt.tight_layout(); savefig("07_confusion"); plt.show()
""")

md("""## 3.6 Does the ensemble actually beat the baseline?

Read against the operational question rather than a single headline number.
""")

code("""
comp = results_df.set_index("model")
metrics = ["ROC-AUC", "PR-AUC", "F1", "F1 @top-k", "recall @top-k"]
fig, ax = plt.subplots(figsize=(11, 4.6))
comp[metrics].plot(kind="bar", ax=ax, width=.8, colormap="viridis")
ax.set(title="All models, all metrics — untouched test set", ylabel="score", xlabel="")
ax.legend(fontsize=8, ncol=5); ax.tick_params(axis="x", rotation=20)
plt.tight_layout(); savefig("08_model_comparison"); plt.show()

ens = [m for m in ["Random Forest", "XGBoost", "LightGBM", "Stacking", "Voting (soft)"] if m in comp.index]
print("verdict")
print("-" * 68)
for metric in metrics:
    winner = comp[metric].idxmax()
    lead_ens = comp.loc[ens, metric].max()
    print(f"  {metric:15s} best = {winner:20s} ({comp.loc[winner, metric]:.4f})"
          f"   best ensemble = {lead_ens:.4f}")
""")

md("""## 3.7 Distribution-shift stress test

A single pooled score hides that monsoon months are trivially negative and that the
model's real work happens in the pre-monsoon season. It also hides how much performance
depends on the prevalence of the year being scored — the drift visible back in §2.4(b).

Both are measured here, because "the model got 0.9" is not a deployable statement.
""")

code("""
season_rows = []
for label, mask in [("fire season (Feb–Jun)", test.is_fire_season == 1),
                    ("off season (Jul–Jan)",  test.is_fire_season == 0)]:
    idx = mask.to_numpy()
    if y_te[idx].nunique() < 2:
        season_rows.append({"window": label, "cell-days": int(idx.sum()),
                            "prevalence": y_te[idx].mean(), "ROC-AUC": np.nan,
                            "PR-AUC": np.nan, "recall @top-k": np.nan})
        continue
    s = best_scores[idx]
    yk = topk_predictions(test[idx], s, K_FRAC)
    season_rows.append({
        "window": label, "cell-days": int(idx.sum()), "prevalence": y_te[idx].mean(),
        "ROC-AUC": roc_auc_score(y_te[idx], s),
        "PR-AUC": average_precision_score(y_te[idx], s),
        "recall @top-k": recall_score(y_te[idx], yk, zero_division=0)})

season_df = pd.DataFrame(season_rows)
display(season_df.round(4))
print(f"Best model = {best_name}. The off-season row is near-trivial; the fire-season row")
print("is the number that actually matters operationally.")
""")

# ==========================================================================
# Q4
# ==========================================================================
md("""---
# §4 · Model Explainability and Ethics  <span style="float:right">Q4 — 4 marks · CO3, CO5 / L5</span>

## 4.1 Global explanation — what drives the model overall

SHAP is applied to **the best model**, whichever that turned out to be, so that this
section and §3's results describe the same thing. Explaining a different, better-looking
model than the one actually selected would be a subtle form of dishonesty.

The explainer is chosen to match the model family — `TreeExplainer` for the tree
ensembles, `LinearExplainer` for the linear baseline — and the calibration wrapper is
unwrapped so SHAP sees the underlying estimator. A `permutation_importance` fallback is
coded in so the section degrades gracefully rather than failing.
""")

code("""
import shap
from sklearn.inspection import permutation_importance

# Explain the model that actually won, not a more convenient one.
explained_name = best_name
explained_pipe = tuned[explained_name]

sample = test.sample(min(3000, len(test)), random_state=RNG)
use_shap, sv, X_shap = True, None, None

try:
    if hasattr(explained_pipe, "named_steps"):
        inner = explained_pipe.named_steps["clf"]
        pre = Pipeline([s for s in explained_pipe.steps if s[0] != "clf"])
        X_shap = pd.DataFrame(pre.transform(sample[FEATURES]),
                              columns=FEATURES, index=sample.index)
    else:
        raise TypeError(f"{explained_name} is a composite ensemble, not a single pipeline")

    if isinstance(inner, LogisticRegression):
        explainer = shap.LinearExplainer(inner, X_shap)
        sv = explainer(X_shap)
    else:
        explainer = shap.TreeExplainer(inner)
        sv = explainer(X_shap)
        if np.asarray(sv.values).ndim == 3:      # sklearn RF: (n, features, classes)
            sv = sv[..., 1]
    print(f"SHAP ok on {explained_name} "
          f"({type(explainer).__name__}): {np.asarray(sv.values).shape}")
except Exception as exc:
    use_shap = False
    print(f"SHAP unavailable for {explained_name} ({type(exc).__name__}: {exc})")
    print("falling back to permutation importance, which is model-agnostic.")
""")

code("""
if use_shap:
    plt.figure()
    shap.plots.beeswarm(sv, max_display=18, show=False)
    plt.title(f"SHAP — global feature effects ({explained_name})", pad=16)
    savefig("09_shap_beeswarm"); plt.show()

    plt.figure()
    shap.plots.bar(sv, max_display=18, show=False)
    plt.title(f"Mean |SHAP| — feature importance ({explained_name})", pad=16)
    savefig("10_shap_bar"); plt.show()

    importance = (pd.Series(np.abs(np.asarray(sv.values)).mean(0), index=FEATURES)
                  .sort_values(ascending=False))
else:
    perm = permutation_importance(explained_pipe, X_te, y_te, n_repeats=5,
                                  random_state=RNG, scoring="average_precision", n_jobs=-1)
    importance = (pd.Series(perm.importances_mean, index=FEATURES)
                  .sort_values(ascending=False))
    plt.figure(figsize=(8, 7))
    importance.head(18)[::-1].plot(kind="barh", color="#0f766e")
    plt.title(f"Permutation importance, drop in PR-AUC ({explained_name})")
    savefig("09_permutation_importance"); plt.show()

print("top 12 drivers:")
print(importance.head(12).round(4).to_string())
""")

code("""
# A second, model-agnostic view. Permutation importance measures what the model
# actually *relies on* for its score, which can differ from mean |SHAP| -- most
# obviously when features are collinear, and the fire-history and drought blocks
# here are heavily collinear by construction.
perm = permutation_importance(explained_pipe, X_te, y_te, n_repeats=5,
                              random_state=RNG, scoring="average_precision", n_jobs=-1)
perm_imp = (pd.Series(perm.importances_mean, index=FEATURES)
            .sort_values(ascending=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
importance.head(15)[::-1].plot(kind="barh", ax=axes[0], color="#7c3aed")
axes[0].set(title="Mean |SHAP| (attribution)", xlabel="mean |SHAP|")
perm_imp.head(15)[::-1].plot(kind="barh", ax=axes[1], color="#0f766e")
axes[1].set(title="Permutation importance (reliance)", xlabel="drop in PR-AUC")
plt.suptitle(f"Two views of what drives {explained_name}", y=1.01)
plt.tight_layout(); savefig("10b_importance_comparison"); plt.show()
""")

md("""### Reading the global explanation in domain language

Read against what was actually measured, not against what the framing in §1.5 predicted —
because on one point the data disagrees with the prior, and that is worth saying out loud.

- **Spatial spread and recent fire history dominate**, by a clear margin:
  `neighbour_fires_7d`, `neighbour_fires`, `fire_count_15d`, `fire_count_30d`,
  `fire_count_3d`. Fires burn for days, and ignition pressure — people, grazing, land use —
  persists in a place. In domain terms: *what is burning next door tonight is the single
  strongest statement about what burns here tomorrow.* This is also precisely why the
  persistence rule is a respectable baseline.
- **Today's humidity is the strongest weather variable**, and the beeswarm shows the
  physically correct direction: high `relative_humidity_2m_min` (red) pushes risk down,
  low humidity pushes it up. Same for `precipitation_sum`.
- **The accumulated-dryness terms rank *below* their same-day counterparts.**
  `rhmin_mean_15d` sits below same-day minimum humidity, and `precip_sum_30d` below
  same-day precipitation. §1.5 argued that fuel-moisture memory would be the decisive
  advantage of a learned model over a same-day threshold rule. **It is not**, at least at
  this grid scale and season. The memory features contribute, but they do not dominate.

That correction matters, because it explains the §3.5 result. If the accumulated terms had
carried the signal, a same-day linear rule should have failed badly — instead Logistic
Regression came within 0.003 PR-AUC of the best boosted model. The consistent story across
both sections is that **the spatial and fire-history engineering did most of the work here,
and the choice of ensemble did comparatively little.**

- **Season and terrain** (`doy_sin/cos`, `elevation`) act as conditioning throughout:
  identical weather means different things in April at 1,200 m and in August at 3,000 m.
""")

md("""## 4.2 Local explanations — one caught fire, and one missed

A hit and a **miss**. The miss is the more valuable of the two: a false negative is an
un-warned village, so understanding *why* the model was confident there would be no fire
is what actually improves the system.
""")

code("""
thr_best = operating[best_name]["threshold"]
yhat_best = (best_scores >= thr_best).astype(int)

tp_idx = np.where((y_te.to_numpy() == 1) & (yhat_best == 1))[0]
fn_idx = np.where((y_te.to_numpy() == 1) & (yhat_best == 0))[0]
print(f"true positives: {len(tp_idx)}   false negatives: {len(fn_idx)}")

def describe(pos, label):
    row = test.iloc[pos]
    print(f"\\n{label}")
    print("-" * 68)
    print(f"  cell {row.cell_lat}, {row.cell_lon}  ({row.elevation:.0f} m)   date {row.date.date()}")
    print(f"  model risk score       : {best_scores[pos]:.3f}   (alert threshold {thr_best:.3f})")
    print(f"  actual: fire tomorrow  : {int(row.y)}")
    print(f"  days since rain        : {row.days_since_rain:.0f}")
    print(f"  30-day rainfall        : {row.precip_sum_30d:.1f} mm")
    print(f"  min RH today           : {row.relative_humidity_2m_min:.0f} %")
    print(f"  max temp today         : {row.temperature_2m_max:.1f} C")
    print(f"  VPD today              : {row.vpd:.2f} kPa")
    print(f"  fires here last 7 days : {row.fire_count_7d:.0f}")
    print(f"  fires next door today  : {row.neighbour_fires:.0f}")

if len(tp_idx): describe(tp_idx[np.argmax(best_scores[tp_idx])], "CAUGHT — highest-confidence true positive")
if len(fn_idx): describe(fn_idx[np.argmin(best_scores[fn_idx])], "MISSED — most confident false negative")
""")

code("""
if use_shap and len(tp_idx) and len(fn_idx):
    pos_in_sample = {int(v): i for i, v in enumerate(sample.index)}

    def waterfall(pos, title, fname):
        gidx = test.index[pos]
        if gidx not in pos_in_sample:
            print(f"({title}: not in SHAP sample, skipped)")
            return
        plt.figure()
        shap.plots.waterfall(sv[pos_in_sample[gidx]], max_display=14, show=False)
        plt.title(title, pad=16)
        savefig(fname); plt.show()

    waterfall(tp_idx[np.argmax(best_scores[tp_idx])],
              "Local explanation — a fire the model CAUGHT", "11_shap_true_positive")
    waterfall(fn_idx[np.argmin(best_scores[fn_idx])],
              "Local explanation — a fire the model MISSED", "12_shap_false_negative")
""")

md("""## 4.3 Error costs: the two mistakes are not symmetric

| | Operational meaning | Who bears it |
|---|---|---|
| **False negative** — fire tomorrow, no alert | A crew is somewhere else. The fire is found late, on a slope, with a slower response. | Hill communities, forest ecology, the crews who then fight a larger fire |
| **False positive** — alert, no fire | A crew is pre-positioned unnecessarily; a night of scarce capacity is spent on a quiet cell. Repeated, it causes **alert fatigue** and the system stops being trusted at all. | The Forest Department; ultimately everyone, when a real alert is ignored |

A false negative is the more damaging *single* error, so the operating point is
deliberately recall-leaning. But false positives are not free: alert fatigue is a genuine
failure mode that destroys a warning system's value more permanently than any single miss.

Which is why the deliverable below is a **curve, not a number**. The threshold is a
**policy decision for the Forest Department** — how much nightly capacity exists, and how
that capacity trades against the fires it will still miss — not something a model should
settle by maximising F1 on its own behalf.
""")

code("""
rows = []
for k in [.05, .10, .15, .20, .30, .40, .50, .65, .80]:
    yk = topk_predictions(test, best_scores, k)
    rows.append({"k": k,
                 "cells alerted/night": max(1, round(k * len(cells))),
                 "precision": precision_score(y_te, yk, zero_division=0),
                 "recall (fires caught)": recall_score(y_te, yk, zero_division=0),
                 "F1": f1_score(y_te, yk, zero_division=0)})
budget = pd.DataFrame(rows)
display(budget.round(3))

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(budget["cells alerted/night"], budget["recall (fires caught)"],
        "o-", lw=2.2, color="#b91c1c", label="recall — share of next-day fires caught")
ax.plot(budget["cells alerted/night"], budget["precision"],
        "s--", lw=2, color="#1d4ed8", label="precision — share of alerts that verify")
ax.set(title=f"Dispatch-budget curve — {best_name}, test window",
       xlabel=f"cells pre-positioned per night (of {len(cells)})", ylabel="rate")
ax.axvline(max(1, round(K_FRAC * len(cells))), color="#6b7280", ls=":",
           label=f"k tuned on validation ({K_FRAC:.0%})")
ax.legend(fontsize=9); ax.grid(alpha=.3)
plt.tight_layout(); savefig("13_dispatch_budget"); plt.show()

print("This curve, not a single threshold, is what to hand a divisional officer:")
print("it answers 'if I can cover N cells tonight, what share of tomorrow's fires")
print("do I catch, and how many of my crews go to a cell that does not burn?'")
print()
print("Note the ceiling effect: in peak season far more cells burn than any realistic")
print("budget can cover, so recall at small k is capped by arithmetic rather than by")
print("the quality of the ranking. That is a resourcing finding, not a model finding.")
""")

md("""## 4.4 Bias, fairness, privacy and uncertainty

**The labels themselves are biased.** This is the most important caveat in the project.
VIIRS provides roughly two overpasses per day, so the training signal systematically
under-represents:

- fires under **cloud cover** — and cloud is not random, it correlates with the humid
  conditions that suppress fire, so the bias is *structured*, not noise;
- fires that ignite and die **between overpasses**;
- **small or understorey** fires below the ~375 m detection floor, which is exactly the
  early-stage fire an early-warning system most wants to catch.

Consequence, stated plainly: **reported recall is optimistic.** Fires the satellite never
saw are scored as correct negatives. The model should be understood as predicting
*satellite-detectable* fire, not fire.

**Geographic and representational limits.** Trained on one Himalayan forest belt between
600 m and 4,000 m. It must not be applied to other fuel types, other terrain, or the
agricultural-burning regime of the plains without retraining and revalidation. Within the
belt, cells were selected by *historical fire activity*, so the least-monitored cells are
also the least represented — a feedback risk worth naming: a system that directs attention
where fire was previously detected can entrench existing blind spots.

**Prevalence drift and model decay.** §2.4(b) and §3.7 show prevalence moving materially
year to year. A frozen model silently degrades. Mitigations: prefer the prevalence-robust
top-k operating point, monitor the realised alert rate against outcomes, and **retrain
before each fire season** rather than on a fixed calendar.

**Uncertainty.** Outputs are isotonically calibrated probabilities, reported as such. A
0.4 means roughly a 40% chance — not "fire". Presenting a calibrated probability with the
dispatch-budget table above is more honest, and more useful, than a bare red/green light.

**Privacy.** No personal data at any stage. Both sources are physical measurements over
land: satellite thermal anomalies and gridded reanalysis weather. Nothing identifies an
individual, household or landholding. Note that fire detections *can* indicate where
people are burning land, which is why outputs are aggregated to ~28 km cells and never
attributed to a parcel or a person.

**Human oversight, and limits on deployment.** This is decision support. It ranks where to
look tonight; a divisional officer decides what to do. It must not be wired to any
automatic action, and must not be used for enforcement or to attribute blame for
ignitions — the data cannot support that inference and using it that way would harm the
communities the system is meant to protect.
""")

# ==========================================================================
# Q5
# ==========================================================================
md("""---
# §5 · Live Demo  <span style="float:right">Q5 — 2 marks · CO5 / L4</span>

## 5.1 Persist the trained pipeline

The artifact stores the calibrated model **together with** its feature order, operating
point and grid metadata. Saving the model alone is how train/serve skew starts.
""")

code("""
import joblib, sklearn

artifact = {
    "model": best_model,
    "model_name": best_name,
    "features": FEATURES,
    "threshold": float(operating[best_name]["threshold"]),
    "k_frac": float(K_FRAC),
    "cells": cells.to_dict("records"),
    "train_period": [str(train.date.min().date()), str(train.date.max().date())],
    "test_metrics": results_df[results_df.model == best_name].iloc[0].to_dict(),
    "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__, "xgboost": xgboost.__version__},
    "random_state": RNG,
}
path = C.MODELS_DIR / "fire_risk_pipeline.joblib"
joblib.dump(artifact, path)
print(f"saved {path.relative_to(C.ROOT)}  ({path.stat().st_size/1e6:.1f} MB)")
print(f"model={best_name}  threshold={artifact['threshold']:.3f}  features={len(FEATURES)}")
""")

md("""## 5.2 Live prediction on real, current conditions

`src/live.py` calls the same two operational APIs the model was trained on:

- **Open-Meteo forecast API** with `past_days=31`, which supplies exactly the 30-day
  rolling window the drought features need, ending today;
- the **FIRMS 7-day near-real-time feed** for recent fire activity.

It then runs those through **the same `features.build_features()`** used in training —
which is the whole reason that function lives in a shared module.

Two records are scored, because a demo in mid-August would otherwise only ever show a
near-zero risk score:

1. **Live** — a real cell, today. A correct "no meaningful risk, it is monsoon" is a
   genuine result, not a failed demo.
2. **Replayed peak-season day** — a real archived cell-day from the height of the fire
   season, to show the model under the conditions it exists for.
""")

code("""
import importlib, live
importlib.reload(live)

demo_cell = (float(cells.iloc[0].cell_lat), float(cells.iloc[0].cell_lon))
print(f"scoring live conditions for cell {demo_cell} "
      f"({cells.iloc[0].elevation:.0f} m)\\n")

try:
    live_result = live.score_live(demo_cell)
    live.print_report(live_result)
except Exception as exc:
    print(f"live fetch unavailable ({type(exc).__name__}: {exc})")
    print("the replayed record below does not need network access.")
""")

code("""
# Replay the single highest-risk real cell-day in the test window.
peak = test.iloc[int(np.argmax(best_scores))]
peak_score = float(best_scores.max())

print("REPLAYED PEAK-SEASON RECORD (real archived cell-day)")
print("=" * 68)
print(f"  cell                   : {peak.cell_lat}, {peak.cell_lon} ({peak.elevation:.0f} m)")
print(f"  date                   : {peak.date.date()}")
print(f"  days since rain        : {peak.days_since_rain:.0f}")
print(f"  30-day rainfall        : {peak.precip_sum_30d:.1f} mm")
print(f"  max temp / min RH      : {peak.temperature_2m_max:.1f} C / {peak.relative_humidity_2m_min:.0f} %")
print(f"  VPD                    : {peak.vpd:.2f} kPa")
print(f"  fires here last 7 days : {peak.fire_count_7d:.0f}")
print()
print(f"  >> RISK SCORE          : {peak_score:.3f}")
print(f"  >> DECISION            : {'ALERT' if peak_score >= thr_best else 'no alert'} "
      f"(threshold {thr_best:.3f})")
print(f"  >> ACTUAL NEXT DAY     : {'FIRE DETECTED' if peak.y == 1 else 'no fire'}")
""")

md("""## 5.3 Browser demo

```bash
python app.py
```

Opens a Gradio UI where a cell and its conditions can be adjusted directly, showing the
risk score, the alert decision, and the local feature contributions behind it. This is
what the 2:10–3:00 segment of the video should show; the shot list is in
`VIDEO_SCRIPT.md`.

---

# Summary

**What was built.** A next-day forest-fire early-warning model for the western-Himalaya
forest belt, trained on NASA FIRMS active-fire detections and ECMWF ERA5 reanalysis
weather — two systems in operational use, accessed live and without an API key.

**Method.** Leakage-safe feature engineering with an executable leakage probe; a strictly
temporal train/validation/test design; a baseline, a bagging model, two boosting families
and two heterogeneous ensembles, all tuned with `TimeSeriesSplit` and compared once on an
untouched test window; calibrated probabilities with an operating point chosen for a real
dispatch budget rather than for a headline F1.

**Honesty.** The persistence rule a duty officer already uses is evaluated head-to-head
throughout rather than omitted, the leakage inflation from a random split is measured
instead of asserted, and the biases in the satellite labels are treated as a limitation on
what the metrics can mean — not as a footnote.
""")

# ==========================================================================
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (ipykernel)",
                       "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14.3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).parent / "2547158_CIA3_Mission_Earth.ipynb"
out.write_text(json.dumps(notebook, indent=1))
print(f"wrote {out.name}: {len(cells)} cells "
      f"({sum(c['cell_type']=='code' for c in cells)} code, "
      f"{sum(c['cell_type']=='markdown' for c in cells)} markdown)")
