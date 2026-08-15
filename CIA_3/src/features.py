"""
Feature engineering for the next-day forest-fire early-warning model.

This module is the single source of truth for how a raw (cell, day) record
becomes a model input. The notebook imports it to build the training table and
the Gradio app imports it to build live records, so the demo cannot silently
drift away from what the model was trained on.

The governing constraint everywhere below: a feature for day D may only use
information observable at the END of day D. The target is whether a fire is
detected on day D+1. Any feature that peeks past that boundary is leakage, and
`assert_no_leakage` is the executable statement of that rule.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

try:
    from . import config as C
except ImportError:
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    import config as C


CELL_KEYS = ["cell_lat", "cell_lon"]

# Columns that identify or label a row rather than describing it. These are
# carried through the pipeline but never handed to a model.
META_COLUMNS = [
    "date", "cell_lat", "cell_lon", "y",
    "n_detections", "frp_sum", "frp_max", "fire_today", "_gap_days",
]

ROLL_WINDOWS = (3, 7, 15, 30)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def cell_centre(x):
    """Canonical grid binning. See download.cell_centre -- kept identical here
    so features.py can be used standalone."""
    return np.round(np.floor(np.asarray(x, dtype=float) / C.GRID_RES) * C.GRID_RES
                    + C.GRID_RES / 2, 3)


def _days_since_rain(precip: pd.Series, threshold: float = 1.0) -> pd.Series:
    """Consecutive days with less than `threshold` mm of rain, counting today.

    A classic fuel-dryness proxy: it is the single most interpretable drought
    signal a forest officer already reasons with.
    """
    out = np.empty(len(precip), dtype=float)
    run = 0
    for i, value in enumerate(precip.to_numpy()):
        run = 0 if (np.isfinite(value) and value >= threshold) else run + 1
        out[i] = run
    return pd.Series(out, index=precip.index)


def _vpd(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    """Vapour pressure deficit (kPa) via the Tetens saturation-vapour formula.

    VPD is the physically meaningful driver of fine-fuel moisture: it combines
    temperature and humidity into the atmosphere's actual drying power, which
    neither variable expresses alone.
    """
    sat = 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))
    return sat * (1.0 - rh_pct / 100.0)


# --------------------------------------------------------------------------
# fire aggregation
# --------------------------------------------------------------------------
def aggregate_fire(fire: pd.DataFrame) -> pd.DataFrame:
    """Collapse individual VIIRS detections to one row per cell-day."""
    agg = (fire.groupby(CELL_KEYS + ["acq_date"])
           .agg(n_detections=("frp", "size"),
                frp_sum=("frp", "sum"),
                frp_max=("frp", "max"))
           .reset_index()
           .rename(columns={"acq_date": "date"}))
    agg["date"] = pd.to_datetime(agg["date"])
    return agg


def _neighbour_activity(panel: pd.DataFrame) -> pd.Series:
    """Fire activity in the 8 surrounding cells on the SAME day.

    Fire spreads across cell boundaries and ignition drivers are regional, so
    what is burning next door today is genuinely predictive of what burns here
    tomorrow -- and it is observable at the end of day D, so it is legal.
    """
    today = panel.set_index(["date", "cell_lat", "cell_lon"])["fire_today"]
    total = pd.Series(0.0, index=panel.index)
    res = C.GRID_RES
    for dlat in (-res, 0.0, res):
        for dlon in (-res, 0.0, res):
            if dlat == 0.0 and dlon == 0.0:
                continue
            key = pd.MultiIndex.from_arrays([
                panel["date"],
                np.round(panel["cell_lat"] + dlat, 3),
                np.round(panel["cell_lon"] + dlon, 3),
            ])
            total = total + today.reindex(key).to_numpy(dtype=float, na_value=0.0)
    return total


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------
def build_features(weather: pd.DataFrame, fire: pd.DataFrame,
                   with_target: bool = True) -> pd.DataFrame:
    """Build the modelling table from cached ERA5 weather and FIRMS detections.

    `weather` is the complete cell x day grid; it is what defines the NEGATIVE
    class, because FIRMS only publishes detections. Every cell-day with no
    matching detection becomes a zero.
    """
    panel = weather.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel[CELL_KEYS] = panel[CELL_KEYS].round(3)

    if len(fire):
        agg = aggregate_fire(fire)
        agg[CELL_KEYS] = agg[CELL_KEYS].round(3)
        panel = panel.merge(agg, on=CELL_KEYS + ["date"], how="left")
    for col in ("n_detections", "frp_sum", "frp_max"):
        if col not in panel:
            panel[col] = 0.0
    panel[["n_detections", "frp_sum", "frp_max"]] = (
        panel[["n_detections", "frp_sum", "frp_max"]].fillna(0.0))

    panel["fire_today"] = (panel["n_detections"] > 0).astype(int)
    panel = panel.sort_values(CELL_KEYS + ["date"]).reset_index(drop=True)
    grouped = panel.groupby(CELL_KEYS, sort=False)

    # ---- target: does a fire appear in this cell TOMORROW ------------------
    if with_target:
        panel["y"] = grouped["fire_today"].shift(-1)
        # Only trust a target when the next row really is the next calendar day.
        panel["_gap_days"] = grouped["date"].diff(-1).dt.days

    # ---- same-day weather --------------------------------------------------
    panel["vpd"] = _vpd(panel["temperature_2m_max"],
                        panel["relative_humidity_2m_min"])
    panel["temp_range"] = (panel["temperature_2m_max"]
                           - panel["temperature_2m_min"])
    panel["is_dry_day"] = (panel["precipitation_sum"] < 1.0).astype(int)

    # ---- drought / fuel dryness -------------------------------------------
    panel["days_since_rain"] = grouped["precipitation_sum"].transform(_days_since_rain)

    for window in ROLL_WINDOWS:
        def roll(col, how):
            return grouped[col].transform(
                lambda s: getattr(s.rolling(window, min_periods=1), how)())

        panel[f"precip_sum_{window}d"] = roll("precipitation_sum", "sum")
        panel[f"tmax_mean_{window}d"] = roll("temperature_2m_max", "mean")
        panel[f"rhmin_mean_{window}d"] = roll("relative_humidity_2m_min", "mean")
        panel[f"vpd_mean_{window}d"] = roll("vpd", "mean")
        panel[f"fire_count_{window}d"] = roll("fire_today", "sum")

    panel["et0_sum_7d"] = grouped["et0_fao_evapotranspiration"].transform(
        lambda s: s.rolling(7, min_periods=1).sum())
    panel["et0_sum_30d"] = grouped["et0_fao_evapotranspiration"].transform(
        lambda s: s.rolling(30, min_periods=1).sum())
    panel["wind_max_7d"] = grouped["wind_speed_10m_max"].transform(
        lambda s: s.rolling(7, min_periods=1).max())
    panel["frp_sum_7d"] = grouped["frp_sum"].transform(
        lambda s: s.rolling(7, min_periods=1).sum())

    # ---- short-memory lags -------------------------------------------------
    for lag in (1, 2, 3):
        panel[f"fire_lag{lag}"] = grouped["fire_today"].shift(lag)
        panel[f"rhmin_lag{lag}"] = grouped["relative_humidity_2m_min"].shift(lag)
        panel[f"precip_lag{lag}"] = grouped["precipitation_sum"].shift(lag)

    # ---- spatial -----------------------------------------------------------
    panel["neighbour_fires"] = _neighbour_activity(panel)
    panel["neighbour_fires_7d"] = (
        panel.groupby(CELL_KEYS, sort=False)["neighbour_fires"]
        .transform(lambda s: s.rolling(7, min_periods=1).sum()))

    # ---- seasonality and location -----------------------------------------
    doy = panel["date"].dt.dayofyear
    panel["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    panel["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    panel["month"] = panel["date"].dt.month
    # Feb-Jun is the pre-monsoon forest fire season in the western Himalaya.
    panel["is_fire_season"] = panel["month"].between(2, 6).astype(int)

    return panel


def feature_columns(panel: pd.DataFrame) -> list[str]:
    """Model input columns: everything that is not metadata or a label."""
    return [c for c in panel.columns if c not in META_COLUMNS]


def prepare_modelling_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose target cannot be trusted, and order them by TIME.

    Two jobs:

    1. A row is only usable if the following row is genuinely the next calendar
       day for the same cell; at a cell's last observation, or across a gap in
       coverage, `shift(-1)` would otherwise silently borrow another period's
       label.

    2. **Sort by date.** `build_features` works cell-major, because the rolling
       and lag features are computed within each cell's own history. But
       `TimeSeriesSplit` splits on *row position*, so handing it a cell-major
       frame silently produces a split by CELL rather than by time -- fold 1
       would be the first few cells' entire 2018-2024 history, not 2018. The
       symptom is subtle: every fold reports the same date range. Sorting by
       date here is what makes the downstream time-series CV actually temporal.
    """
    usable = panel.dropna(subset=["y"])
    usable = usable[usable["_gap_days"] == -1]
    return usable.sort_values(["date"] + CELL_KEYS).reset_index(drop=True)


# --------------------------------------------------------------------------
# leakage guard
# --------------------------------------------------------------------------
def assert_no_leakage(weather: pd.DataFrame, fire: pd.DataFrame,
                      panel: pd.DataFrame, cut_fractions=(0.5, 0.75)) -> None:
    """Executable proof that no feature can see the future.

    Rebuilds every feature from a copy of the raw inputs with **all observations
    after day D deleted**, and requires day D's feature values to come out
    bit-identical to the ones computed with the full history present. A feature
    that peeked forward would change when the future was removed.

    The truncation is purely temporal and keeps every cell, which matters: the
    spatial features (`neighbour_fires`) legitimately depend on other cells, so
    a probe that also sliced down to one cell would report a false positive.
    """
    features = [c for c in feature_columns(panel)]
    dates = np.sort(panel["date"].unique())

    checked = 0
    for frac in cut_fractions:
        cut = pd.Timestamp(dates[int(len(dates) * frac)])

        rebuilt = build_features(
            weather[weather["date"] <= cut],
            fire[fire["acq_date"] <= cut],
            with_target=False,
        )
        after = (rebuilt[rebuilt["date"] == cut]
                 .set_index(CELL_KEYS).sort_index())
        before = (panel[panel["date"] == cut]
                  .set_index(CELL_KEYS).sort_index())
        if after.empty or before.empty:
            continue
        common = after.index.intersection(before.index)
        assert len(common), f"no shared cells at cut {cut.date()}"

        for col in features:
            if col not in after.columns or col not in before.columns:
                continue
            a = pd.to_numeric(after.loc[common, col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(before.loc[common, col], errors="coerce").to_numpy(dtype=float)
            if not np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True):
                bad = int(np.argmax(~np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)))
                raise AssertionError(
                    f"LEAKAGE: '{col}' changed when observations after "
                    f"{cut.date()} were removed (cell {common[bad]}): "
                    f"{b[bad]} with future -> {a[bad]} without")
        checked += 1

    if checked == 0:
        raise AssertionError("leakage probe ran on zero cut dates")
    print(f"  leakage probe passed: {len(features)} features x {checked} cut dates "
          f"x all cells unchanged when future observations are removed")


def assert_temporal_split(train, val, test) -> None:
    """The splits must not overlap in time, in the right order."""
    assert train["date"].max() < val["date"].min(), "train/val overlap"
    assert val["date"].max() < test["date"].min(), "val/test overlap"
    print(f"  temporal split ok: train <= {train['date'].max().date()} < "
          f"val <= {val['date'].max().date()} < test <= {test['date'].max().date()}")
