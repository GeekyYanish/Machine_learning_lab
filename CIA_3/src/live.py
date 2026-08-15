"""
Score a real grid cell on today's actual conditions.

This is the demo path, and it deliberately calls the same two operational
services the model was trained on:

  * Open-Meteo forecast API with ``past_days=31`` -- which supplies exactly the
    30-day rolling window the drought features need, ending today;
  * the FIRMS 7-day near-real-time feed, for recent fire activity.

Both are keyless. Crucially, the fetched data is passed through the SAME
``features.build_features`` used for training, so the demo cannot drift away
from what the model actually learned.

One subtlety worth stating: the model uses neighbouring-cell fire activity, so
scoring a single cell in isolation would silently feed it zeros for those
features. Live scoring therefore fetches the target cell *and its eight
neighbours*, exactly reproducing the training-time spatial context.
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np
import pandas as pd
import requests

try:
    from . import config as C
    from . import features as F
except ImportError:
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    import config as C
    import features as F

import joblib


ARTIFACT_PATH = C.MODELS_DIR / "fire_risk_pipeline.joblib"


def load_artifact():
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"{ARTIFACT_PATH} not found -- run the notebook first to train and save it")
    return joblib.load(ARTIFACT_PATH)


def _neighbourhood(cell):
    """The target cell plus its eight neighbours."""
    res = C.GRID_RES
    lat, lon = cell
    return [(round(lat + i * res, 3), round(lon + j * res, 3))
            for i in (-1, 0, 1) for j in (-1, 0, 1)]


def fetch_live_weather(cells, past_days: int = 31) -> pd.DataFrame:
    """Recent daily weather ending today, for each cell.

    ``past_days`` must cover the longest rolling window in features.py (30d).
    """
    resp = requests.get(C.OPENMETEO_FORECAST_URL, params={
        "latitude": ",".join(str(c[0]) for c in cells),
        "longitude": ",".join(str(c[1]) for c in cells),
        "daily": ",".join(C.DAILY_VARS),
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": "UTC",
    }, timeout=120)
    resp.raise_for_status()
    payload = resp.json()
    payload = payload if isinstance(payload, list) else [payload]

    frames = []
    for cell, loc in zip(cells, payload):
        df = pd.DataFrame(loc["daily"]).rename(columns={"time": "date"})
        df["date"] = pd.to_datetime(df["date"])
        df["cell_lat"], df["cell_lon"] = cell
        df["elevation"] = float(loc["elevation"])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def fetch_nrt_fires() -> pd.DataFrame:
    """FIRMS near-real-time detections from the last 7 days.

    Note a deliberate mismatch: training uses the **S-NPP** VIIRS archive, while
    this live feed is **NOAA-20** (J1). Both are VIIRS 375 m products with the
    same detection algorithm and confidence classes, but they are different
    platforms on different overpass times, so recent-fire counts here are not
    strictly identical to what the training labels would have recorded.

    This is the right trade for an operational demo -- NASA has announced that
    S-NPP product delivery ceases in November 2026, so NOAA-20 is the forward
    path, and the near-real-time feed is what gives the demo live data at all.
    It does mean the live fire-history features carry slightly different
    coverage from the trained ones, which is worth stating rather than hiding.
    """
    resp = requests.get(C.FIRMS_NRT_URL, timeout=180)
    resp.raise_for_status()

    from io import StringIO
    df = pd.read_csv(StringIO(resp.text))
    df = df[df["confidence"] != "l"]
    df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
    df = df[df["latitude"].between(C.LAT_MIN, C.LAT_MAX)
            & df["longitude"].between(C.LON_MIN, C.LON_MAX)]
    df["cell_lat"] = F.cell_centre(df["latitude"])
    df["cell_lon"] = F.cell_centre(df["longitude"])
    if "frp" not in df:
        df["frp"] = 1.0
    return df.reset_index(drop=True)


def score_live(cell, artifact=None, as_of=None) -> dict:
    """Fetch today's real conditions for `cell` and return the risk assessment."""
    artifact = artifact or load_artifact()
    cells = _neighbourhood(tuple(cell))

    weather = fetch_live_weather(cells)
    try:
        fires = fetch_nrt_fires()
    except Exception as exc:                      # demo must survive a feed outage
        print(f"  (NRT fire feed unavailable: {type(exc).__name__}; assuming no recent fires)")
        fires = pd.DataFrame(columns=["cell_lat", "cell_lon", "acq_date", "frp"])

    panel = F.build_features(weather, fires, with_target=False)

    as_of = pd.Timestamp(as_of) if as_of else panel["date"].max()
    row = panel[(panel["cell_lat"] == round(cell[0], 3))
                & (panel["cell_lon"] == round(cell[1], 3))
                & (panel["date"] == as_of)]
    if row.empty:
        raise RuntimeError(f"no live record for cell {cell} on {as_of.date()}")

    features = artifact["features"]
    missing = [c for c in features if c not in row.columns]
    if missing:
        raise RuntimeError(f"feature mismatch, missing: {missing[:5]}")

    score = float(artifact["model"].predict_proba(row[features])[:, 1][0])
    threshold = float(artifact["threshold"])

    r = row.iloc[0]
    return {
        "cell": (float(r.cell_lat), float(r.cell_lon)),
        "elevation": float(r.elevation),
        "as_of": as_of.date().isoformat(),
        "for_date": (as_of + pd.Timedelta(days=1)).date().isoformat(),
        "score": score,
        "threshold": threshold,
        "alert": score >= threshold,
        "model": artifact["model_name"],
        "drivers": {
            "days since rain": float(r.days_since_rain),
            "30-day rainfall (mm)": float(r.precip_sum_30d),
            "max temp today (C)": float(r.temperature_2m_max),
            "min RH today (%)": float(r.relative_humidity_2m_min),
            "VPD today (kPa)": float(r.vpd),
            "fires here last 7 days": float(r.fire_count_7d),
            "fires next door today": float(r.neighbour_fires),
        },
        "row": row,
    }


def print_report(result: dict) -> None:
    print("LIVE FOREST-FIRE RISK ASSESSMENT")
    print("=" * 68)
    print(f"  cell            : {result['cell'][0]}, {result['cell'][1]} "
          f"({result['elevation']:.0f} m)")
    print(f"  conditions as of: {result['as_of']}  (real, fetched just now)")
    print(f"  forecast for    : {result['for_date']}")
    print(f"  model           : {result['model']}")
    print()
    for k, v in result["drivers"].items():
        print(f"    {k:26s} {v:>8.1f}")
    print()
    print(f"  >> RISK SCORE   : {result['score']:.3f}   (alert threshold {result['threshold']:.3f})")
    print(f"  >> DECISION     : {'*** ALERT ***' if result['alert'] else 'no alert'}")


if __name__ == "__main__":
    cells = pd.read_csv(C.DATA_PROCESSED / "cells.csv")
    target = (float(cells.iloc[0].cell_lat), float(cells.iloc[0].cell_lon))
    print_report(score_live(target))
