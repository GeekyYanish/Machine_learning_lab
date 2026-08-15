"""
Fetch the two operational data sources this project runs on, and cache them.

  1. NASA FIRMS  - VIIRS S-NPP active-fire detections, yearly India archives.
  2. ECMWF ERA5  - daily weather via the Open-Meteo archive API.

Both are keyless. Everything is cached under data/raw/ so that a second run
makes zero network calls: that is what makes the notebook reproducible, and it
keeps us inside Open-Meteo's free tier.

Two hard-won details are encoded here, both discovered by breaking them first:

  * FIRMS downloads MUST be sequential. Running them in parallel silently
    returns a truncated file -- no error, no short-read exception, just a CSV
    that stops in April. Every download is therefore verified to span January
    to December before it is accepted.

  * Open-Meteo bills roughly ceil(n_days / 14) * n_locations weighted calls
    against a 10,000/day budget, and rejects oversized bursts with HTTP 429.
    Requests are chunked, paced, and retried with exponential backoff; partial
    progress is written to disk after every chunk so an exhausted quota can be
    resumed the next day rather than restarting from scratch.

Usage:
    python src/download.py
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import requests

try:
    from . import config as C
except ImportError:  # running as a script
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    import config as C


# --------------------------------------------------------------------------
# NASA FIRMS
# --------------------------------------------------------------------------
def _firms_path(year: int):
    return C.FIRMS_DIR / f"viirs-snpp_{year}_India.csv"


def verify_firms_year(path, year: int) -> tuple[bool, str]:
    """A FIRMS yearly archive is only usable if it actually spans the year.

    Returns (ok, message). Truncated downloads are the failure mode this
    guards against, and they are silent -- the file parses fine, it just
    stops early.
    """
    if not path.exists():
        return False, "missing"
    try:
        dates = pd.to_datetime(
            pd.read_csv(path, usecols=["acq_date"])["acq_date"], errors="coerce"
        )
    except Exception as exc:
        return False, f"unreadable ({type(exc).__name__})"
    if dates.isna().all():
        return False, "no parseable dates"
    lo, hi = dates.min(), dates.max()
    if lo.year != year or hi.year != year:
        return False, f"wrong year span {lo.date()}..{hi.date()}"
    # Accept only if the file reaches December. A truncated download stops mid-year.
    if hi.month < 12:
        return False, f"TRUNCATED, ends {hi.date()}"
    return True, f"{len(dates):,} detections, {lo.date()} .. {hi.date()}"


def download_firms(years=None, force: bool = False) -> None:
    years = years or C.YEARS
    print("=" * 72)
    print("NASA FIRMS  (VIIRS S-NPP active fire, India yearly archives)")
    print("=" * 72)
    for year in years:
        path = _firms_path(year)
        ok, msg = verify_firms_year(path, year)
        if ok and not force:
            print(f"  {year}  cached    {msg}")
            continue

        url = C.FIRMS_ARCHIVE_URL.format(year=year)
        for attempt in range(1, 4):
            print(f"  {year}  downloading (attempt {attempt}) ...", flush=True)
            try:
                # Sequential + streamed. Never parallelise this.
                with requests.get(url, stream=True, timeout=900) as resp:
                    resp.raise_for_status()
                    tmp = path.with_suffix(".part")
                    with open(tmp, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            fh.write(chunk)
                tmp.replace(path)
            except Exception as exc:
                print(f"         failed: {type(exc).__name__}: {exc}")
                time.sleep(10)
                continue

            ok, msg = verify_firms_year(path, year)
            if ok:
                print(f"         ok        {msg}")
                break
            print(f"         rejected: {msg}")
            path.unlink(missing_ok=True)
            time.sleep(10)
        else:
            raise RuntimeError(f"could not obtain a complete FIRMS archive for {year}")


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------
def cell_centre(x):
    """Map a latitude or longitude onto the centre of its grid cell.

    This is THE canonical binning rule for the whole project. It matters that
    every module uses this one function: defining cell centres as
    ``arange(lo, hi, res) + res/2`` instead produces a grid offset by half a
    cell, which silently matches zero detections to zero cells.
    """
    return np.round(np.floor(np.asarray(x, dtype=float) / C.GRID_RES) * C.GRID_RES
                    + C.GRID_RES / 2, 3)


def load_firms(years=None, region_only: bool = True) -> pd.DataFrame:
    """Load cached FIRMS archives, filtered to vegetation fires we trust."""
    years = years or C.YEARS
    frames = []
    for year in years:
        path = _firms_path(year)
        ok, msg = verify_firms_year(path, year)
        if not ok:
            raise RuntimeError(f"FIRMS {year} not usable ({msg}); run download_firms()")
        df = pd.read_csv(
            path,
            usecols=["latitude", "longitude", "acq_date", "acq_time",
                     "confidence", "type", "frp"],
        )
        # type 0 = presumed vegetation fire. 1 = active volcano, 2 = other
        # static land source (gas flares, industry), 3 = offshore. Only 0 is
        # the phenomenon we are forecasting.
        df = df[df["type"] == 0]
        # Low-confidence hotspots are the dominant false-positive source in
        # VIIRS; dropping them trades a little recall for much cleaner labels.
        df = df[df["confidence"] != "l"]
        df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
        frames.append(df)

    fire = pd.concat(frames, ignore_index=True)
    if region_only:
        fire = fire[
            fire["latitude"].between(C.LAT_MIN, C.LAT_MAX)
            & fire["longitude"].between(C.LON_MIN, C.LON_MAX)
        ]
    fire["cell_lat"] = cell_centre(fire["latitude"])
    fire["cell_lon"] = cell_centre(fire["longitude"])
    return fire.reset_index(drop=True)


def candidate_cells() -> list[tuple[float, float]]:
    """Every grid cell centre inside the study bounding box."""
    lats = np.unique(cell_centre(np.arange(C.LAT_MIN, C.LAT_MAX, C.GRID_RES / 2)))
    lons = np.unique(cell_centre(np.arange(C.LON_MIN, C.LON_MAX, C.GRID_RES / 2)))
    return [(float(a), float(o)) for a in lats for o in lons]


# --------------------------------------------------------------------------
# Open-Meteo (ERA5)
# --------------------------------------------------------------------------
def _openmeteo_get(params: dict, url: str | None = None, max_attempts: int = 8):
    """GET with exponential backoff on 429 / transient errors."""
    url = url or C.OPENMETEO_ARCHIVE_URL
    delay = 20.0
    for attempt in range(1, max_attempts + 1):
        resp = requests.get(url, params=params, timeout=300)
        if resp.status_code == 200:
            payload = resp.json()
            return payload if isinstance(payload, list) else [payload]
        if resp.status_code == 429:
            # Distinguish "slow down" from "daily quota exhausted": the latter
            # is not worth 8 retries, so surface it clearly.
            body = resp.text[:200].replace("\n", " ")
            print(f"      429 (attempt {attempt}/{max_attempts}) {body}", flush=True)
            if "daily" in body.lower():
                raise QuotaExhausted(body)
            time.sleep(delay)
            delay = min(delay * 1.6, 180)
            continue
        resp.raise_for_status()
    raise RuntimeError("Open-Meteo: exhausted retries")


class QuotaExhausted(RuntimeError):
    """Open-Meteo daily free-tier budget is spent; resume tomorrow."""


def fetch_elevations(cells) -> dict:
    """Cell elevations, which Open-Meteo returns for free with any query.

    Used to build the forest-belt mask, and kept as a model feature.
    """
    cache = C.WEATHER_DIR / "elevations.json"
    if cache.exists():
        raw = json.loads(cache.read_text())
        return {tuple(map(float, k.split("|"))): v for k, v in raw.items()}

    print("  fetching cell elevations ...", flush=True)
    out = {}
    for i in range(0, len(cells), 60):
        chunk = cells[i:i + 60]
        payload = _openmeteo_get({
            "latitude": ",".join(str(c[0]) for c in chunk),
            "longitude": ",".join(str(c[1]) for c in chunk),
            "start_date": "2024-01-01", "end_date": "2024-01-01",
            "daily": "temperature_2m_max", "timezone": "UTC",
        })
        for cell, loc in zip(chunk, payload):
            out[cell] = float(loc["elevation"])
        time.sleep(3)
    cache.write_text(json.dumps({f"{a}|{o}": v for (a, o), v in out.items()}, indent=1))
    print(f"    {len(out)} cells")
    return out


def select_cells() -> pd.DataFrame:
    """Pick the modelled cells: inside the elevation mask, most fire-active.

    Returns a frame with cell_lat, cell_lon, elevation, n_detections.
    """
    cache = C.DATA_PROCESSED / "cells.csv"
    if cache.exists():
        cached = pd.read_csv(cache)
        # Guard against a stale cache: if N_CELLS was changed in config.py the
        # saved selection no longer matches the configured study design.
        if len(cached) == C.N_CELLS:
            return cached
        print(f"  cells.csv holds {len(cached)} cells but N_CELLS={C.N_CELLS}; reselecting")

    cells = candidate_cells()
    elevations = fetch_elevations(cells)
    in_belt = [c for c in cells if C.ELEV_MIN < elevations[c] < C.ELEV_MAX]
    print(f"  {len(cells)} cells in box -> {len(in_belt)} inside "
          f"{C.ELEV_MIN:.0f}-{C.ELEV_MAX:.0f} m forest belt")

    fire = load_firms()
    belt = set(in_belt)
    mask = [(a, o) in belt for a, o in zip(fire["cell_lat"], fire["cell_lon"])]
    counts = (fire[mask].groupby(["cell_lat", "cell_lon"]).size()
              .sort_values(ascending=False))

    chosen = counts.head(C.N_CELLS)
    out = pd.DataFrame({
        "cell_lat": [i[0] for i in chosen.index],
        "cell_lon": [i[1] for i in chosen.index],
        "n_detections": chosen.to_numpy(),
    })
    out["elevation"] = [elevations[(a, o)] for a, o in
                        zip(out["cell_lat"], out["cell_lon"])]
    out.to_csv(cache, index=False)
    print(f"  selected {len(out)} cells "
          f"({out['n_detections'].sum():,} detections, "
          f"elev {out['elevation'].min():.0f}-{out['elevation'].max():.0f} m)")
    return out


def download_weather(cells_df: pd.DataFrame, chunk_size: int = 3,
                     pause: float = 12.0) -> pd.DataFrame:
    """Daily ERA5 for every modelled cell, cached one cell per file.

    Per-cell caching is deliberate: if the daily quota runs out halfway
    through, everything already fetched survives and the next run resumes.
    """
    start = f"{min(C.YEARS)}-01-01"
    end = f"{max(C.YEARS)}-12-31"
    todo, frames = [], []

    for _, row in cells_df.iterrows():
        cell = (float(row["cell_lat"]), float(row["cell_lon"]))
        path = C.WEATHER_DIR / f"era5_{cell[0]}_{cell[1]}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
        else:
            todo.append(cell)

    print(f"  weather: {len(frames)} cells cached, {len(todo)} to fetch")
    if todo:
        est = int(np.ceil((pd.Timestamp(end) - pd.Timestamp(start)).days / 14)) * len(todo)
        print(f"  estimated weighted API cost ~{est:,} of 10,000/day free budget")

    for i in range(0, len(todo), chunk_size):
        chunk = todo[i:i + chunk_size]
        try:
            payload = _openmeteo_get({
                "latitude": ",".join(str(c[0]) for c in chunk),
                "longitude": ",".join(str(c[1]) for c in chunk),
                "start_date": start, "end_date": end,
                "daily": ",".join(C.DAILY_VARS), "timezone": "UTC",
            })
        except QuotaExhausted as exc:
            print(f"\n  !! Open-Meteo daily quota exhausted: {exc}")
            print("     Cached cells are preserved -- re-run tomorrow to resume.")
            break

        for cell, loc in zip(chunk, payload):
            df = pd.DataFrame(loc["daily"])
            df["cell_lat"], df["cell_lon"] = cell
            df["elevation"] = float(loc["elevation"])
            df.to_csv(C.WEATHER_DIR / f"era5_{cell[0]}_{cell[1]}.csv", index=False)
            frames.append(df)
        done = min(i + chunk_size, len(todo))
        print(f"    {done}/{len(todo)} cells", flush=True)
        time.sleep(pause)

    if not frames:
        raise RuntimeError("no weather data available")
    weather = pd.concat(frames, ignore_index=True)
    weather = weather.rename(columns={"time": "date"})
    weather["date"] = pd.to_datetime(weather["date"])
    return weather


# --------------------------------------------------------------------------
def main() -> None:
    download_firms()

    print()
    print("=" * 72)
    print("Grid selection")
    print("=" * 72)
    cells = select_cells()

    print()
    print("=" * 72)
    print("ECMWF ERA5 via Open-Meteo archive")
    print("=" * 72)
    weather = download_weather(cells)

    n_expected = len(cells)
    n_have = weather.groupby(["cell_lat", "cell_lon"]).ngroups
    print(f"\n  weather rows: {len(weather):,} across {n_have}/{n_expected} cells "
          f"({weather['date'].min().date()} .. {weather['date'].max().date()})")
    if n_have < n_expected:
        print("  incomplete -- re-run to resume once the quota resets.")
        sys.exit(1)
    print("\nAll raw data cached under data/raw/.")


if __name__ == "__main__":
    main()
