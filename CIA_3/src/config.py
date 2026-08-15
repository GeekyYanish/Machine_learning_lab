"""
Shared configuration for the Mission Earth forest-fire early-warning project.

Every magic number the pipeline depends on lives here so that the notebook, the
download script and the Gradio app cannot silently disagree with one another.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
FIRMS_DIR = DATA_RAW / "firms"
WEATHER_DIR = DATA_RAW / "weather"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"

for _d in (FIRMS_DIR, WEATHER_DIR, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Study region: the Uttarakhand / western-Himalaya forest belt.
#
# Chosen because it has a well-defined pre-monsoon (Feb-Jun) forest fire season
# that the Forest Survey of India monitors operationally, and because the
# elevation mask below cleanly separates it from the Punjab/Haryana plains where
# the autumn signal is crop-residue burning rather than forest fire.
# --------------------------------------------------------------------------
LAT_MIN, LAT_MAX = 29.4, 31.6
LON_MIN, LON_MAX = 77.6, 81.2

# Grid resolution in degrees. 0.25 deg ~ 28 km, roughly a forest-division-sized
# alert unit, and coarse enough that a single VIIRS pixel geolocation error
# cannot move a detection into the wrong cell.
GRID_RES = 0.25

# Forest-belt elevation mask (metres). The lower bound drops the Terai/plains
# agricultural belt; the upper bound drops permanent snow and rock above the
# treeline, where there is no fuel to burn.
ELEV_MIN, ELEV_MAX = 600.0, 4000.0

# Number of grid cells to model, taken as the most fire-active cells inside the
# mask. Capped because the Open-Meteo free tier bills roughly
# ceil(n_days / 14) * n_locations weighted calls against a 10,000/day budget.
N_CELLS = 36

# --------------------------------------------------------------------------
# Temporal coverage and splits (all splits are temporal, never random)
# --------------------------------------------------------------------------
YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024]

TRAIN_END = "2022-12-31"   # train: 2018-01-01 .. 2022-12-31
VAL_END = "2023-12-31"     # val:   2023-01-01 .. 2023-12-31  (tuning + threshold)
# test: 2024-01-01 .. 2024-12-31, scored exactly once

# --------------------------------------------------------------------------
# Data source endpoints (both keyless)
# --------------------------------------------------------------------------
FIRMS_ARCHIVE_URL = (
    "https://firms.modaps.eosdis.nasa.gov/data/country/zips/"
    "viirs-snpp_{year}_India.csv"
)
# Near-real-time 7-day feed used by the live demo.
FIRMS_NRT_URL = (
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/"
    "noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_7d.csv"
)
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Daily ERA5 variables. Order matters only for readability; the feature builder
# addresses them by name.
DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_min",
    "wind_speed_10m_max",
    "precipitation_sum",
    "et0_fao_evapotranspiration",
    "shortwave_radiation_sum",
    "dew_point_2m_mean",
]

RANDOM_STATE = 42
