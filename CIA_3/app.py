"""
Gradio demo for the Himalayan forest-fire early-warning model.

    python app.py

Two tabs:

  Live      -- fetch today's real conditions for a grid cell from the same two
               operational feeds the model was trained on (Open-Meteo forecast
               API and the FIRMS 7-day near-real-time feed) and score tomorrow.

  What-if   -- start from a real archived cell-day and move the drivers by hand,
               to show how the risk score responds. This is the tab to use on
               camera during the fire season's off-months, when live conditions
               are correctly near-zero.

Both paths run the identical `features.build_features` used in training, so what
is shown here is what the model actually learned.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import gradio as gr

sys.path.insert(0, str(Path(__file__).parent / "src"))

import config as C
import features as F
import live as L
from download import load_firms

ARTIFACT = L.load_artifact()
FEATURES = ARTIFACT["features"]
THRESHOLD = float(ARTIFACT["threshold"])
CELLS = pd.DataFrame(ARTIFACT["cells"])

CELL_CHOICES = [
    f"{r.cell_lat}, {r.cell_lon}  ({r.elevation:.0f} m)"
    for r in CELLS.itertuples()
]


def _parse_cell(label: str):
    lat, rest = label.split(",", 1)
    lon = rest.split("(")[0]
    return float(lat.strip()), float(lon.strip())


# --------------------------------------------------------------------------
# archived panel, built once, for the what-if tab
# --------------------------------------------------------------------------
_PANEL = None


def archived_panel() -> pd.DataFrame:
    global _PANEL
    if _PANEL is None:
        weather = pd.concat(
            [pd.read_csv(p) for p in sorted(C.WEATHER_DIR.glob("era5_*.csv"))],
            ignore_index=True,
        ).rename(columns={"time": "date"})
        weather["date"] = pd.to_datetime(weather["date"])
        weather[["cell_lat", "cell_lon"]] = weather[["cell_lat", "cell_lon"]].round(3)
        _PANEL = F.build_features(weather, load_firms())
    return _PANEL


def _verdict_html(score: float, alert: bool, support: int | None = None) -> str:
    colour = "#b91c1c" if alert else "#15803d"
    label = "ALERT — pre-position a crew" if alert else "No alert"
    pct = int(round(score * 100))

    warning = ""
    if support is not None and support < MIN_SUPPORT:
        warning = f"""
      <div style="border:2px solid #b45309;background:#fffbeb;border-radius:10px;
                  padding:12px 14px;margin-bottom:12px;font-size:13px;color:#7c2d12">
        <b>⚠ Off-manifold — do not trust this score.</b><br>
        Only <b>{support}</b> real cell-days in seven years of record resemble this
        combination of conditions. The model is extrapolating into weather that does
        not occur in this climate (for example, high afternoon humidity after weeks
        without rain), and its output there is not meaningful.
      </div>"""

    return f"""
    <div style="font-family:system-ui,sans-serif">
      {warning}
      <div style="border:2px solid {colour};border-radius:12px;padding:18px 20px">
        <div style="font-size:13px;letter-spacing:.08em;color:#6b7280">
          NEXT-DAY FIRE RISK
        </div>
        <div style="font-size:44px;font-weight:700;color:{colour};line-height:1.1">
          {score:.3f}
        </div>
        <div style="background:#e5e7eb;border-radius:6px;height:10px;margin:10px 0 12px">
          <div style="width:{pct}%;background:{colour};height:10px;border-radius:6px"></div>
        </div>
        <div style="font-size:19px;font-weight:600;color:{colour}">{label}</div>
        <div style="font-size:12px;color:#6b7280;margin-top:6px">
          alert threshold {THRESHOLD:.3f} &middot; model {ARTIFACT['model_name']}
          {f"&middot; {support} similar real cell-days" if support is not None else ""}
        </div>
      </div>
    </div>"""


# Fewer than this many comparable real cell-days means the slider combination is
# outside anything the model was trained on, so its output is extrapolation.
MIN_SUPPORT = 25


def empirical_support(row) -> int:
    """How many real cell-days resemble this record?

    The what-if sliders can be set to physically impossible combinations -- 80%
    afternoon humidity after three weeks without rain, say, which occurs in
    exactly zero of the 7,560 real April cell-days on record. A model asked
    about weather that does not exist will answer confidently and wrongly, so
    the demo measures and reports how much real evidence sits behind a score
    instead of quietly presenting extrapolation as prediction.
    """
    panel = archived_panel()
    r = row.iloc[0]
    similar = panel[
        (panel.month == int(r.month))
        & panel.relative_humidity_2m_min.between(
            r.relative_humidity_2m_min - 10, r.relative_humidity_2m_min + 10)
        & panel.days_since_rain.between(
            max(0.0, r.days_since_rain - 7), r.days_since_rain + 7)
        & panel.temperature_2m_max.between(
            r.temperature_2m_max - 6, r.temperature_2m_max + 6)
    ]
    return int(len(similar))


# --------------------------------------------------------------------------
# Live tab
# --------------------------------------------------------------------------
def run_live(cell_label: str):
    try:
        result = L.score_live(_parse_cell(cell_label), artifact=ARTIFACT)
    except Exception as exc:
        return (f"<div style='color:#b91c1c'>Live fetch failed: "
                f"{type(exc).__name__}: {exc}</div>", pd.DataFrame(), "")

    drivers = pd.DataFrame(
        {"driver": list(result["drivers"]), "value": list(result["drivers"].values())}
    ).round(2)
    note = (f"Conditions observed **{result['as_of']}** · forecast for "
            f"**{result['for_date']}** · fetched live from Open-Meteo (ERA5/IFS) "
            f"and NASA FIRMS.")
    return _verdict_html(result["score"], result["alert"]), drivers, note


# --------------------------------------------------------------------------
# What-if tab
# --------------------------------------------------------------------------
def load_example(cell_label: str, kind: str):
    panel = archived_panel()
    lat, lon = _parse_cell(cell_label)
    sub = panel[(panel.cell_lat == lat) & (panel.cell_lon == lon)].dropna(subset=["y"])
    if sub.empty:
        sub = panel.dropna(subset=["y"])

    if kind == "Peak fire season (high risk)":
        pool = sub[(sub.is_fire_season == 1) & (sub.y == 1)]
        row = (pool.nlargest(1, "days_since_rain") if len(pool) else sub.nlargest(1, "days_since_rain"))
    elif kind == "Monsoon (low risk)":
        pool = sub[sub.month.isin([7, 8, 9])]
        row = (pool.nlargest(1, "precip_sum_30d") if len(pool) else sub.nsmallest(1, "days_since_rain"))
    else:
        row = sub.sample(1, random_state=None)

    r = row.iloc[0]

    def clamp(v, lo, hi):
        return float(min(max(float(v), lo), hi))

    return (clamp(r.days_since_rain, 0, 60), clamp(r.temperature_2m_max, -5, 45),
            clamp(r.relative_humidity_2m_min, 1, 100), clamp(r.wind_speed_10m_max, 0, 60),
            clamp(r.precip_sum_30d, 0, 400), clamp(r.fire_count_7d, 0, 7),
            clamp(r.neighbour_fires, 0, 8), int(r.month),
            f"Loaded real cell-day **{r.date.date()}** at {r.cell_lat}, {r.cell_lon}. "
            f"Actual outcome the next day: "
            f"**{'fire detected' if r.y == 1 else 'no fire'}**.")


HISTORY_DAYS = 45


def synthesize_history(cell, elevation, days_since_rain, tmax, rhmin, wind,
                       precip30, fires7, neighbours, month):
    """Build a coherent 45-day weather + fire history from the slider values.

    Why go to this trouble instead of just overwriting a few columns on a real
    row: the model has 52 features, most of them *derived* (rolling sums, lags,
    neighbourhood activity). Patching only the handful a slider names leaves the
    rest frozen at whatever the seed record happened to contain -- including
    `neighbour_fires_7d`, which is the model's single strongest driver. The
    sliders would then look responsive while the dominant feature sat inert.

    Synthesising a history and passing it through the same
    `features.build_features` used in training makes every derived feature
    internally consistent, and removes a whole class of train/serve skew.
    """
    lat, lon = cell
    res = C.GRID_RES
    neighbourhood = [(round(lat + i * res, 3), round(lon + j * res, 3))
                     for i in (-1, 0, 1) for j in (-1, 0, 1)]

    # A representative date in the chosen month, so seasonality is right.
    today = pd.Timestamp(year=2024, month=int(month), day=15)
    dates = pd.date_range(today - pd.Timedelta(days=HISTORY_DAYS - 1), today, freq="D")

    tmin = tmax - 12.0
    tmean = (tmax + tmin) / 2.0
    # Dew point from temperature and humidity (Magnus form).
    gamma = np.log(max(rhmin, 1.0) / 100.0) + 17.27 * tmean / (237.3 + tmean)
    dew = 237.3 * gamma / (17.27 - gamma)
    # Hargreaves-style reference evapotranspiration, adequate for a what-if.
    et0 = max(0.3, 0.0023 * (tmean + 17.8) * np.sqrt(max(tmax - tmin, 1.0)) * 15.0)
    radiation = 12.0 + 8.0 * np.sin(2 * np.pi * (int(month) - 3) / 12.0)

    # Rainfall. Two constraints have to hold simultaneously:
    #   * the last `days_since_rain` days carry <1 mm, so the feature comes out
    #     equal to the slider rather than to the length of the history;
    #   * the requested 30-day total lands inside the 30-day window where it can
    #     actually show up in `precip_sum_30d`.
    precip = pd.Series(0.0, index=dates)
    dry = int(min(round(days_since_rain), HISTORY_DAYS - 1))

    if dry == 0:
        precip[today] = max(1.5, precip30 / 30.0)
        wet_slots = [d for d in dates if 0 < (today - d).days < 30]
    else:
        boundary = today - pd.Timedelta(days=dry)
        # Days eligible to be wet: at or before the boundary, inside 30 days.
        wet_slots = [d for d in dates if dry <= (today - d).days < 30]
        if not wet_slots:
            wet_slots = [boundary]
        # Guarantee the boundary day is genuinely wet, so days_since_rain == dry.
        precip[boundary] = 1.0

    if precip30 > 0 and wet_slots:
        share = precip30 / len(wet_slots)
        for d in wet_slots:
            precip[d] = max(precip[d], share)

    frames = []
    for c in neighbourhood:
        df = pd.DataFrame({
            "date": dates,
            "temperature_2m_max": tmax,
            "temperature_2m_min": tmin,
            "relative_humidity_2m_min": rhmin,
            "wind_speed_10m_max": wind,
            "precipitation_sum": precip.to_numpy(),
            "et0_fao_evapotranspiration": et0,
            "shortwave_radiation_sum": radiation,
            "dew_point_2m_mean": dew,
        })
        df["cell_lat"], df["cell_lon"] = c
        df["elevation"] = elevation
        frames.append(df)
    weather = pd.concat(frames, ignore_index=True)

    # Fire history: `fires7` of the last seven days burned in THIS cell, and
    # `neighbours` of the eight surrounding cells are burning today.
    records = []
    for k in range(int(round(fires7))):
        records.append({"cell_lat": lat, "cell_lon": lon,
                        "acq_date": today - pd.Timedelta(days=k), "frp": 8.0})
    for c in [n for n in neighbourhood if n != (lat, lon)][:int(round(neighbours))]:
        records.append({"cell_lat": c[0], "cell_lon": c[1],
                        "acq_date": today, "frp": 8.0})
    fire = pd.DataFrame(records, columns=["cell_lat", "cell_lon", "acq_date", "frp"])

    panel = F.build_features(weather, fire, with_target=False)
    row = panel[(panel.cell_lat == round(lat, 3))
                & (panel.cell_lon == round(lon, 3))
                & (panel.date == today)]
    return row


def run_whatif(cell_label, days_since_rain, tmax, rhmin, wind,
               precip30, fires7, neighbours, month):
    lat, lon = _parse_cell(cell_label)
    match = CELLS[(CELLS.cell_lat == lat) & (CELLS.cell_lon == lon)]
    elevation = float(match.elevation.iloc[0]) if len(match) else 1500.0

    row = synthesize_history((lat, lon), elevation, days_since_rain, tmax, rhmin,
                             wind, precip30, fires7, neighbours, month)
    if row.empty:
        return "<div style='color:#b91c1c'>could not build a record</div>", pd.DataFrame()

    score = float(ARTIFACT["model"].predict_proba(row[FEATURES])[:, 1][0])
    support = empirical_support(row)

    # Show the DERIVED features the model actually consumed, not just the slider
    # positions -- that is the difference between a demo and a magic box.
    r = row.iloc[0]
    shown = pd.DataFrame({
        "feature the model saw": [
            "days_since_rain", "precip_sum_30d (mm)", "relative_humidity_2m_min (%)",
            "temperature_2m_max (C)", "vpd (kPa)", "fire_count_7d",
            "fire_count_30d", "neighbour_fires", "neighbour_fires_7d", "month",
        ],
        "value": [
            r.days_since_rain, r.precip_sum_30d, r.relative_humidity_2m_min,
            r.temperature_2m_max, r.vpd, r.fire_count_7d,
            r.fire_count_30d, r.neighbour_fires, r.neighbour_fires_7d, int(r.month),
        ],
    }).round(2)
    return _verdict_html(score, score >= THRESHOLD, support), shown


# --------------------------------------------------------------------------
with gr.Blocks(title="Himalayan Forest-Fire Early Warning") as demo:
    gr.Markdown(f"""
# Himalayan Forest-Fire Early Warning
### Mission Earth · CIA 3 · Register No. 2547158

Predicts whether a **0.25° grid cell** in the western-Himalaya forest belt will record a
VIIRS fire detection **tomorrow**, using only information available at the end of today.

Trained on **NASA FIRMS** active-fire detections and **ECMWF ERA5** reanalysis weather —
both operational systems, both accessed without an API key.
Model: **{ARTIFACT['model_name']}** · trained {ARTIFACT['train_period'][0]} to {ARTIFACT['train_period'][1]}.
""")

    with gr.Tab("Live — score today's real conditions"):
        gr.Markdown(
            "Fetches **today's actual weather** (Open-Meteo, `past_days=31` to fill the "
            "30-day drought window) and **recent real fire detections** (FIRMS 7-day "
            "near-real-time feed), then scores tomorrow.\n\n"
            "*Outside the February–June fire season a near-zero score is the correct "
            "answer — use the What-if tab to see the model under fire-season conditions.*")
        with gr.Row():
            live_cell = gr.Dropdown(CELL_CHOICES, value=CELL_CHOICES[0],
                                    label="Grid cell", scale=3)
            live_btn = gr.Button("Score live conditions", variant="primary", scale=1)
        live_note = gr.Markdown()
        with gr.Row():
            live_out = gr.HTML()
            live_drivers = gr.DataFrame(label="Conditions driving this score",
                                        interactive=False)
        live_btn.click(run_live, [live_cell], [live_out, live_drivers, live_note])

    with gr.Tab("What-if — explore the model"):
        gr.Markdown(
            "Load a **real archived cell-day**, then move the drivers to see how the risk "
            "responds. The sliders synthesise a full 45-day weather and fire history and "
            "push it through the same feature pipeline used in training, so every derived "
            "feature stays consistent.\n\n"
            "*Some slider combinations are physically impossible — 80% afternoon humidity "
            "after three weeks without rain never happens here. The model will still "
            "return a confident score, so the demo counts how many real cell-days resemble "
            "your query and warns when the answer is extrapolation.*")
        with gr.Row():
            wi_cell = gr.Dropdown(CELL_CHOICES, value=CELL_CHOICES[0],
                                  label="Grid cell", scale=2)
            wi_kind = gr.Dropdown(["Peak fire season (high risk)", "Monsoon (low risk)",
                                   "Random day"],
                                  value="Peak fire season (high risk)",
                                  label="Load a real example", scale=2)
            wi_load = gr.Button("Load example", scale=1)
        wi_note = gr.Markdown()

        with gr.Row():
            with gr.Column():
                s_rain = gr.Slider(0, 60, value=20, step=1, label="Days since rain (>1 mm)")
                s_tmax = gr.Slider(-5, 45, value=30, step=.5, label="Max temperature (°C)")
                s_rh = gr.Slider(1, 100, value=20, step=1, label="Minimum relative humidity (%)")
                s_wind = gr.Slider(0, 60, value=12, step=.5, label="Max wind speed (km/h)")
            with gr.Column():
                s_p30 = gr.Slider(0, 400, value=5, step=1, label="30-day cumulative rainfall (mm)")
                s_f7 = gr.Slider(0, 7, value=2, step=1, label="Days with fire here, last 7")
                s_nb = gr.Slider(0, 8, value=1, step=1, label="Neighbouring cells burning today")
                s_month = gr.Slider(1, 12, value=4, step=1, label="Month")

        wi_btn = gr.Button("Predict tomorrow's risk", variant="primary")
        with gr.Row():
            wi_out = gr.HTML()
            wi_tbl = gr.DataFrame(label="Inputs", interactive=False)

        inputs = [wi_cell, s_rain, s_tmax, s_rh, s_wind, s_p30, s_f7, s_nb, s_month]
        wi_load.click(load_example, [wi_cell, wi_kind],
                      [s_rain, s_tmax, s_rh, s_wind, s_p30, s_f7, s_nb, s_month, wi_note])
        wi_btn.click(run_whatif, inputs, [wi_out, wi_tbl])

    gr.Markdown("""
---
**Decision support, not an automated trigger.** The score ranks where to look tonight; a
divisional forest officer decides what to do. "No detection" in the training labels does
not mean "no fire" — VIIRS misses fires under cloud, between overpasses, and below its
375 m resolution — so measured recall is an optimistic estimate of true recall. See
`ETHICS.md`.
""")


if __name__ == "__main__":
    demo.launch()
