"""
Post-training verification. Run in a CLEAN process after the notebook:

    python src/verify.py

Checks the claims the README makes, rather than trusting them:

  1. every FIRMS year spans January to December (truncated downloads are silent);
  2. the ERA5 panel is a complete, duplicate-free cell x day grid;
  3. no feature can see the future (temporal-truncation probe);
  4. the train/validation/test split is strictly ordered in time;
  5. the saved artifact reloads in a fresh process and scores a record, so the
     demo path cannot suffer train/serve skew;
  6. the artifact carries everything needed to serve: features, threshold, grid.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
import features as F
from download import load_firms, verify_firms_year

PASS, FAIL = "  PASS", "  FAIL"
failures = []


def check(label, condition, detail=""):
    print(f"{PASS if condition else FAIL}  {label}" + (f"  [{detail}]" if detail else ""))
    if not condition:
        failures.append(label)


def main() -> None:
    print("=" * 72)
    print("1. FIRMS archive integrity")
    print("=" * 72)
    for year in C.YEARS:
        ok, msg = verify_firms_year(C.FIRMS_DIR / f"viirs-snpp_{year}_India.csv", year)
        check(f"{year} spans Jan-Dec", ok, msg)

    print()
    print("=" * 72)
    print("2. ERA5 panel completeness")
    print("=" * 72)
    weather = pd.concat(
        [pd.read_csv(p) for p in sorted(C.WEATHER_DIR.glob("era5_*.csv"))],
        ignore_index=True,
    ).rename(columns={"time": "date"})
    weather["date"] = pd.to_datetime(weather["date"])
    weather[["cell_lat", "cell_lon"]] = weather[["cell_lat", "cell_lon"]].round(3)

    n_cells = weather.groupby(["cell_lat", "cell_lon"]).ngroups
    n_days = weather["date"].nunique()
    check("no duplicate (cell, date)",
          not weather.duplicated(["cell_lat", "cell_lon", "date"]).any())
    check("panel is a complete grid", len(weather) == n_cells * n_days,
          f"{n_cells} cells x {n_days} days = {len(weather):,}")

    fire = load_firms()
    panel = F.build_features(weather, fire)
    model_df = F.prepare_modelling_table(panel)
    check("usable rows built", len(model_df) > 0,
          f"{len(model_df):,} rows, {model_df.y.mean():.2%} positive")

    print()
    print("=" * 72)
    print("3. Leakage probe (features cannot see the future)")
    print("=" * 72)
    try:
        F.assert_no_leakage(weather, fire, panel)
        check("no feature changes when the future is removed", True)
    except AssertionError as exc:
        check("no feature changes when the future is removed", False, str(exc)[:90])

    print()
    print("=" * 72)
    print("4. Temporal split ordering")
    print("=" * 72)
    train = model_df[model_df.date <= C.TRAIN_END]
    val = model_df[(model_df.date > C.TRAIN_END) & (model_df.date <= C.VAL_END)]
    test = model_df[model_df.date > C.VAL_END]
    check("train < val", train.date.max() < val.date.min(),
          f"{train.date.max().date()} < {val.date.min().date()}")
    check("val < test", val.date.max() < test.date.min(),
          f"{val.date.max().date()} < {test.date.min().date()}")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"        {name:6s} {len(part):7,} rows  prevalence {part.y.mean():.2%}")

    print()
    print("=" * 72)
    print("5. Artifact reload in a clean process")
    print("=" * 72)
    import joblib
    path = C.MODELS_DIR / "fire_risk_pipeline.joblib"
    if not path.exists():
        check("artifact exists", False, "run the notebook first")
    else:
        art = joblib.load(path)
        check("artifact exists", True, f"{path.stat().st_size/1e6:.1f} MB")
        for key in ("model", "features", "threshold", "cells", "model_name"):
            check(f"artifact carries '{key}'", key in art)

        feats = art["features"]
        check("feature list matches the rebuilt panel",
              set(feats) == set(F.feature_columns(panel)),
              f"{len(feats)} features")

        row = test.iloc[[len(test) // 2]]
        score = float(art["model"].predict_proba(row[feats])[:, 1][0])
        check("artifact scores a record", 0.0 <= score <= 1.0,
              f"score={score:.4f}, threshold={art['threshold']:.3f}")

        # Determinism: the same row must score identically twice.
        again = float(art["model"].predict_proba(row[feats])[:, 1][0])
        check("scoring is deterministic", np.isclose(score, again))

        m = art.get("test_metrics", {})
        if m:
            print(f"\n        reported test metrics for {art['model_name']}:")
            for k in ("ROC-AUC", "PR-AUC", "F1", "F1 @top-k", "recall @top-k"):
                if k in m:
                    print(f"          {k:15s} {float(m[k]):.4f}")

    print()
    print("=" * 72)
    if failures:
        print(f"FAILED {len(failures)} check(s):")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
