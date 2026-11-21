"""
Prediction ranges: "he will probably score between 14 and 31" instead of one number.

How it works (conformalized quantile regression):
  1. Two LightGBM models learn the 10th and 90th percentile of a player's points
     from the same features the blend uses. Players who score a lot also vary a
     lot, so the range is wider for stars than for bench players.
  2. A correction is measured on one season the models never trained on: the
     amount the range must be widened (or can be narrowed) so that 80% of that
     season's actual games land inside it.
  3. The range is also stretched, if needed, to include the blend's point
     prediction, and never goes below 0.

The honest check is `check`: it runs the exact same procedure one season earlier
and counts how often the 2024-25 validation games land inside their ranges.

Commands:
    python src/prediction_ranges.py check    # coverage on the validation season; saves nothing
    python src/prediction_ranges.py fit      # fits the final range model; saves models/range_model_final.joblib
    python src/prediction_ranges.py test-coverage   # AFTER the points test run: how the ranges did on 2025-26; saves nothing

In code:
    from prediction_ranges import load_range_model
    rm, meta = load_range_model()
    low, high = rm.predict_range(row_df, point=blend_prediction)

The test season is never read here (load_table refuses it). Its coverage is
measured once, after the final test run.

Reads:   data/processed/features_trainval.csv (through load_table)
Writes:  models/range_model_final.joblib      (fit only)
"""
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from config import ROOT
from modeling_common import FEATURE_SETS, TARGET, load_table

MODELS_DIR = ROOT / "models"
RANGE_MODEL_PATH = MODELS_DIR / "range_model_final.joblib"
FEATURES = FEATURE_SETS["+both +exposure"]      # every column the blend can use
NOMINAL = 0.80                                  # the range should hold this share of games
LOW_Q, HIGH_Q = (1 - NOMINAL) / 2, 1 - (1 - NOMINAL) / 2


def _quantile_model(alpha):
    return LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=300,
                         learning_rate=0.03, num_leaves=15, max_depth=4,
                         min_child_samples=50, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, random_state=42, n_jobs=-1, verbosity=-1)


class RangeModel:
    """Low and high quantile models plus a correction measured on a held-out season."""

    def fit(self, train, calib, features=None, target=None):
        """train: rows the quantile models learn from. calib: later rows they have
        never seen, used only to measure the correction. features / target default to
        the points setup; rebounds and assists pass their own (stat_models.py)."""
        self.features_ = list(features) if features is not None else list(FEATURES)
        self.target_ = target or TARGET
        self.low_ = _quantile_model(LOW_Q).fit(train[self.features_], train[self.target_])
        self.high_ = _quantile_model(HIGH_Q).fit(train[self.features_], train[self.target_])
        lo, hi = self._raw(calib)
        y = calib[self.target_].to_numpy()
        scores = np.maximum(lo - y, y - hi)          # how far outside the raw range each game fell
        n = len(y)
        level = min(1.0, np.ceil((n + 1) * NOMINAL) / n)
        self.correction_ = float(np.quantile(scores, level, method="higher"))
        return self

    def _raw(self, df):
        cols = getattr(self, "features_", FEATURES)        # older saved models have no features_
        lo = self.low_.predict(df[cols])
        hi = self.high_.predict(df[cols])
        return np.minimum(lo, hi), np.maximum(lo, hi)    # guard against crossing quantiles

    def predict_range(self, df, point=None, corrected=True):
        """(low, high) arrays, one value per row. Pass point= the blend's predictions
        to guarantee the range contains them."""
        lo, hi = self._raw(df)
        if corrected:
            lo, hi = lo - self.correction_, hi + self.correction_
        if point is not None:
            point = np.asarray(point, dtype=float)
            lo, hi = np.minimum(lo, point), np.maximum(hi, point)
        lo = np.maximum(lo, 0.0)
        return lo, np.maximum(hi, lo)


def load_range_model(path=RANGE_MODEL_PATH):
    """Returns (RangeModel, meta), or (None, None) when no range model has been fit."""
    path = Path(path)
    if not path.exists():
        return None, None
    saved = joblib.load(path)
    return saved["model"], saved["meta"]


# ------------------------------------------------------------------ checks
def _season_parts(df):
    """(train seasons, validation season) from the Split column."""
    train_seasons = sorted(df.loc[df["Split"] == "train", "Season"].unique())
    val_seasons = sorted(df.loc[df["Split"] == "val", "Season"].unique())
    return train_seasons, val_seasons


def check(verbose=True):
    """Run the procedure one season early and score it on the validation season.
    Fits on the early training seasons, calibrates on the last training season,
    then counts how many validation games land inside their ranges."""
    df = load_table()
    train_seasons, _ = _season_parts(df)
    fit_rows = df[df["Season"].isin(train_seasons[:-1])]
    calib_rows = df[df["Season"] == train_seasons[-1]]
    val = df[df["Split"] == "val"]
    rm = RangeModel().fit(fit_rows, calib_rows)
    low, high = rm.predict_range(val)
    raw_low, raw_high = rm.predict_range(val, corrected=False)
    y = val[TARGET].to_numpy()
    inside = (y >= low) & (y <= high)
    width = high - low
    # fixed band with the same average width, for comparison
    center = val["PTS_SeasonAvg"].to_numpy()
    half = width.mean() / 2
    fixed_inside = np.abs(y - center) <= half

    bands = pd.cut(val["PTS_SeasonAvg"], [-1, 8, 15, 22, 100], labels=["< 8", "8-15", "15-22", "22+"])
    by_band = (pd.DataFrame({"band": bands.to_numpy(), "inside": inside, "width": width})
               .groupby("band", observed=True).agg(games=("inside", "size"),
                                                   coverage=("inside", "mean"), avg_width=("width", "mean")))
    summary = {
        "target": NOMINAL,
        "coverage": float(inside.mean()),
        "coverage_before_correction": float(((y >= raw_low) & (y <= raw_high)).mean()),
        "avg_width": float(width.mean()),
        "fixed_band_coverage_same_width": float(fixed_inside.mean()),
        "correction": rm.correction_,
        "n_val": int(len(val)),
        "fit_seasons": list(train_seasons[:-1]),
        "calibration_season": train_seasons[-1],
        "by_band": by_band,
    }
    if verbose:
        print(f"Range check on {summary['n_val']:,} validation games "
              f"(fit {summary['fit_seasons']}, calibrated on {summary['calibration_season']})")
        print(f"  target coverage          : {NOMINAL:.0%}")
        print(f"  actual coverage          : {summary['coverage']:.1%}")
        print(f"  coverage before correction: {summary['coverage_before_correction']:.1%}")
        print(f"  correction applied       : {rm.correction_:+.2f} points on each side")
        print(f"  average range width      : {summary['avg_width']:.1f} points")
        print(f"  fixed band of that width : {summary['fixed_band_coverage_same_width']:.1%} coverage "
              f"(centered on season average)")
        print("\n  by the player's season scoring average:")
        print(by_band.round(3).to_string())
    return summary


def fit_final(path=RANGE_MODEL_PATH):
    """Fit on the three training seasons, calibrate on the validation season, save."""
    df = load_table()
    train_seasons, val_seasons = _season_parts(df)
    fit_rows = df[df["Season"].isin(train_seasons)]
    calib_rows = df[df["Season"].isin(val_seasons)]
    rm = RangeModel().fit(fit_rows, calib_rows)
    summary = check(verbose=False)
    meta = {
        "nominal": NOMINAL,
        "fit_seasons": list(train_seasons),
        "calibration_season": list(val_seasons),
        "correction": rm.correction_,
        "validation_check_coverage": round(summary["coverage"], 4),
        "validation_check_avg_width": round(summary["avg_width"], 2),
        "fit_time": datetime.now().isoformat(timespec="seconds"),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": rm, "meta": meta}, path)
    print("saved", path)
    print(f"fit on {meta['fit_seasons']}, calibrated on {meta['calibration_season']}")
    print(f"validation check: {meta['validation_check_coverage']:.1%} of games inside the {NOMINAL:.0%} range, "
          f"average width {meta['validation_check_avg_width']} points")
    return rm, meta


def test_coverage():
    """How the points ranges did on the test season. Only allowed after the one-time points
    test has been run (its lock file exists): it adds no new model choices, it just checks the
    already-final ranges against the same test rows and the same final blend. Saves nothing."""
    from final_eval import LOCK_PATH, load_final, load_test_table
    if not Path(LOCK_PATH).exists():
        sys.exit("Run the points test first (python src/final_eval.py test --confirm). "
                 "This check is only for after the one-time test.")
    rm, meta = load_range_model()
    if rm is None:
        sys.exit("No range model. Run: python src/prediction_ranges.py fit")
    blend, _ = load_final()
    test = load_test_table()
    pred = blend.predict(test)
    low, high = rm.predict_range(test, point=pred)
    y = test[TARGET].to_numpy()
    inside = (y >= low) & (y <= high)
    width = high - low
    bands = pd.cut(test["PTS_SeasonAvg"], [-1, 8, 15, 22, 100], labels=["< 8", "8-15", "15-22", "22+"])
    by_band = (pd.DataFrame({"band": bands.to_numpy(), "inside": inside, "width": width})
               .groupby("band", observed=True).agg(games=("inside", "size"), coverage=("inside", "mean"),
                                                   avg_width=("width", "mean")))
    print(f"Points ranges on the test season: {len(test):,} games")
    print(f"  target {NOMINAL:.0%}, actual coverage {inside.mean():.1%}, average width {width.mean():.1f} points")
    print("\n  by the player's season scoring average:")
    print(by_band.round(3).to_string())


def main():
    # Import this file as a module so the saved model refers to prediction_ranges.RangeModel,
    # not __main__.RangeModel (which could not be loaded later).
    import prediction_ranges as me
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check":
        me.check()
    elif cmd == "fit":
        me.fit_final()
    elif cmd == "test-coverage":
        me.test_coverage()
    else:
        sys.exit("Usage: python src/prediction_ranges.py check | fit | test-coverage")


if __name__ == "__main__":
    main()
