"""
Shared modeling code, so everyone on the team gets identical rows, features and
metrics. Import this from your own notebook; do not copy the logic into it.

    import sys
    sys.path.append("../src")          # from a notebook in notebooks/
    from modeling_common import *

Typical use:

    df = load_table()
    train, val = split(df)
    results = run_experiments({"LinearRegression": LinearRegression()}, train, val)

Reads:   data/processed/features_trainval.csv  (train + validation seasons only;
         the 2025-26 test season is deliberately not in this file)
Writes:  results/<model>__<feature set>.csv    (validation predictions, one file
         per model and feature set, via save_predictions)
"""
import re
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from build_spine import usable_rows
from config import PROCESSED_DIR, ROOT

TARGET = "BoxPTS"
RESULTS_DIR = ROOT / "results"
TABLE_PATH = PROCESSED_DIR / "features_trainval.csv"

# Everything here is known before the game (built only from earlier games).
FORM_FEATURES = ["IsHome", "RestDays", "GamesBefore",
                 "PTS_SeasonAvg", "PTS_CareerAvg", "PTS_Last5", "PTS_Last10",
                 "Min_SeasonAvg", "Min_Last5", "Min_Last10"]

# The ablation: every model should be run on every one of these sets. Comparing
# a model with and without the P-Delta columns is how we answer whether
# the matchup feature adds information.
FEATURE_SETS = {
    "form only": FORM_FEATURES,
    "+v1": FORM_FEATURES + ["PDelta_v1", "coverage"],
    "+v2": FORM_FEATURES + ["PDelta_v2", "coverage"],
    "+both": FORM_FEATURES + ["PDelta_v1", "PDelta_v2", "coverage"],
    "+both +exposure": FORM_FEATURES + ["PDelta_v1", "PDelta_v2", "coverage",
                                         "PairMinWtd"],
}


def load_table(path=TABLE_PATH):
    """
    Load the shared modeling table: the usable rows only, with small gaps filled.

    Keeps rows with at least 10 earlier games and a recent minutes average of at
    least MIN_MPG (the usable_rows rule in build_spine.py). Fills the season
    averages on a season's first games with the career average, and caps
    RestDays at 10 (long injury layoffs are extreme values).

    Raises an error if the file contains the test season, so the held-out data
    can never be used by accident.
    """
    df = pd.read_csv(path, parse_dates=["GameDate"], dtype={"GameID": str})
    if "test" in set(df["Split"]):
        raise ValueError("This file contains the test season. Use "
                         "features_trainval.csv, and leave the test season alone "
                         "until the final evaluation.")
    df = df[usable_rows(df)].copy()
    df["PTS_SeasonAvg"] = df["PTS_SeasonAvg"].fillna(df["PTS_CareerAvg"])
    df["Min_SeasonAvg"] = df["Min_SeasonAvg"].fillna(df["Min_CareerAvg"])
    df["RestDays"] = df["RestDays"].fillna(10).clip(upper=10)

    every_feature = sorted({c for cols in FEATURE_SETS.values() for c in cols})
    missing = df[every_feature].isna().sum()
    if missing.any():
        raise ValueError(f"Unexpected missing values after cleaning:\n{missing[missing > 0]}")
    return df.reset_index(drop=True)


def split(df):
    """Return (train, val) using the Split column: train = 2021-22 to 2023-24, val = 2024-25."""
    return df[df["Split"] == "train"], df[df["Split"] == "val"]


def evaluate(y_true, y_pred):
    """MAE, RMSE and R-squared for a set of predictions."""
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred)}


def baseline_results(train, val):
    """The no-model reference rows: predict each player's season-to-date average."""
    rows = []
    for name, part in [("train", train), ("val", val)]:
        rows.append({"model": "season average (no model)", "features": "-",
                     "split": name, **evaluate(part[TARGET], part["PTS_SeasonAvg"])})
    return pd.DataFrame(rows)


def save_predictions(val, preds, model_name, feature_set, results_dir=RESULTS_DIR):
    """
    Save validation predictions, one row per player-game, so everyone's models
    can be compared on exactly the same rows (and used in paired_bootstrap).
    Columns: GameID, PlayerID, GameDate, Actual, Pred, Model, FeatureSet.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    out = val[["GameID", "PlayerID", "GameDate"]].copy()
    out["Actual"] = val[TARGET].to_numpy()
    out["Pred"] = np.asarray(preds)
    out["Model"] = model_name
    out["FeatureSet"] = feature_set
    safe = lambda s: re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    path = results_dir / f"{safe(model_name)}__{safe(feature_set)}.csv"
    out.to_csv(path, index=False)
    return path


def load_predictions(path):
    """Read a predictions file saved by save_predictions (keeps GameID as text,
    so leading zeros survive and files from different people merge correctly)."""
    return pd.read_csv(path, parse_dates=["GameDate"], dtype={"GameID": str})


def run_experiments(models, train, val, feature_sets=FEATURE_SETS, save=True):
    """
    Fit every model on every feature set using the TRAIN rows, score on train and
    validation, and (by default) save the validation predictions.

    Args:
        models: dict of name -> unfitted scikit-learn model. Each is cloned for
            every feature set, so fits never carry over between runs.
        train, val: the tables from split().
        feature_sets: dict of name -> list of columns (default FEATURE_SETS).
        save: write validation predictions to results/ with save_predictions.
    Returns:
        A DataFrame with one row per model, feature set and split (train / val)
        holding MAE, RMSE and R2. Compare the 'val' rows.
    """
    rows = []
    for set_name, cols in feature_sets.items():
        for model_name, model in models.items():
            fitted = clone(model).fit(train[cols], train[TARGET])
            for split_name, part in [("train", train), ("val", val)]:
                pred = fitted.predict(part[cols])
                rows.append({"model": model_name, "features": set_name,
                             "split": split_name, **evaluate(part[TARGET], pred)})
                if save and split_name == "val":
                    save_predictions(val, pred, model_name, set_name)
    return pd.DataFrame(rows)


def paired_bootstrap(actual, pred_a, pred_b, clusters, n_boot=2000, seed=0):
    """
    Is model A really better than model B, or is the gap noise?

    Compares absolute errors on the SAME rows. Rows from the same day (or game)
    are not independent, so whole clusters are resampled together.

    Args:
        actual, pred_a, pred_b: aligned arrays (same rows, same order).
        clusters: one label per row, for example GameDate.
    Returns:
        (mean_diff, low, high): the average of |error B| - |error A|, with a 95%
        interval. Positive means A is more accurate. If the interval includes 0,
        the gap could be noise.
    """
    diff = np.abs(np.asarray(actual) - np.asarray(pred_b)) \
         - np.abs(np.asarray(actual) - np.asarray(pred_a))
    grouped = pd.DataFrame({"d": diff, "c": np.asarray(clusters)}).groupby("c")["d"]
    sums, counts = grouped.sum().to_numpy(), grouped.count().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(diff.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))