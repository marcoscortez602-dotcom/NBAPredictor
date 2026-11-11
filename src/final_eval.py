"""
The final model and the one-time test evaluation.

Refit the blend on train + validation (2021-22 to 2024-25)
before scoring the test season (2025-26) once. This file does three things:

  fit        fit the blend on train + validation and save it
  rehearse   run the exact test code on the VALIDATION season, using a model
             fit on the training seasons only. Safe to run any number of times.
             Use it to check the test code works before the real run.
  test       score the 2025-26 test season ONCE with the saved final model.
             Needs --confirm, and refuses to run a second time (it writes a
             lock file when it finishes).

Run from the project folder, with the src folder on the path (as for the other
scripts):

    python src/final_eval.py fit
    python src/final_eval.py rehearse
    python src/final_eval.py test --confirm

Reads:   data/processed/features_trainval.csv  (fit, rehearse)
         data/processed/features.csv           (test: the only place the test season is read)
         models/ensemble_blend_final.joblib    (test)
Writes:  models/ensemble_blend_final.joblib    (fit)
         results/test_predictions_final.csv, results/test_summary_final.csv,
         results/TEST_RUN_DONE.json            (test)
Do not commit models/ or results/.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from build_spine import usable_rows
from config import PROCESSED_DIR, ROOT, TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from ensemble_model import EnsembleBlend
from modeling_common import (FEATURE_SETS, RESULTS_DIR, TARGET, evaluate,
                             load_table, paired_bootstrap, split)

MODELS_DIR = ROOT / "models"
FINAL_MODEL_PATH = MODELS_DIR / "ensemble_blend_final.joblib"
ALL_FEATURES_PATH = PROCESSED_DIR / "features.csv"
LOCK_PATH = RESULTS_DIR / "TEST_RUN_DONE.json"


# ----------------------------------------------------------------- loading
def clean(df):
    """The same cleaning load_table applies: usable rows, season averages filled
    with the career average, RestDays capped at 10."""
    df = df[usable_rows(df)].copy()
    df["PTS_SeasonAvg"] = df["PTS_SeasonAvg"].fillna(df["PTS_CareerAvg"])
    df["Min_SeasonAvg"] = df["Min_SeasonAvg"].fillna(df["Min_CareerAvg"])
    df["RestDays"] = df["RestDays"].fillna(10).clip(upper=10)
    every_feature = sorted({c for cols in FEATURE_SETS.values() for c in cols})
    missing = df[every_feature].isna().sum()
    if missing.any():
        raise ValueError(f"Unexpected missing values after cleaning:\n{missing[missing > 0]}")
    return df.reset_index(drop=True)


def load_test_table():
    """The cleaned test-season rows. Only this function and the 'test' command
    read the test season; load_table() still refuses it."""
    df = pd.read_csv(ALL_FEATURES_PATH, parse_dates=["GameDate"], dtype={"GameID": str})
    test = df[df["Split"] == "test"]
    if test.empty:
        raise ValueError("No test rows in features.csv. Rebuild it with build_features.py.")
    if set(test["Season"]) != set(TEST_SEASONS):
        raise ValueError(f"Expected test seasons {TEST_SEASONS}, found {sorted(set(test['Season']))}")
    return clean(test)


def check_cleaning_matches():
    """Sanity check: clean() on the raw train+val file must give exactly the same
    rows as load_table(). Run it once; it protects against the two drifting apart."""
    raw = pd.read_csv(PROCESSED_DIR / "features_trainval.csv", parse_dates=["GameDate"],
                      dtype={"GameID": str})
    a = clean(raw)
    b = load_table()
    cols = sorted({c for fs in FEATURE_SETS.values() for c in fs}) + [TARGET, "GameID", "PlayerID"]
    same = a[cols].equals(b[cols])
    print(f"cleaning matches load_table: {same}  ({len(a):,} rows)")
    return same


# ----------------------------------------------------------------- fit
def fit_final(path=FINAL_MODEL_PATH):
    """Fit the blend on train + validation and save it with a small record of
    what it was trained on."""
    df = load_table()                       # train + val only; refuses the test season
    train, val = split(df)
    fit_rows = pd.concat([train, val], ignore_index=True)
    blend = EnsembleBlend().fit(fit_rows)
    meta = {
        "trained_on_seasons": sorted(set(fit_rows["Season"])),
        "n_rows": int(len(fit_rows)),
        "members": list(blend.members),
        "weights": blend.weights,
        "fit_time": datetime.now().isoformat(timespec="seconds"),
    }
    expected = sorted(TRAIN_SEASONS + VAL_SEASONS)
    if meta["trained_on_seasons"] != expected:
        raise ValueError(f"Fit on {meta['trained_on_seasons']}, expected {expected}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": blend, "meta": meta}, path)
    print("saved", path)
    print("trained on", meta["trained_on_seasons"], f"({meta['n_rows']:,} rows)")
    return blend, meta


def load_final(path=FINAL_MODEL_PATH):
    """Load the saved final model and check it was trained on the right seasons."""
    if not Path(path).exists():
        sys.exit(f"No final model at {path}. Run 'python src/final_eval.py fit' first.")
    saved = joblib.load(path)
    meta = saved["meta"]
    if meta["trained_on_seasons"] != sorted(TRAIN_SEASONS + VAL_SEASONS):
        raise ValueError(f"This model was trained on {meta['trained_on_seasons']}")
    return saved["model"], meta


# ----------------------------------------------------------------- scoring
def score(rows, blend, label):
    """Score a blend on a set of rows: blend, each member and the season-average
    baseline, plus a paired bootstrap of the blend against the baseline."""
    pred = blend.predict(rows)
    members = blend.predict_members(rows)
    actual = rows[TARGET]
    table = [{"model": "Blend (equal weights)", **evaluate(actual, pred)}]
    for name in members.columns:
        table.append({"model": name, **evaluate(actual, members[name])})
    table.append({"model": "Season average (no model)", **evaluate(actual, rows["PTS_SeasonAvg"])})
    summary = pd.DataFrame(table)
    summary.insert(0, "rows", label)
    gain, low, high = paired_bootstrap(actual, pred, rows["PTS_SeasonAvg"],
                                       clusters=rows["GameDate"])
    verdict = ("blend clearly better" if low > 0 else
               "baseline clearly better" if high < 0 else "tie")
    boot = {"MAE_gain_vs_baseline": gain, "CI_low": low, "CI_high": high, "verdict": verdict}
    preds = rows[["GameID", "PlayerID", "GameDate"]].copy()
    preds["Actual"] = actual.to_numpy()
    preds["Pred"] = pred
    preds["Baseline"] = rows["PTS_SeasonAvg"].to_numpy()
    for name in members.columns:
        preds[name] = members[name].to_numpy()
    return summary, boot, preds


def print_report(summary, boot):
    print(summary.round(4).to_string(index=False))
    print(f"\nblend vs season average: gain {boot['MAE_gain_vs_baseline']:.4f}, "
          f"95% CI [{boot['CI_low']:.4f}, {boot['CI_high']:.4f}] -> {boot['verdict']}")


def rehearse():
    """Run the test code on the validation season with a train-only model. Writes
    nothing and touches no test data."""
    df = load_table()
    train, val = split(df)
    blend = EnsembleBlend().fit(train)
    summary, boot, _ = score(val, blend, "validation (rehearsal)")
    print("REHEARSAL on the validation season, model fit on the training seasons only\n")
    print_report(summary, boot)
    return summary, boot


def run_test(confirm=False):
    """Score the test season once. Refuses without confirm=True, and refuses to
    run again once TEST_RUN_DONE.json exists."""
    if not confirm:
        sys.exit("Refusing to run: pass --confirm once the team has signed off. "
                 "This scores the 2025-26 test season, and it can only be done once.")
    if LOCK_PATH.exists():
        done = json.loads(LOCK_PATH.read_text())
        sys.exit(f"The test season was already scored on {done['run_at']} "
                 f"(blend MAE {done['blend_MAE']:.4f}). It is not scored twice. "
                 f"Results are in {RESULTS_DIR}.")
    blend, meta = load_final()
    test = load_test_table()
    summary, boot, preds = score(test, blend, "test 2025-26")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_csv(RESULTS_DIR / "test_predictions_final.csv", index=False)
    summary.to_csv(RESULTS_DIR / "test_summary_final.csv", index=False)
    LOCK_PATH.write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "test_rows": int(len(test)),
        "model_trained_on": meta["trained_on_seasons"],
        "blend_MAE": float(summary.loc[0, "MAE"]),
        "baseline_MAE": float(summary.loc[summary["model"] == "Season average (no model)", "MAE"].iloc[0]),
        **boot,
    }, indent=2))
    print(f"TEST SEASON {', '.join(TEST_SEASONS)} ({len(test):,} rows), "
          f"model trained on {', '.join(meta['trained_on_seasons'])}\n")
    print_report(summary, boot)
    print("\nsaved results/test_predictions_final.csv, results/test_summary_final.csv and the lock file.")
    return summary, boot, preds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fit", "rehearse", "test"])
    parser.add_argument("--confirm", action="store_true",
                        help="required for 'test': the team has signed off on the one-time run")
    args = parser.parse_args()
    if args.command == "fit":
        fit_final()
    elif args.command == "rehearse":
        rehearse()
    else:
        run_test(confirm=args.confirm)


if __name__ == "__main__":
    main()