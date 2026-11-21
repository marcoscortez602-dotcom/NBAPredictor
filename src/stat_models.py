"""
Rebounds and assists: features, final models, prediction ranges, validation
rehearsal and the one-time test run, one set of files per stat.

What each stat uses (decided from the validation prototype, other_stats_prototype.py):
    rebounds   the player's own form only
    assists    the player's own form PLUS the opponent's assist numbers
               (how many assists the opponent's games produced for them and allowed,
                over their last 10 and last 30 games)
Both are an equal-weight blend of Ridge, LightGBM and shallow gradient boosting, the
same three models as the points blend. As for points, the final blend is refit on
the training plus validation seasons with no re-tuning; validation numbers describe
the train-only fit and the test number will describe the refit model.

Commands (run from the project folder):
    python src/stat_models.py check-rows [rebounds|assists|all]   rebuild 40 real rows the way the agent does; must match
    python src/stat_models.py fit [stat|all]                      fit the final blend(s); saves models/<stat>_blend_final.joblib
    python src/stat_models.py check-ranges [stat|all]             coverage of the 80% ranges on the validation season
    python src/stat_models.py fit-ranges [stat|all]               fit the range model(s); saves models/<stat>_range_final.joblib
    python src/stat_models.py rehearse [stat|all]                 run the exact test-scoring code on VALIDATION; saves nothing
    python src/stat_models.py test <stat|all> --confirm           score the 2025-26 test season ONCE per stat

Each stat has its own test lock (results/TEST_RUN_DONE_<stat>.json), so scoring one
stat never uses up another's single run. The lock is per machine; the team's agreement
is the real control. The points test is separate (final_eval.py) and untouched.

In code:
    from stat_models import load_stat_model, build_stat_row, load_stat_ranges

Reads:   data/raw player logs, data/processed/features_trainval.csv (and features.csv
         for the test command only)
Writes:  models/<stat>_blend_final.joblib, models/<stat>_range_final.joblib,
         results/test_*_<stat>.csv and the lock (test only)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from agent_features import CannotPredict
from build_adjusted_points import load_player_logs_multi
from build_spine import available_seasons
from config import ROOT, TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from ensemble_model import EnsembleBlend, default_members
from modeling_common import RESULTS_DIR, evaluate, load_table, paired_bootstrap, split
from other_stats_prototype import MIN_TEAM_GAMES, player_form, team_form
from prediction_ranges import NOMINAL, RangeModel

MODELS_DIR = ROOT / "models"
STATS = {
    "rebounds": {"target": "BoxREB", "short": "REB", "opponent": False, "unit": "rebounds"},
    "assists": {"target": "BoxAST", "short": "AST", "opponent": True, "unit": "assists"},
}


# ------------------------------------------------------------------ columns and paths
def form_columns(stat):
    s = STATS[stat]["short"]
    return ["IsHome", "RestDays", "GamesBefore", f"{s}_SeasonAvg", f"{s}_CareerAvg", f"{s}_Last5",
            f"{s}_Last10", "Min_SeasonAvg", "Min_Last5", "Min_Last10"]


def opponent_columns(stat):
    s = STATS[stat]["short"]
    return [f"Opp_{s}_for_L10", f"Opp_{s}_for_L30", f"Opp_{s}_allowed_L10", f"Opp_{s}_allowed_L30"]


def feature_columns(stat):
    return form_columns(stat) + (opponent_columns(stat) if STATS[stat]["opponent"] else [])


def model_path(stat):
    return MODELS_DIR / f"{stat}_blend_final.joblib"


def range_path(stat):
    return MODELS_DIR / f"{stat}_range_final.joblib"


def lock_path(stat):
    return RESULTS_DIR / f"TEST_RUN_DONE_{stat}.json"


def _stats_from(arg):
    if arg in (None, "all"):
        return list(STATS)
    if arg not in STATS:
        sys.exit(f"Unknown stat '{arg}'. Use rebounds, assists or all.")
    return [arg]


# ------------------------------------------------------------------ data
def load_logs(include_test=False):
    """Player game logs. By default only the training and validation seasons."""
    keep = set(TRAIN_SEASONS + VAL_SEASONS + (TEST_SEASONS if include_test else []))
    return load_player_logs_multi([s for s in available_seasons() if s in keep])


def build_stat_table(stat, base, logs):
    """Modeling rows for one stat: `base` (cleaned rows from load_table, or the cleaned
    test rows) plus the stat's target and features. Rows with missing history are dropped."""
    cfg = STATS[stat]
    col, s = cfg["target"], cfg["short"]
    df = base
    if col not in df.columns:
        df = df.merge(logs[["GameID", "PlayerID", col]], on=["GameID", "PlayerID"], how="inner",
                      validate="one_to_one")
    own = [f"{s}_SeasonAvg", f"{s}_CareerAvg", f"{s}_Last5", f"{s}_Last10"]
    if any(c not in df.columns for c in own):
        df = df.drop(columns=[c for c in own if c in df.columns]).merge(
            player_form(logs, col), on=["GameID", "PlayerID"], how="left", validate="one_to_one")
    df = df.copy()
    df[f"{s}_SeasonAvg"] = df[f"{s}_SeasonAvg"].fillna(df[f"{s}_CareerAvg"])     # a season's first games
    if cfg["opponent"]:
        opp = team_form(logs, col).rename(columns={"TeamID": "OppTeamID"})
        df = df.merge(opp, on=["GameID", "OppTeamID"], how="left", validate="many_to_one")
    return df.dropna(subset=feature_columns(stat) + [col]).reset_index(drop=True)


# ------------------------------------------------------------------ serving: one upcoming game
def _team_games(fb, col):
    """Team-game totals (what a team produced and allowed), cached on the FeatureBuilder."""
    cache = fb.__dict__.setdefault("_team_games_cache", {})
    if col not in cache:
        tg = (fb.logs.groupby(["GameID", "TeamID"])
              .agg(GameDate=("GameDate", "first"), For=(col, "sum")).reset_index())
        tg = tg[tg.groupby("GameID")["TeamID"].transform("size") == 2]
        other = tg[["GameID", "TeamID", "For"]].rename(columns={"TeamID": "OppT", "For": "Allowed"})
        tg = tg.merge(other, on="GameID")
        cache[col] = tg[tg["TeamID"] != tg["OppT"]].sort_values(["TeamID", "GameDate", "GameID"]).reset_index(drop=True)
    return cache[col]


def build_stat_row(fb, stat, player_id, opponent, date, is_home):
    """The one-row feature frame for this stat: everything fb.build_row gives, plus the
    opponent columns when the stat uses them. Same rules as the training rows."""
    cfg = STATS[stat]
    row = fb.build_row(player_id, opponent, date, is_home)
    if cfg["opponent"]:
        date = pd.Timestamp(date).normalize()
        opp = int(row.iloc[0]["OppTeamID"])
        tg = _team_games(fb, cfg["target"])
        prior = tg[(tg["TeamID"] == opp) & (tg["GameDate"] < date)]
        if len(prior) < MIN_TEAM_GAMES:
            raise CannotPredict(f"The opponent has only {len(prior)} earlier game(s) in our data, "
                                f"too few for its {cfg['unit']} numbers.")
        s = cfg["short"]
        for name, column in (("for", "For"), ("allowed", "Allowed")):
            for window in (10, 30):
                row[f"Opp_{s}_{name}_L{window}"] = float(prior[column].tail(window).mean())
    return row


# ------------------------------------------------------------------ the blend
class StatBlend(EnsembleBlend):
    """Equal-weight blend of the points blend's three models, on one stat's feature list."""

    def __init__(self, stat):
        self.stat = stat
        self.columns = feature_columns(stat)
        self.target = STATS[stat]["target"]
        label = "form + opponent" if STATS[stat]["opponent"] else "form"
        models = [m for m, _ in default_members().values()]
        names = ["Ridge alpha=100", "LightGBM default", "GB shallow"]
        super().__init__(members={n: (m, label) for n, m in zip(names, models)})

    @property
    def needed_columns(self):
        return list(self.columns)

    def member_features(self, name):
        return self.columns

    def fit(self, df):
        self.fitted_ = {n: clone(m).fit(df[self.columns], df[self.target]) for n, (m, _) in self.members.items()}
        return self

    def predict_members(self, df):
        if not self.fitted_:
            raise RuntimeError("Call fit() first")
        return pd.DataFrame({n: self.fitted_[n].predict(df[self.columns]) for n in self.members}, index=df.index)


def _table(stat):
    """Train and validation tables for a stat (never the test season)."""
    df = build_stat_table(stat, load_table(), load_logs())
    return split(df)


def fit_final(stat):
    """Fit on train + validation and save. Also records the train-only validation MAE,
    which the agent quotes as the typical error."""
    s = STATS[stat]["short"]
    train, val = _table(stat)
    target = STATS[stat]["target"]
    check = StatBlend(stat).fit(train)
    val_mae = float(evaluate(val[target], check.predict(val))["MAE"])
    base_mae = float(evaluate(val[target], val[f"{s}_SeasonAvg"])["MAE"])
    rows = pd.concat([train, val], ignore_index=True)
    blend = StatBlend(stat).fit(rows)
    meta = {"stat": stat, "trained_on_seasons": sorted(set(rows["Season"])), "n_rows": int(len(rows)),
            "members": list(blend.members), "weights": blend.weights, "columns": blend.columns,
            "validation_MAE_train_only": round(val_mae, 4), "baseline_MAE": round(base_mae, 4),
            "fit_time": datetime.now().isoformat(timespec="seconds")}
    if meta["trained_on_seasons"] != sorted(TRAIN_SEASONS + VAL_SEASONS):
        raise ValueError(f"Fit on {meta['trained_on_seasons']}, expected {sorted(TRAIN_SEASONS + VAL_SEASONS)}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": blend, "meta": meta}, model_path(stat))
    print(f"[{stat}] saved {model_path(stat)}")
    print(f"[{stat}] trained on {meta['trained_on_seasons']} ({meta['n_rows']:,} rows); "
          f"train-only validation MAE {val_mae:.4f} vs season average {base_mae:.4f}")
    return blend, meta


def load_stat_model(stat, strict=False):
    """(blend, meta) for a stat, or (None, None) if it has not been fit (strict: exit instead)."""
    path = model_path(stat)
    if not path.exists():
        if strict:
            sys.exit(f"No {stat} model at {path}. Run: python src/stat_models.py fit {stat}")
        return None, None
    saved = joblib.load(path)
    if saved["meta"]["trained_on_seasons"] != sorted(TRAIN_SEASONS + VAL_SEASONS):
        raise ValueError(f"The {stat} model was trained on {saved['meta']['trained_on_seasons']}")
    return saved["model"], saved["meta"]


# ------------------------------------------------------------------ ranges
def _fit_ranges_on(stat, fit_rows, calib_rows):
    return RangeModel().fit(fit_rows, calib_rows, features=feature_columns(stat), target=STATS[stat]["target"])


def check_ranges(stat, verbose=True):
    """The range procedure run one season early, scored on the validation season."""
    target, s = STATS[stat]["target"], STATS[stat]["short"]
    train, val = _table(stat)
    seasons = sorted(train["Season"].unique())
    rm = _fit_ranges_on(stat, train[train["Season"].isin(seasons[:-1])], train[train["Season"] == seasons[-1]])
    low, high = rm.predict_range(val)
    raw_low, raw_high = rm.predict_range(val, corrected=False)
    y = val[target].to_numpy()
    inside = (y >= low) & (y <= high)
    width = high - low
    summary = {"coverage": float(inside.mean()),
               "coverage_before_correction": float(((y >= raw_low) & (y <= raw_high)).mean()),
               "avg_width": float(width.mean()), "correction": rm.correction_, "n_val": int(len(val)),
               "fit_seasons": seasons[:-1], "calibration_season": seasons[-1]}
    if verbose:
        print(f"[{stat}] range check on {summary['n_val']:,} validation games "
              f"(fit {seasons[:-1]}, calibrated on {seasons[-1]})")
        print(f"  target {NOMINAL:.0%}, actual coverage {summary['coverage']:.1%} "
              f"(before correction {summary['coverage_before_correction']:.1%}, "
              f"correction {rm.correction_:+.2f}), average width {summary['avg_width']:.1f} {STATS[stat]['unit']}")
        bands = pd.qcut(val[f"{s}_SeasonAvg"], 4, duplicates="drop")
        by = (pd.DataFrame({"band": bands.astype(str).to_numpy(), "inside": inside, "width": width})
              .groupby("band", observed=True).agg(games=("inside", "size"), coverage=("inside", "mean"),
                                                  avg_width=("width", "mean")))
        print("  by the player's season average (quarters):")
        print(by.round(3).to_string())
    return summary, rm


def fit_ranges(stat):
    """Fit on the training seasons, calibrate on the validation season, save."""
    train, val = _table(stat)
    rm = _fit_ranges_on(stat, train, val)
    summary, _ = check_ranges(stat, verbose=False)
    meta = {"stat": stat, "nominal": NOMINAL, "fit_seasons": sorted(train["Season"].unique()),
            "calibration_season": sorted(val["Season"].unique()), "correction": rm.correction_,
            "validation_check_coverage": round(summary["coverage"], 4),
            "validation_check_avg_width": round(summary["avg_width"], 2),
            "fit_time": datetime.now().isoformat(timespec="seconds")}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": rm, "meta": meta}, range_path(stat))
    print(f"[{stat}] saved {range_path(stat)}")
    print(f"[{stat}] validation check: {meta['validation_check_coverage']:.1%} inside the {NOMINAL:.0%} range, "
          f"average width {meta['validation_check_avg_width']} {STATS[stat]['unit']}")
    return rm, meta


def load_stat_ranges(stat):
    """(RangeModel, meta) or (None, None) if the range model has not been fit."""
    path = range_path(stat)
    if not path.exists():
        return None, None
    saved = joblib.load(path)
    return saved["model"], saved["meta"]


# ------------------------------------------------------------------ scoring (rehearsal and test)
def score_rows(rows, blend, stat, label, ranges=None):
    """Blend, each member and the season-average baseline on a set of rows, a paired bootstrap
    of the blend against the baseline, and (if a range model is given) range coverage."""
    target, s = STATS[stat]["target"], STATS[stat]["short"]
    pred = blend.predict(rows)
    members = blend.predict_members(rows)
    actual = rows[target]
    table = [{"model": "Blend (equal weights)", **evaluate(actual, pred)}]
    for n in members.columns:
        table.append({"model": n, **evaluate(actual, members[n])})
    table.append({"model": "Season average (no model)", **evaluate(actual, rows[f"{s}_SeasonAvg"])})
    summary = pd.DataFrame(table)
    summary.insert(0, "rows", label)
    gain, low, high = paired_bootstrap(actual, pred, rows[f"{s}_SeasonAvg"], clusters=rows["GameDate"])
    boot = {"MAE_gain_vs_baseline": gain, "CI_low": low, "CI_high": high,
            "verdict": "blend clearly better" if low > 0 else "baseline clearly better" if high < 0 else "tie"}
    preds = rows[["GameID", "PlayerID", "GameDate"]].copy()
    preds["Actual"] = actual.to_numpy()
    preds["Pred"] = pred
    preds["Baseline"] = rows[f"{s}_SeasonAvg"].to_numpy()
    for n in members.columns:
        preds[n] = members[n].to_numpy()
    if ranges is not None:
        lo, hi = ranges.predict_range(rows, point=pred)
        preds["RangeLow"], preds["RangeHigh"] = lo, hi
        boot["range_coverage"] = float(((actual.to_numpy() >= lo) & (actual.to_numpy() <= hi)).mean())
        boot["range_avg_width"] = float((hi - lo).mean())
    return summary, boot, preds


def _print(stat, summary, boot):
    print(summary.round(4).to_string(index=False))
    print(f"\n[{stat}] blend vs season average: gain {boot['MAE_gain_vs_baseline']:.4f}, "
          f"95% CI [{boot['CI_low']:.4f}, {boot['CI_high']:.4f}] -> {boot['verdict']}")
    if "range_coverage" in boot:
        print(f"[{stat}] {NOMINAL:.0%} range coverage {boot['range_coverage']:.1%}, "
              f"average width {boot['range_avg_width']:.1f} {STATS[stat]['unit']}")


def rehearse(stat):
    """The test-scoring code on the validation season, with a train-only model. Saves nothing."""
    train, val = _table(stat)
    blend = StatBlend(stat).fit(train)
    _, rm = check_ranges(stat, verbose=False)
    summary, boot, _ = score_rows(val, blend, stat, "validation (rehearsal)", ranges=rm)
    print(f"\nREHEARSAL [{stat}] on the validation season, model fit on the training seasons only\n")
    _print(stat, summary, boot)
    return summary, boot


def run_test(stat, confirm=False):
    """Score the test season once for this stat. Refuses without confirm, and refuses to
    run again once this stat's lock file exists."""
    if not confirm:
        sys.exit("Refusing to run: pass --confirm once the team has signed off. This scores the 2025-26 "
                 f"test season for {stat}, and it can only be done once per stat.")
    if lock_path(stat).exists():
        done = json.loads(lock_path(stat).read_text())
        sys.exit(f"The {stat} test was already scored on {done['run_at']} (blend MAE {done['blend_MAE']:.4f}). "
                 f"It is not scored twice. Results are in {RESULTS_DIR}.")
    from final_eval import load_test_table
    blend, meta = load_stat_model(stat, strict=True)
    ranges, _ = load_stat_ranges(stat)
    cleaned = load_test_table()
    test = build_stat_table(stat, cleaned, load_logs(include_test=True))
    dropped = len(cleaned) - len(test)
    summary, boot, preds = score_rows(test, blend, stat, "test 2025-26", ranges=ranges)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_csv(RESULTS_DIR / f"test_predictions_{stat}.csv", index=False)
    summary.to_csv(RESULTS_DIR / f"test_summary_{stat}.csv", index=False)
    lock_path(stat).write_text(json.dumps({
        "stat": stat, "run_at": datetime.now().isoformat(timespec="seconds"), "test_rows": int(len(test)),
        "rows_dropped_missing_history": int(dropped), "model_trained_on": meta["trained_on_seasons"],
        "blend_MAE": float(summary.loc[0, "MAE"]),
        "baseline_MAE": float(summary.loc[summary["model"] == "Season average (no model)", "MAE"].iloc[0]),
        **boot}, indent=2))
    print(f"TEST SEASON {', '.join(TEST_SEASONS)} [{stat}] ({len(test):,} rows, {dropped} dropped for missing history), "
          f"model trained on {', '.join(meta['trained_on_seasons'])}\n")
    _print(stat, summary, boot)
    print(f"\nsaved results/test_predictions_{stat}.csv, results/test_summary_{stat}.csv and the lock file.")
    return summary, boot, preds


# ------------------------------------------------------------------ parity check
def check_rows_match(stat, n=40, seed=0, fb=None):
    """Rebuild n real validation and training rows the way the agent builds a row for an
    upcoming game and compare with the training table. True if every feature matches."""
    from agent_features import FeatureBuilder
    fb = fb or FeatureBuilder()
    train, val = _table(stat)
    sample = pd.concat([train.sample(n // 2, random_state=seed), val.sample(n - n // 2, random_state=seed)])
    cols = feature_columns(stat)
    bad = 0
    for _, t in sample.iterrows():
        mine = build_stat_row(fb, stat, int(t["PlayerID"]), int(t["OppTeamID"]), t["GameDate"], bool(t["IsHome"]))
        if not np.allclose(mine[cols].iloc[0].astype(float).to_numpy(), t[cols].astype(float).to_numpy(), atol=1e-6):
            bad += 1
            diff = (mine[cols].iloc[0].astype(float) - t[cols].astype(float)).abs()
            print(f"  mismatch {t['PlayerID']} {t['GameDate'].date()}: {diff[diff > 1e-6].round(4).to_dict()}")
    print(f"[{stat}] agent rows match the training table: {bad == 0}  ({n - bad} of {n})")
    return bad == 0


# ------------------------------------------------------------------ command line
def cli(argv):
    flags = [a for a in argv if a.startswith("--")]
    words = [a for a in argv if not a.startswith("--")]
    cmd = words[0] if words else ""
    arg = words[1] if len(words) > 1 else None
    commands = {"check-rows": check_rows_match, "fit": fit_final, "check-ranges": check_ranges,
                "fit-ranges": fit_ranges, "rehearse": rehearse}
    if cmd == "test":
        if arg is None:
            sys.exit("Say which stat: python src/stat_models.py test rebounds --confirm  (or assists, or all)")
        for stat in _stats_from(arg):
            run_test(stat, confirm="--confirm" in flags)
    elif cmd in commands:
        for stat in _stats_from(arg):
            commands[cmd](stat)
    else:
        sys.exit(__doc__.split("Commands")[1].split("In code")[0])


if __name__ == "__main__":
    import stat_models          # run through the module so saved models point at stat_models.StatBlend
    stat_models.cli(sys.argv[1:])
