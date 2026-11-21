"""
Prototype: can we predict a player's REBOUNDS and ASSISTS, and does the opponent's
team rebounding / assist numbers help?  (Validation only; the test season is never read.)

For each stat (rebounds, assists) we compare, on the 2024-25 validation season:
    season average          the no-model baseline (same idea as for points)
    form only               blend of Ridge + LightGBM + shallow GB on the player's own history
    form + opponent         the same blend with the opponent team's numbers added
The comparison "form + opponent" vs "form only" mirrors the P-Delta experiment: it
answers whether adjusting a player's average for who he plays adds anything.

Features (all built only from games BEFORE the one being predicted):
    player form   season / career / last-5 / last-10 average of the stat, minutes
                  averages, home or away, rest days, games played before
    opponent      how many of the stat the opponent's games produced for them
                  (their own team total) and how many they ALLOWED to opposing
                  teams, over their last 10 and last 30 games

Rows are exactly the rows of the points models (load_table: at least 10 earlier
games and a recent minutes average of at least 15), so numbers are comparable.

Usage:
    python src/other_stats_prototype.py

Reads:   data/raw player game logs (train + validation seasons only),
         data/processed/features_trainval.csv (through load_table)
Writes:  results/other_stats_validation.csv
"""
import numpy as np
import pandas as pd
from sklearn.base import clone

from build_adjusted_points import load_player_logs_multi
from build_spine import available_seasons
from config import TRAIN_SEASONS, VAL_SEASONS
from ensemble_model import default_members
from modeling_common import RESULTS_DIR, evaluate, load_table, paired_bootstrap, split

STATS = {"Rebounds": "BoxREB", "Assists": "BoxAST"}
SHORT = {"BoxREB": "REB", "BoxAST": "AST"}
MIN_TEAM_GAMES = 3          # a team needs this many earlier games for opponent features


# ------------------------------------------------------------------ data
def load_logs():
    """Player game logs for the training and validation seasons only."""
    keep = set(TRAIN_SEASONS + VAL_SEASONS)
    seasons = [s for s in available_seasons() if s in keep]
    return load_player_logs_multi(seasons)


def player_form(logs, col):
    """One row per played game: the player's own average of `col` over his earlier games."""
    s = SHORT[col]
    played = logs[logs["Min"] > 0].sort_values(["PlayerID", "GameDate", "GameID"]).copy()
    prior = played.groupby("PlayerID")[col].shift(1)
    played["_prior"] = prior
    by_player = played.groupby("PlayerID")["_prior"]
    out = played[["GameID", "PlayerID"]].copy()
    out[f"{s}_Last5"] = by_player.transform(lambda x: x.rolling(5, min_periods=1).mean())
    out[f"{s}_Last10"] = by_player.transform(lambda x: x.rolling(10, min_periods=1).mean())
    out[f"{s}_CareerAvg"] = by_player.transform(lambda x: x.expanding().mean())
    out[f"{s}_SeasonAvg"] = (played.groupby(["PlayerID", "Season"])["_prior"]
                             .transform(lambda x: x.expanding().mean()))
    out[f"{s}_SeasonAvg"] = out[f"{s}_SeasonAvg"].fillna(out[f"{s}_CareerAvg"])   # a season's first games
    return out


def team_form(logs, col):
    """One row per team-game: the team's own total of `col` and the total it allowed,
    averaged over its previous 10 and 30 games (never including the game itself)."""
    s = SHORT[col]
    tg = (logs.groupby(["GameID", "TeamID"])
              .agg(GameDate=("GameDate", "first"), For=(col, "sum")).reset_index())
    two = tg.groupby("GameID")["TeamID"].transform("size") == 2          # keep complete games
    tg = tg[two]
    other = tg[["GameID", "TeamID", "For"]].rename(columns={"TeamID": "OppT", "For": "Allowed"})
    tg = tg.merge(other, on="GameID")
    tg = tg[tg["TeamID"] != tg["OppT"]].sort_values(["TeamID", "GameDate", "GameID"])
    for name in ["For", "Allowed"]:
        prior = tg.groupby("TeamID")[name].shift(1)
        tg["_p"] = prior
        for window in (10, 30):
            tg[f"Opp_{s}_{name.lower()}_L{window}"] = (tg.groupby("TeamID")["_p"]
                .transform(lambda x: x.rolling(window, min_periods=MIN_TEAM_GAMES).mean()))
    keep = ["GameID", "TeamID"] + [c for c in tg.columns if c.startswith("Opp_")]
    return tg[keep]


def build_table(stat_col):
    """The modeling rows with this stat as the target, plus the new features.
    The shared table usually already holds the player's rebound and assist averages
    (the spine builds them for every stat); if a column is missing it is computed here."""
    s = SHORT[stat_col]
    base = load_table()                                        # train + val only, usable rows
    logs = load_logs()
    if stat_col not in base.columns:
        base = base.merge(logs[["GameID", "PlayerID", stat_col]], on=["GameID", "PlayerID"],
                          how="inner", validate="one_to_one")
    own = [f"{s}_SeasonAvg", f"{s}_CareerAvg", f"{s}_Last5", f"{s}_Last10"]
    df = base
    if any(c not in df.columns for c in own):
        df = df.drop(columns=[c for c in own if c in df.columns]).merge(
            player_form(logs, stat_col), on=["GameID", "PlayerID"], how="left", validate="one_to_one")
    else:
        print(f"  ({stat_col}: using the averages already in the shared table)")
    df[f"{s}_SeasonAvg"] = df[f"{s}_SeasonAvg"].fillna(df[f"{s}_CareerAvg"])   # a season's first games
    opp = team_form(logs, stat_col).rename(columns={"TeamID": "OppTeamID"})
    n0 = len(df)
    df = df.merge(opp, on=["GameID", "OppTeamID"], how="left", validate="many_to_one")
    df = df.dropna(subset=form_features(s) + opponent_features(s)).reset_index(drop=True)
    return df, n0 - len(df)


def form_features(s):
    return ["IsHome", "RestDays", "GamesBefore", f"{s}_SeasonAvg", f"{s}_CareerAvg", f"{s}_Last5",
            f"{s}_Last10", "Min_SeasonAvg", "Min_Last5", "Min_Last10"]


def opponent_features(s):
    return [f"Opp_{s}_for_L10", f"Opp_{s}_for_L30", f"Opp_{s}_allowed_L10", f"Opp_{s}_allowed_L30"]


# ------------------------------------------------------------------ models
def fit_blend(train, cols, target):
    """Equal-weight blend of the same three models the points blend uses."""
    models = [clone(m).fit(train[cols], train[target]) for m, _ in default_members().values()]
    return models


def predict_blend(models, rows, cols):
    each = [m.predict(rows[cols]) for m in models]
    return np.mean(each, axis=0), each


# ------------------------------------------------------------------ experiment
def run_stat(label, stat_col):
    s = SHORT[stat_col]
    df, dropped = build_table(stat_col)
    train, val = split(df)
    form, opp = form_features(s), opponent_features(s)
    y = val[stat_col]
    baseline = val[f"{s}_SeasonAvg"]

    names = [n.split(" (")[0] for n in default_members()]
    rows = [{"stat": label, "model": "Season average (no model)", **evaluate(y, baseline)}]
    preds = {}
    for set_name, cols in [("form only", form), ("form + opponent", form + opp)]:
        models = fit_blend(train, cols, stat_col)
        blend, each = predict_blend(models, val, cols)
        preds[set_name] = blend
        for n, p in zip(names, each):
            rows.append({"stat": label, "model": f"{n}, {set_name}", **evaluate(y, p)})
        rows.append({"stat": label, "model": f"BLEND, {set_name}", **evaluate(y, blend)})
    table = pd.DataFrame(rows)
    table["gain_vs_baseline"] = table.loc[table["model"] == "Season average (no model)", "MAE"].iloc[0] - table["MAE"]

    boot = []
    for name, a, b in [("blend form only vs season average", preds["form only"], baseline),
                       ("blend form + opponent vs season average", preds["form + opponent"], baseline),
                       ("blend form + opponent vs blend form only", preds["form + opponent"], preds["form only"])]:
        gain, lo, hi = paired_bootstrap(y, a, b, clusters=val["GameDate"])
        verdict = "clearly better" if lo > 0 else "clearly worse" if hi < 0 else "tie"
        boot.append({"stat": label, "comparison": name, "MAE_gain": gain, "CI_low": lo, "CI_high": hi,
                     "verdict": verdict})
    return table, pd.DataFrame(boot), len(train), len(val), dropped


def main():
    tables, boots = [], []
    for label, col in STATS.items():
        table, boot, n_train, n_val, dropped = run_stat(label, col)
        print(f"\n===== {label} =====  train {n_train:,} rows, validation {n_val:,} rows "
              f"({dropped} rows dropped for missing opponent history)")
        print(table.round(4).drop(columns=["stat"]).to_string(index=False))
        print()
        print(boot.round(4).drop(columns=["stat"]).to_string(index=False))
        tables.append(table)
        boots.append(boot)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "other_stats_validation.csv"
    pd.concat(tables).to_csv(out, index=False)
    print(f"\nsaved {out}")
    print("Reminder: these are validation numbers only. The test season was not read.")


if __name__ == "__main__":
    main()
