"""
Builds the P-Delta features for every player-game and saves the full feature
table. For each player-game it looks at the opponent's expected rotation
(build_rotation.py), finds how the player had scored against each of those
defenders in EARLIER games, turns that into P-Delta v1 and v2, and averages
over the rotation weighted by expected minutes.

Reads:   data/processed/spine.csv, data/processed/rotation.csv,
         data/raw/matchups_<season>.csv and player_game_logs_<season>.csv
Writes:  data/processed/features.csv  (spine + PDelta_v1, PDelta_v2,
         coverage, PairMinWtd)
"""
import numpy as np
import pandas as pd
from aggregate_defenders import aggregate_by_defender
from build_adjusted_points import (add_adjusted_points, load_matchups_multi,
                                   load_player_logs_multi)
from build_season_matchups import matchups_path
from config import K_SHRINKAGE, PROCESSED_DIR, SEASONS, VAL_SEASONS
from pair_history import add_minutes, build_pair_cumulative, totals_before
from pdelta import (EXPOSURE_BINS, calculate_baseline_ppm, calculate_pdelta,
                    calculate_pdelta_v2, fit_exposure_ratios, shrink_ppm,
                    shrink_ppm_v2)


def available_matchup_seasons():
    """Seasons from config.py whose matchup file is on disk."""
    found = [s for s in SEASONS if matchups_path(s).exists()]
    if found != SEASONS[:len(found)]:
        print("WARNING: matchup seasons on disk are not consecutive from the start:", found)
    return found


def build_player_cumulative(matchups, pts_col="AdjPts"):
    """
    Running totals of a player's tracked minutes and points against ALL
    defenders, per game date. CumMin / CumPts include that date's games, so
    look them up with totals-before logic (strictly earlier dates only).
    """
    df = matchups if "Minutes" in matchups.columns else add_minutes(matchups)
    per_day = (df.groupby(["PlayerID", "GameDate"], as_index=False)[["Minutes", pts_col]]
                 .sum().sort_values(["PlayerID", "GameDate"]))
    grouped = per_day.groupby("PlayerID")
    per_day["CumMin"] = grouped["Minutes"].cumsum()
    per_day["CumPts"] = grouped[pts_col].cumsum()
    return per_day[["PlayerID", "GameDate", "CumMin", "CumPts"]]


def ratio_cutoff(matchups):
    """
    Date before which the exposure ratios are fit: the first game of the
    validation season, so they are learned from training games only. If no
    validation season is on disk yet, returns None (all games) with a warning.
    """
    val_dates = matchups.loc[matchups["Season"].isin(VAL_SEASONS), "GameDate"]
    if val_dates.empty:
        print("WARNING: no validation season on disk, so the exposure ratios are "
              "fit on ALL games. Fine for testing, not for real results.")
        return None
    return val_dates.min()


def pdelta_features(spine, rotation, matchups, ratios, k=K_SHRINKAGE,
                    pts_col="AdjPts", bins=EXPOSURE_BINS):
    """
    One row per player-game with the P-Delta features, using only games
    strictly before each game's date.

    Steps: (1) list the opponent's rotation defenders for each player-game,
    (2) look up the player's history against each defender before that date,
    (3) look up the player's overall baseline before that date, (4) compute
    P-Delta v1 and v2 per defender, (5) average over the rotation by weight.

    Returns:
        GameID, PlayerID, PDelta_v1, PDelta_v2, coverage (share of rotation
        weight with any history against this player) and PairMinWtd (weighted
        average minutes of history). Player-games whose opponent has no
        rotation yet (a team's season opener) get 0 for everything.
    """
    #Step 1: rotation defenders for each player-game
    rot = rotation.rename(columns={"TeamID": "OppTeamID", "PlayerID": "DefenderID"})
    rot = rot[["GameID", "OppTeamID", "DefenderID", "Weight"]]
    rows = spine[["GameID", "PlayerID", "GameDate", "OppTeamID"]].merge(
        rot, on=["GameID", "OppTeamID"], how="inner")

    #Step 2: history against each defender, strictly before the game date
    rows = totals_before(rows, build_pair_cumulative(matchups, pts_col))
    rows = rows.rename(columns={"CumMin": "Minutes", "CumPts": "Pts"})

    #Step 3: the player's baseline points per minute before the date
    player_cum = build_player_cumulative(matchups, pts_col).rename(
        columns={"CumMin": "PlayerMin", "CumPts": "PlayerPts"})
    rows = pd.merge_asof(rows.sort_values("GameDate"), player_cum.sort_values("GameDate"),
                         on="GameDate", by="PlayerID", allow_exact_matches=False)
    rows["Baseline"] = rows["PlayerPts"] / rows["PlayerMin"].where(rows["PlayerMin"] > 0)

    #Step 4: P-Delta per defender. weight * (observed - expected) equals
    #    ShrunkPpm - expected, the same numbers shrink_ppm / shrink_ppm_v2 give.
    has = (rows["Minutes"] > 0) & rows["Baseline"].notna()
    weight = rows["Minutes"] / (rows["Minutes"] + k)
    ppm = rows["Pts"] / rows["Minutes"].where(rows["Minutes"] > 0)
    code = pd.cut(rows["Minutes"], bins, labels=False)
    prior = rows["Baseline"] * code.map(ratios).fillna(1.0)
    rows["v1"] = np.where(has, weight * (ppm - rows["Baseline"]), 0.0)
    rows["v2"] = np.where(has, weight * (ppm - prior), 0.0)

    #Step 5: average over the rotation; defenders without history count as 0
    rows["v1_w"] = rows["Weight"] * rows["v1"]
    rows["v2_w"] = rows["Weight"] * rows["v2"]
    rows["cov_w"] = rows["Weight"] * has
    rows["min_w"] = rows["Weight"] * rows["Minutes"]
    out = (rows.groupby(["GameID", "PlayerID"], as_index=False)
               .agg(PDelta_v1=("v1_w", "sum"), PDelta_v2=("v2_w", "sum"),
                    coverage=("cov_w", "sum"), PairMinWtd=("min_w", "sum")))

    everyone = spine[["GameID", "PlayerID"]].merge(out, on=["GameID", "PlayerID"], how="left")
    return everyone.fillna(0.0)


def check_against_slow(spine, rotation, matchups, ratios, fast, n=6, seed=0,
                       k=K_SHRINKAGE):
    """
    Recompute a few player-games with your original, trusted functions
    (aggregate_by_defender, shrink_ppm, shrink_ppm_v2, ...) and compare with the
    fast version. Prints each comparison and returns True if all agree.
    """
    rng = np.random.default_rng(seed)
    late = spine.iloc[len(spine) // 2:]
    pick = late.iloc[rng.choice(len(late), size=min(n, len(late)), replace=False)]
    fast = fast.set_index(["GameID", "PlayerID"])
    all_ok = True
    for _, g in pick.iterrows():
        rot = rotation[(rotation["GameID"] == g["GameID"])
                       & (rotation["TeamID"] == g["OppTeamID"])]
        wts = rot.set_index("PlayerID")["Weight"]
        agg = aggregate_by_defender(matchups, g["PlayerID"], "AdjPts", before=g["GameDate"])
        baseline = calculate_baseline_ppm(agg)
        if agg.empty or np.isnan(baseline) or wts.empty:
            slow = (0.0, 0.0, 0.0)
        else:
            v1 = calculate_pdelta(shrink_ppm(agg, baseline, k), baseline)
            v2 = calculate_pdelta_v2(shrink_ppm_v2(agg, baseline, ratios, k))
            v1 = v1.set_index("DefenderID")["PDelta"].reindex(wts.index).fillna(0.0)
            v2 = v2.set_index("DefenderID")["PDelta_v2"].reindex(wts.index).fillna(0.0)
            seen = agg.loc[agg["Minutes"] > 0, "DefenderID"]
            slow = ((wts * v1).sum(), (wts * v2).sum(), wts[wts.index.isin(seen)].sum())
        f = fast.loc[(g["GameID"], g["PlayerID"])]
        same = np.allclose(slow, (f["PDelta_v1"], f["PDelta_v2"], f["coverage"]))
        all_ok &= bool(same)
        print(f"  {g['PlayerID']} {str(g['GameDate'])[:10]}: "
              f"v1 {f['PDelta_v1']:+.4f}/{slow[0]:+.4f}  v2 {f['PDelta_v2']:+.4f}/{slow[1]:+.4f}  "
              f"cov {f['coverage']:.2f}/{slow[2]:.2f}  match: {bool(same)}")
    print("fast matches the original functions:", all_ok)
    return all_ok


def truncation_test(spine, rotation, matchups, ratios, fast, n_dates=5, seed=0):
    """
    The leakage test. For a few game dates D, throw away every matchup row
    from D onward, recompute that day's features, and compare with the
    full-data run. If a feature secretly used D or later, the two would differ.
    The same fixed `ratios` are used in both runs, so this tests the matchup
    history, not the (deliberately fixed) ratio table.
    """
    rng = np.random.default_rng(seed)
    dates = np.sort(spine["GameDate"].unique())
    dates = rng.choice(dates[len(dates) // 3:], size=n_dates, replace=False)
    fast = fast.set_index(["GameID", "PlayerID"])
    all_ok = True
    for d in dates:
        day = spine[spine["GameDate"] == d]
        early = matchups[matchups["GameDate"] < d]
        redo = pdelta_features(day, rotation, early, ratios).set_index(["GameID", "PlayerID"])
        cols = ["PDelta_v1", "PDelta_v2", "coverage", "PairMinWtd"]
        same = np.allclose(redo[cols], fast.loc[redo.index, cols])
        all_ok &= bool(same)
        print(f"  {str(d)[:10]}: {len(day)} player-games, identical: {bool(same)}")
    print("truncation test passed:", all_ok)
    return all_ok


def main():
    """
    Build the P-Delta features for every season that has matchup data, run the
    comparison against the original functions and the truncation test, and
    save features.csv.
    """
    seasons = available_matchup_seasons()
    if not seasons:
        print("No matchup files found in data/raw.")
        return
    print("seasons with matchup data:", seasons)

    logs = load_player_logs_multi(seasons)
    matchups = add_minutes(add_adjusted_points(load_matchups_multi(seasons), logs))

    spine = pd.read_csv(PROCESSED_DIR / "spine.csv", parse_dates=["GameDate"],
                        dtype={"GameID": str})
    spine = spine[spine["Season"].isin(seasons)].reset_index(drop=True)
    rotation = pd.read_csv(PROCESSED_DIR / "rotation.csv", parse_dates=["GameDate"],
                           dtype={"GameID": str})
    rotation = rotation[rotation["Season"].isin(seasons)]

    ratios = fit_exposure_ratios(matchups, before=ratio_cutoff(matchups))
    print("exposure ratios:", {c: round(v, 3) for c, v in ratios.items()})

    fast = pdelta_features(spine, rotation, matchups, ratios)
    print("\nfeature summary:")
    print(fast[["PDelta_v1", "PDelta_v2", "coverage", "PairMinWtd"]].describe().round(3))

    print("\ncomparison with the original functions:")
    check_against_slow(spine, rotation, matchups, ratios, fast, n=40)

    print("\ntruncation test:")
    truncation_test(spine, rotation, matchups, ratios, fast)

    table = spine.merge(fast, on=["GameID", "PlayerID"], how="left")
    path = PROCESSED_DIR / "features.csv"
    table.to_csv(path, index=False)
    print("\nsaved", path, table.shape)

    # shareable copy without the test season, so nobody sees it before the final evaluation
    trainval = table[table["Split"] != "test"]
    trainval.to_csv(PROCESSED_DIR / "features_trainval.csv", index=False)
    print("saved", PROCESSED_DIR / "features_trainval.csv", trainval.shape)

if __name__ == "__main__":
    main()