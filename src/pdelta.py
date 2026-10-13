"""
P-Delta feature: how a player scores against a specific defender compared
to his own baseline, with small samples shrunk toward that baseline.
Works on the per-defender table from aggregate_defenders.aggregate_by_defender.

Reads:   a per-defender table (Minutes, Pts, Ppm); the test run loads
         data/raw/matchups_<season>.csv and player_game_logs_<season>.csv
Writes:  nothing (functions return a number or a DataFrame)
"""
import numpy as np
import pandas as pd
from build_adjusted_points import load_matchups, load_player_logs, add_adjusted_points
from aggregate_defenders import aggregate_by_defender

#Baseline points per minute
#If minutes = 0 -> NaN
def calculate_baseline_ppm(agg):
    total_minutes = agg["Minutes"].sum()
    if total_minutes == 0:
        return np.nan
    return agg["Pts"].sum() / total_minutes

#Shrink each defender's ppm toward baseline
#Adds Weight = Minutes / (Minutes + k)
#Adds ShrunkPpm = Weight * Ppm + (1 - Weight) * baseline.
#K-> how many minutes a defender needs before how own numbers are fully trusted
#K validation during training to find best value
def shrink_ppm(agg, baseline, k=20):
    out = agg.copy()
    denominator = out["Minutes"] + k
    out["Weight"] = np.where(denominator > 0, out["Minutes"] / denominator, 0.0)
    ppm = out["Ppm"].fillna(baseline) #handle missing ppm
    out["ShrunkPpm"] = out["Weight"] * ppm + (1 - out["Weight"]) * baseline
    return out

#PDelta = Shrunkppm - baseline
#Pos = scores more than usual against this defender
def calculate_pdelta(agg, baseline):
    if "ShrunkPpm" not in agg.columns:
        raise ValueError("ShrunkPpm not in DataFrame. Run shrink_ppm first.")
    out = agg.copy()
    out["PDelta"] = out["ShrunkPpm"] - baseline
    return out

#Points per minute by bucket of each defender's total minutes.
def minutes_bucket_summary(agg):
    bucketed = agg.copy()
    bucketed["Bucket"] = pd.cut(bucketed["Minutes"], [0, 2, 5, 10, np.inf])
    summary = (bucketed.groupby("Bucket", observed=True)
                       .agg(Defenders=("DefenderID", "count"),
                            Minutes=("Minutes", "sum"),
                            Pts=("Pts", "sum"))
                       .reset_index())
    summary["Ppm"] = summary["Pts"] / summary["Minutes"]
    return summary


PLAYERS = {"Curry": 201939, "LeBron": 2544, "Giannis": 203507, "Jokic": 203999}


def main():
    season = "2021-22"
    logs = load_player_logs(season)
    matchups = add_adjusted_points(load_matchups(season), logs)

    #Full chain on Curry
    agg = aggregate_by_defender(matchups, 201939, "AdjPts")
    baseline = calculate_baseline_ppm(agg)
    agg = shrink_ppm(agg, baseline)
    agg = calculate_pdelta(agg, baseline)
    print("baseline ppm:", baseline)
    print(agg[["Defender", "Minutes", "Ppm", "Weight", "ShrunkPpm", "PDelta"]].head(10))

    #K checks
    k0 = shrink_ppm(agg, baseline, k=0)
    ok = k0["Ppm"].notna()
    print("k=0 gives back Ppm:", np.allclose(k0.loc[ok, "ShrunkPpm"], k0.loc[ok, "Ppm"]))
    big = shrink_ppm(agg, baseline, k=1e9)
    print("k=1e9, largest distance from baseline:",
          (big["ShrunkPpm"] - baseline).abs().max())

    #minutes buckets for several players
    for name, pid in PLAYERS.items():
        p_agg = aggregate_by_defender(matchups, pid, "AdjPts")
        print(f"\n--- {name}: ppm by defender-minutes bucket ---")
        print(minutes_bucket_summary(p_agg))


if __name__ == "__main__":
    main()