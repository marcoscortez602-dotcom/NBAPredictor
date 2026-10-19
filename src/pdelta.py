"""
P-Delta features: how a player scores against a specific defender, in points
per minute (ppm). Positive = scores more than expected, negative = less.
Small samples are shrunk toward the expected value, so a few lucky minutes
don't look like a real effect.

P-Delta v1 = ShrunkPpm - baseline
    Compares the player against his own overall average (baseline).
    Known issue: skews negative for defenders who guard a player often.
    Heavily faced defenders are usually the best ones, and everyone scores
    less against them, so v1 partly measures exposure, not defender quality.

P-Delta v2 = ShrunkPpm - Prior,  where Prior = baseline * ratio(exposure bucket)
    Does the player score more or less against this defender than is typical
    for a defender who guards him this many minutes? Heavily faced defenders
    are compared against other heavily faced defenders. The ratios are pooled
    league-wide and must be fit on training data only (see fit_exposure_ratios).

Reads:   v1 and shrinkage: the per-defender table from
         aggregate_defenders.aggregate_by_defender (Minutes, Pts, Ppm).
         v2 ratios: the full matchups table (GameDate, PlayerID, DefenderID,
         MatchupMins, AdjPts). The test run loads data/raw/matchups_<season>.csv
         and player_game_logs_<season>.csv.
Writes:  nothing (functions return a number, a dict or a DataFrame)
"""
import numpy as np
import pandas as pd
from build_adjusted_points import load_matchups, load_player_logs, add_adjusted_points
from aggregate_defenders import aggregate_by_defender, parse_matchup_minutes

EXPOSURE_BINS = [0, 2, 5, 10, np.inf] #Exposure min buckets for PDelta v2

#Baseline points per minute
#If minutes = 0 -> NaN
#agg: players per defender table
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
    # Total minutes this defender guarded player / denominator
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

#League wide points scored vs points expected from players own baseline
#per exposure(total minutes faced) bucket
#before only takes games before given data (training)
def fit_exposure_ratios(matchups, pts_col="AdjPts", before=None, bins=EXPOSURE_BINS):
    df = matchups if before is None else matchups[matchups["GameDate"] < before]
    df = df.assign(Minutes=df["MatchupMins"].apply(parse_matchup_minutes).astype(float))
    #Creates player vs defender pairings with total mins and total points across games
    pairs = (df.groupby(["PlayerID", "DefenderID"])
               .agg(Minutes=("Minutes", "sum"), Pts=(pts_col, "sum"))
               .reset_index())
    #Gets each players overall total points and minutes across all defenders
    totals = pairs.groupby("PlayerID")[["Pts", "Minutes"]].sum()
    #Divides totals to get new baseline series indexed by PlayerID
    #Points vs every defender / minutes vs every defender
    baseline = totals["Pts"] / totals["Minutes"]

    #Matches reach row's players in the table and attaches baseline to every one
    #of his pair rows
    pairs["Baseline"] = pairs["PlayerID"].map(baseline)
    pairs = pairs[(pairs["Minutes"] > 0) & pairs["Baseline"].notna()].copy() #drop pairs with 0 mins or no baseline

    #How many points we'd expect if the defender were an average matchup
    #Players baseline * minutes vs that defender
    pairs["Expected"] = pairs["Baseline"] * pairs["Minutes"]
    #Sort pairs into exposure buckets
    pairs["Bucket"] = pd.cut(pairs["Minutes"], bins, labels=False)

    #Group league wide exposure ratios, showing us how much a given player's
    #scoring changes as defender's total exposure goes up.
    table = pairs.groupby("Bucket")[["Pts", "Expected"]].sum()
    return (table["Pts"] / table["Expected"]).to_dict()

#Like shrink_ppm...but shrinks toward new prior = baseline * exposure ratio
#agg: one players per defende
def shrink_ppm_v2(agg, baseline, ratios, k=20, bins=EXPOSURE_BINS):
    out = agg.copy()

    #Create bucket codes (0 to 3) based on matchup minutes
    #ex. {0 : 1.38, 1 : 0.96, 2 : 0.76, 3 : 0.70}
    # bin 0 -> less than 2 mins total guarding off player
    codes = pd.cut(out["Minutes"], bins, labels=False)

    #Swap each bucket code for its ratio(fit_exposure_ratios)
    #v2 implementation shrinks ppm using league exposure
    #example ratios from above vs players guarding them < 2 mins:
    #Prior = 2.0ppm(baseline) * 1.38 (exposure ratio) = 2.76ppm
    out["Prior"] = baseline * codes.map(ratios).fillna(1.0)

    # Total minutes this defender guarded player / denominator
    denominator = out["Minutes"] + k
    out["Weight"] = np.where(denominator > 0, out["Minutes"] / denominator, 0.0)

    ppm = out["Ppm"].fillna(out["Prior"]) #Defenders with no usable ppm

    #Shrunkppm = Data Share(what weve seen) + Prior Share(our best guess)
    #Data share: Weight * ppm(agg_by_defender) +
    #Prior share: (1-Weight) * Prior
    out["ShrunkPpm"] = out["Weight"] * ppm + (1 - out["Weight"]) * out["Prior"]
    return out

#PDeltaV2 = ShrunkPpm - Prior
#More/Less than typical for a defender with this much exposure
#Implements leaguewide exposure ratios to see how effective a defender is
#vs offensive player
def calculate_pdelta_v2(agg):
    #must be Prior DF cannot run on raw agg
    if "Prior" not in agg.columns:
        raise ValueError("Prior not in DataFrame. Run shrink_ppm_v2 first.")
    out = agg.copy()

    out["PDelta_v2"] = out["ShrunkPpm"] - out["Prior"]
    return out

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

    ratios = fit_exposure_ratios(matchups, "AdjPts")
    print("exposure ratios:", ratios)

    for name, pid in PLAYERS.items():
        agg = aggregate_by_defender(matchups, pid, "AdjPts")
        base = calculate_baseline_ppm(agg)
        v1 = calculate_pdelta(shrink_ppm(agg, base), base)
        v2 = calculate_pdelta_v2(shrink_ppm_v2(agg, base, ratios))
        cmp = agg[["Minutes"]].copy()
        cmp["v1"], cmp["v2"] = v1["PDelta"], v2["PDelta_v2"]
        cmp["Bucket"] = pd.cut(cmp["Minutes"], EXPOSURE_BINS)
        print(f"\n--- {name}: mean P-Delta by exposure bucket ---")
        print(cmp.groupby("Bucket", observed=True)[["v1", "v2"]].mean())
    agg = aggregate_by_defender(matchups, 201939, "AdjPts")
    base = calculate_baseline_ppm(agg)
    big = shrink_ppm_v2(agg, base, ratios, k=1e9)
    print("k=1e9, max |ShrunkPpm - Prior|:", (big["ShrunkPpm"] - big["Prior"]).abs().max())
    k0 = shrink_ppm_v2(agg, base, ratios, k=0)
    ok = k0["Ppm"].notna()
    print("k=0 gives back Ppm:", np.allclose(k0.loc[ok, "ShrunkPpm"], k0.loc[ok, "Ppm"]))
if __name__ == "__main__":
    main()