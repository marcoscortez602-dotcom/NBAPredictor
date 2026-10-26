"""
Aggregates a player's matchup rows by defender: total minutes, points,
FGM/FGA, games and points per minute. Supports raw (PtsScored from Matchup data)
or adjusted (AdjPts) points.

Reads:   data/raw/matchups_<season>.csv, player_game_logs_<season>.csv
Writes:  nothing (returns a DataFrame, one row per defender)
"""

from build_adjusted_points import load_matchups, load_player_logs, add_adjusted_points
import pandas as pd
import numpy as np

def parse_matchup_minutes(value):
    """Convert 'MM:SS' (e.g. '5:23') to decimal minutes; 0.0 if missing."""
    if pd.isna(value):
        return 0.0
    text = str(value)
    if ":" in text:
        minutes, seconds = text.split(":")
        return int(minutes) + int(seconds) / 60
    return float(text)

#Returns player per defender DF:
#DefenderID - Minutes - Pts - FGM - FGA - Games
def aggregate_by_defender(df, player_id, pts_col="AdjPts", before=None):
    if pts_col not in df.columns:
        raise ValueError(f"'{pts_col}' not in DataFrame. "
                         "Run add_adjusted_points first to create AdjPts.")

    mask = df["PlayerID"] == player_id
    if before is not None:
        mask &= df["GameDate"] < before
    rows = df[mask].copy()

    rows["Minutes"] = rows["MatchupMins"].apply(parse_matchup_minutes).astype(float)

    agg = (rows.groupby(["DefenderID", "Defender"])
               .agg(Minutes=("Minutes", "sum"),
                    Pts=(pts_col, "sum"),
                    FGM=("MatchupFGM", "sum"),
                    FGA=("MatchupFGA", "sum"),
                    Games=("GameID", "nunique"))
               .reset_index())

    agg["Ppm"] = agg["Pts"] / agg["Minutes"].replace(0, np.nan)
    return agg.sort_values("Minutes", ascending=False).reset_index(drop=True)


#Checks that before cutoff in aggregate_by_defender only uses games strictly
#earlier than the cutoff date and no future games leak in
def test_cutoff(matchups, player_id=201939, cutoff="2022-01-01"):
    #Run the function with a cutoff
    agg = aggregate_by_defender(matchups, player_id, "AdjPts", before=cutoff)
    total = agg["Pts"].sum()

    #Compute the same thing directly, without the function
    prior = matchups[(matchups["PlayerID"] == player_id)
                     & (matchups["GameDate"] < cutoff)]
    print("games used:", prior["GameID"].nunique())
    print("latest game date used:", prior["GameDate"].max())
    print("function total:", total, "| direct total:", prior["AdjPts"].sum())

    #Boundary: cutting off AT the latest used date should drop that game
    last_date = prior["GameDate"].max()
    last_game_pts = prior.loc[prior["GameDate"] == last_date, "AdjPts"].sum()
    agg2 = aggregate_by_defender(matchups, player_id, "AdjPts", before=last_date)
    print("expected after dropping last game:", total - last_game_pts,
          "| function says:", agg2["Pts"].sum())

    #A cutoff before the season starts should give nothing, without crashing
    empty = aggregate_by_defender(matchups, player_id, "AdjPts", before="2000-01-01")
    print("empty cutoff returns", len(empty), "rows")



def main():
    season = "2021-22"
    logs = load_player_logs(season)
    matchups = add_adjusted_points(load_matchups(season), logs)

    curry = 201939
    real_total = logs.loc[logs["PlayerID"] == curry, "BoxPTS"].sum()
    print("Curry box-score points:", real_total)

    for col in ["PtsScored", "AdjPts"]:
        agg = aggregate_by_defender(matchups, curry, pts_col=col)
        print(f"\n--- {col} ---")
        print(agg.head(10))
        print("total points:", agg["Pts"].sum())
        print("total minutes:", agg["Minutes"].sum())

    test_cutoff(matchups)

if __name__ == "__main__":
    main()