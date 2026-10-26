"""
Adds AdjPts: matchup points scaled so each player-game adds up to the
official box-score total.

Reads:   matchups_<season>.csv, player_game_logs_<season>.csv
Writes:  (a table with PtsScored and AdjPts)
"""

import numpy as np
import pandas as pd
from build_season_matchups import matchups_path, DATA_DIR

#Read matchup from CSV keeping str type for leading zeros
def load_matchups(season):
    return pd.read_csv(matchups_path(season), dtype={"GameID": str},
                       parse_dates=["GameDate"])

#Read box scores and rename columns to match matchup csv names
def load_player_logs(season):
    path = DATA_DIR / f"player_game_logs_{season.replace('-', '_')}.csv"
    logs = pd.read_csv(path, dtype={"GAME_ID": str}, parse_dates=["GAME_DATE"])
    logs = logs.rename(columns={"GAME_ID": "GameID",
                                "PLAYER_ID": "PlayerID",
                                "PLAYER_NAME": "PlayerName",
                                "TEAM_ID": "TeamID",
                                "GAME_DATE": "GameDate",
                                "MATCHUP": "Matchup",
                                "MIN": "Min",
                                "PTS": "BoxPTS",
                                "REB": "BoxREB",
                                "AST": "BoxAST"})
    logs["Season"] = season
    return logs[["Season", "GameID", "GameDate", "PlayerID", "PlayerName",
                 "TeamID", "Matchup", "Min", "BoxPTS", "BoxREB", "BoxAST"]]


#Takes both tables and returns the matchup table with three new columns
#Adjusted points -> matchup datas points-per-defender scaled to match official box score
def add_adjusted_points(matchups, logs):
    keys = ["GameID", "PlayerID"]
    out = matchups.copy()

    #Total matchup points per player-game, one player against all defenders summed
    out["MatchupTotal"] = out.groupby(keys)["PtsScored"].transform("sum")

    #Attach the real box-score points
    out = out.merge(logs[["GameID", "PlayerID", "BoxPTS"]], on=keys, how="left")

    #Scale values falling back to no change when it can't be computed
    #ok handles matchup total being 0 and BoxPTS being missing
    ok = (out["MatchupTotal"] > 0) & out["BoxPTS"].notna()
    scale = np.where(ok, out["BoxPTS"] / out["MatchupTotal"], 1.0)
    out["AdjPts"] = out["PtsScored"] * scale
    return out

def load_matchups_multi(seasons):
    frames = []
    for season in seasons:
        m = load_matchups(season)
        m["Season"] = season
        frames.append(m)
    return pd.concat(frames, ignore_index=True)

def load_player_logs_multi(seasons):
    return pd.concat([load_player_logs(s) for s in seasons], ignore_index=True)

#Verify result
def check_adjusted(matchups, out):
    print("rows before/after:", len(matchups), len(out))   # must be equal

    per_pg = (out.groupby(["GameID", "PlayerID"])
                 .agg(AdjTotal=("AdjPts", "sum"),
                      BoxPTS=("BoxPTS", "first"),
                      MatchupTotal=("MatchupTotal", "first"))
                 .reset_index())
    per_pg["Diff"] = per_pg["AdjTotal"] - per_pg["BoxPTS"]

    gap = per_pg[(per_pg["MatchupTotal"] == 0) & (per_pg["BoxPTS"] > 0)]


    print("player-games:", len(per_pg))
    print("missing box score:", per_pg["BoxPTS"].isna().sum())
    print("matchup total is 0:", (per_pg["MatchupTotal"] == 0).sum())
    print("adj matches box (within 0.01):",
          (per_pg["Diff"].abs() < 0.01).sum())
    print(len(gap))
    print(gap["BoxPTS"].describe())


def main():
    season = "2021-22"
    matchups = load_matchups(season)
    logs = load_player_logs(season)
    out = add_adjusted_points(matchups, logs)
    check_adjusted(matchups, out)



if __name__ == "__main__":
    main()