"""
Validation checks on the raw matchup file: duplicates, dates, rows per game,
and matchup points vs. real box-score totals. Prints results only.

Reads:   data/raw/matchups_<season>.csv, NBA API (for comparison)
Writes:  nothing
"""

import pandas as pd
from nba_api.stats.static import players
from build_season_matchups import matchups_path
from find_players import get_game_log
from find_game_ids import get_games
from nba_api.stats.endpoints import leaguegamelog


SEASON = "2021-22"
CURRY_ID = 201939
BUTLER_JR_ID = 1631219
KEYS = ["GameID", "PlayerID", "DefenderID"]


def load_data(season):
    path = matchups_path(season)
    print(path)
    return pd.read_csv(path, dtype={"GameID": str}, parse_dates=["GameDate"])


def check_duplicates(data):
    print("\n--- Duplicates ---")
    n = data.duplicated(KEYS).sum()
    print(f"Duplicate player/defender/game rows: {n}")   # expect 0
    if n:
        print(data[data.duplicated(KEYS, keep=False)].sort_values(KEYS).head(10))


def check_dates(data):
    print("\n--- Dates ---")
    print("Missing dates:", data["GameDate"].isna().sum())   # expect 0
    print("Range:", data["GameDate"].min(), "to", data["GameDate"].max())
    print("Type:", data["GameDate"].dtype)                  # expect datetime64


def check_rows_per_game(data):
    print("\n--- Rows per game ---")
    rows = data.groupby("GameID").size()
    print(rows.describe())
    print("Smallest games:")
    print(rows.sort_values().head())
    print("Players per game:")
    print(data.groupby("GameID")["PlayerID"].nunique().describe())


def check_points(data, player_id, season):
    print("\n--- Points check ---")
    log = get_game_log(player_id, season)[["GAME_ID", "PTS"]]
    mine = (data[data["PlayerID"] == player_id]
            .groupby("GameID")["PtsScored"].sum()
            .rename("MatchupPts").reset_index())
    check = mine.merge(log, left_on="GameID", right_on="GAME_ID")
    check["Diff"] = check["MatchupPts"] - check["PTS"]
    print(check[["GameID", "MatchupPts", "PTS", "Diff"]])
    print("Games matching exactly:", (check["Diff"] == 0).sum(), "of", len(check))


def check_defender(data, defender_id):
    print("\n--- Defender lookup ---")
    print(players.find_player_by_id(defender_id))
    print(data.loc[data["DefenderID"] == defender_id, "Defender"].unique())

from find_game_ids import get_games

def check_game_totals(data, season):
    print("\n--- Game totals ---")
    raw = get_games(season)[["GAME_ID", "PTS"]]
    actual = raw.groupby("GAME_ID")["PTS"].sum().rename("ActualPts")
    matchup = data.groupby("GameID")["PtsScored"].sum().rename("MatchupPts")
    cmp = pd.concat([matchup, actual], axis=1, join="inner")
    cmp["Diff"] = cmp["MatchupPts"] - cmp["ActualPts"]
    print(cmp["Diff"].describe())
    print(cmp.head(10))


def check_player_totals(data, season):
    print("\n--- All-player points check ---")
    logs = leaguegamelog.LeagueGameLog(
        season=season, season_type_all_star="Regular Season",
        player_or_team_abbreviation="P", timeout=60).get_data_frames()[0]
    logs = logs[["PLAYER_ID", "GAME_ID", "PTS"]]
    mine = data.groupby(["PlayerID", "GameID"])["PtsScored"].sum().reset_index()
    cmp = mine.merge(logs, left_on=["PlayerID", "GameID"],
                     right_on=["PLAYER_ID", "GAME_ID"])
    cmp["Diff"] = cmp["PtsScored"] - cmp["PTS"]
    print(len(cmp), "player-games")
    print(cmp["Diff"].describe())
    print("Exact matches:", (cmp["Diff"] == 0).mean())
    cmp["Bucket"] = pd.cut(cmp["PTS"], [-1, 5, 10, 20, 30, 100])
    print(cmp.groupby("Bucket", observed=True)["Diff"].agg(["mean", "median", "count"]))

def main():
    data = load_data(SEASON)
    print(data.shape, data["GameID"].nunique())   # expect (10221, 47) 51

    checks = [
        ("duplicates", lambda: check_duplicates(data)),
        ("dates", lambda: check_dates(data)),
        ("rows per game", lambda: check_rows_per_game(data)),
        ("defender lookup", lambda: check_defender(data, BUTLER_JR_ID)),
        ("game totals", lambda: check_game_totals(data, SEASON)),
        ("player totals", lambda: check_player_totals(data, SEASON)),
        ("points check", lambda: check_points(data, CURRY_ID, SEASON)),
    ]

    for name, run in checks:
        try:
            run()
        except Exception as e:
            print(f"\n*** Check '{name}' failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
