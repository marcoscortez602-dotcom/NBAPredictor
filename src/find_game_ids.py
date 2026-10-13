"""
Gets the list of regular-season game IDs and dates for a season.

Reads:   NBA API (LeagueGameFinder)
Writes:  nothing (returns a DataFrame: GAME_ID, GAME_DATE)
"""
import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder
from pathlib import Path


#CHANGE SEASON HERE AND SEASON VARIABLE BELOW
#FORMAT "2025-26"
def get_games(season="2021-22", season_type="Regular Season", team_id=None):

    """Return a DataFrame of games for a given season.
    Column names are normalized to uppercase, same convention used
    across all scripts in this project
    """
    gamefinder = leaguegamefinder.LeagueGameFinder(
        team_id_nullable=team_id,
        season_nullable=season,
        season_type_nullable=season_type,
        timeout = 60
    )
    df = gamefinder.get_data_frames()[0]
    df.columns = df.columns.str.upper()
    return df

def get_season_games(season, season_type="Regular Season"):
    """Return one row per game (GAME_ID, GAME_DATE), sorted by date."""
    df = get_games(season=season, season_type=season_type)
    games = df[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID").copy()
    games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
    games = games.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    return games


if __name__ == "__main__":
    games = get_season_games("2021-22")
    print(games.shape)
    print(games["GAME_DATE"].min(), games["GAME_DATE"].max())
    print(games["GAME_ID"].str.startswith("002").all())
    print(games.head())
