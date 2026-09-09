"""
Game ID finder.

Pulls a list of games (with their Game IDs) for a given season, so you
can feed those IDs into check_matchups_v3.py or other scripts.

Usage:
    python find_game_ids.py
"""

from nba_api.stats.endpoints import leaguegamefinder

#CHANGE SEASON HERE AND SEASON VARIABLE BELOW
#FORMAT "2025-26"
def get_games(season="2021-22", season_type="Regular Season", team_id=None):
    """Return a DataFrame of games for a given season.

    Column names are normalized to uppercase, same convention used
    across all scripts in this project (see find_players.py for why).
    """
    gamefinder = leaguegamefinder.LeagueGameFinder(
        team_id_nullable=team_id,
        season_nullable=season,
        season_type_nullable=season_type,
    )
    df = gamefinder.get_data_frames()[0]
    df.columns = df.columns.str.upper()
    return df


if __name__ == "__main__":
    season = "2021-22"

    print(f"Fetching games for {season}...\n")
    games = get_games(season=season)

    print(f"Found {len(games)} game rows.\n")
    print(games[["GAME_ID", "GAME_DATE", "MATCHUP"]].head(10))

    print("\nCopy any GAME_ID above into check_matchups_v3.py to see")
    print("that game's defender matchup data.")