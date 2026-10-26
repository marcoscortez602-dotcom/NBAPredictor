from find_game_ids import get_season_games
from build_season_matchups import pull_game_matchups

for season in ["2022-23", "2023-24", "2024-25", "2025-26"]:
    games = get_season_games(season)
    print(season, "games:", len(games),
          games["GAME_DATE"].min().date(), "to", games["GAME_DATE"].max().date())
    game_id = games["GAME_ID"].iloc[0]
    df = pull_game_matchups(game_id)
    has_cols = {"PlayerID", "DefenderID", "PtsScored"} <= set(df.columns)
    print("  first game", game_id, "-> rows:", len(df), "| expected columns present:", has_cols)