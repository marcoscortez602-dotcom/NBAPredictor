"""
Saves official box-score stats for every player-game in a season.

Reads:   NBA API (LeagueGameLog)
Writes:  data/raw/player_game_logs_<season>.csv
"""

import sys
from pathlib import Path
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

def pull_player_logs(season):
    log = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="P",
        timeout=60,
    )
    return log.get_data_frames()[0]

def main():
    season = sys.argv[1] if len(sys.argv) > 1 else "2021-22"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pull_player_logs(season)
    path = DATA_DIR / f"player_game_logs_{season.replace('-', '_')}.csv"
    df.to_csv(path, index=False)
    print(df.shape, "saved to", path)

if __name__ == "__main__":
    main()