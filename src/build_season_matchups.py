"""
Pulls matchup data for every game in a season (one row per offensive
player vs. defender per game). Resumable, with checkpoints.

Reads:   NBA API (BoxScoreMatchupsV3)
Writes:  data/raw/matchups_<season>.csv
"""

import pandas as pd
import time
import sys
from find_players import search_player, get_game_log
from check_matchups import find_player_matchups, clean_matchups
from nba_api.stats.endpoints import boxscorematchupsv3
from pathlib import Path
from find_game_ids import get_season_games


#Filepath where to save raw matchup csv files
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def get_season_game_ids(player_name, season):
    """
    Return tuple (player_id, list_of_game_ids)  for a player's season.
    """
    matches = search_player(player_name)

    if not matches:
        print(f"No matches found for '{player_name}'. Ensure player name is spelled correctly")
        return None, []

    active_matches = [p for p in matches if p["is_active"]]
    chosen = active_matches[0] if active_matches else matches[0]
    df = get_game_log(chosen["id"], season)
    season_game_ids = df['GAME_ID'].unique().tolist()
    return chosen["id"], season_game_ids

def pull_season_matchups(player_id, game_ids):
    """Loop over game_ids, pull that player's matchup rows from each game,
    and return one combined DataFrame for the whole season."""
    season_rows = []

    for game in game_ids:

        try:
            #List of dataframes returned from box score matchups endpoint
            matchups = boxscorematchupsv3.BoxScoreMatchupsV3(game_id=game)
            #Retrieving key dataframe and storing it
            df = matchups.get_data_frames()[0]
            df = clean_matchups(df)
            #Storing current loops game, appending to season long list of games(matchups)
            cur_matchup = find_player_matchups(df,player_id)
            season_rows.append(cur_matchup)
        except Exception as e:
            print(f"Skipping game {game}: {e}")
        time.sleep(0.6)
    #Protects against empty return values
    if not season_rows:
        return pd.DataFrame()
    return pd.concat(season_rows, ignore_index=True)

def pull_game_matchups(game_id):
    matchups = boxscorematchupsv3.BoxScoreMatchupsV3(game_id=game_id, timeout=15)
    return clean_matchups(matchups.get_data_frames()[0])

def matchups_path(season):
    return DATA_DIR / f"matchups_{season.replace('-', '_')}.csv"

def pull_season_matchups_all(season, limit=None, checkpoint_every=25):
    """

    :param season: target season formatted 2020-21
    :param limit: Game limit we want to stop at, none = full season
    :param checkpoint_every: write to disk ever x games
    :return:
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = matchups_path(season)

    #Fetch all games from season
    games = get_season_games(season)
    #If we have a limit, shrink games df to that size
    if limit:
        games = games.head(limit)
    #create dictionary with GAME_ID : Date pairing
    date_lookup = dict(zip(games["GAME_ID"], games["GAME_DATE"]))

    #Checks if filepath we are saving to already has been created
    if path.exists():
        #Existing csv file already created is pulled and loaded as dataframe
        existing = pd.read_csv(path, dtype={"GameID": str})
        #done set is created using all games previously saved
        done = set(existing["GameID"])

    #SeasonMatchup filepath has not been created yet
    else:
        existing = pd.DataFrame()
        done = set()
    #list of new games to be collected this run
    new_frames = []
    #counts failed pulls in a row, used to trigger a cooldown when the NBA site throttles us
    failures = 0
    #loops through games df
    for game_id in games["GAME_ID"]:
        #if that game already has been saved to csv file, skip it
        if game_id in done:
            continue

        try:
            df = pull_game_matchups(game_id)
            df["GameDate"] = date_lookup[game_id].strftime("%Y-%m-%d")
            new_frames.append(df)
            #a success resets the failure streak
            failures = 0
        except Exception as e:
            print(f"Skipping game {game_id}: {e}")
            failures += 1
            #after 3 failures in a row, pause so the throttling can clear
            if failures >= 3:
                print("Several failures in a row. Cooling down for 2 minutes.")
                time.sleep(120)
                failures = 0

        #pause after every game (success or failure) so we don't hammer the server
        time.sleep(1.0)

        #Checkpoint: we write new frames onto existing and save it to csv
        if len(new_frames) >= checkpoint_every:
            existing = pd.concat([existing] + new_frames, ignore_index=True)
            existing.to_csv(path, index=False)
            new_frames = []
            print(f"Saved checkpoint: {existing['GameID'].nunique()} games")
    #left over games remaining handled
    if new_frames:
        existing = pd.concat([existing] + new_frames, ignore_index=True)
        existing.to_csv(path, index=False)

    print(f"Done. {existing['GameID'].nunique()} games saved to {path}")
    return existing

if __name__ == "__main__":
    SEASON = sys.argv[1] if len(sys.argv) > 1 else "2021-22"
    df = pull_season_matchups_all(SEASON, limit=None)
    print(df.shape, df["GameID"].nunique())