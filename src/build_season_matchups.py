import pandas as pd
import time
from find_players import search_player, get_game_log
from check_matchups import find_player_matchups, clean_matchups
from nba_api.stats.endpoints import boxscorematchupsv3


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



if __name__ == "__main__":
    player_id, game_ids = get_season_game_ids("Stephen Curry", "2022-23")

    season_df = pull_season_matchups(player_id, game_ids)
    season_df.to_csv("curry_2022_23_matchups.csv", index=False)