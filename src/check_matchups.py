"""
Matchup cleaning helpers: clean_matchups renames the raw NBA API columns
(used by build_season_matchups.py). Running the file directly pulls one
game as a demo.
"""

from nba_api.stats.endpoints import boxscorematchupsv3
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

friendly_cols = [
   "GameID", "Player","PlayerID", "Defender","DefenderID", "MatchupMins",
    "PtsScored", "MatchupFGM", "MatchupFGA",
]


def find_player_matchups(df, player_id, cols=friendly_cols):

    on_offense = df[df["PlayerID"] == player_id].copy()
    on_offense["Role"] = "Offense"
    on_defense = df[df["DefenderID"] == player_id].copy()
    on_defense["Role"] = "Defense"
    combined = pd.concat([on_offense, on_defense], ignore_index=True)
    return combined[["Role"] + cols]

def clean_matchups(df):
    df = df.copy()
    df.columns = df.columns.str.upper()
    df = df.rename(columns={
        "NAMEIOFF": "Player",
        "PERSONIDOFF": "PlayerID",
        "PERSONIDDEF": "DefenderID",
        "GAMEID": "GameID",
        "NAMEIDEF": "Defender",
        "MATCHUPMINUTES": "MatchupMins",
        "PLAYERPOINTS": "PtsScored",
        "MATCHUPFIELDGOALSMADE": "MatchupFGM",
        "MATCHUPFIELDGOALSATTEMPTED": "MatchupFGA",
    })
    return df

if __name__ == "__main__":
    GAME_ID = "0022101224"
    print(f"Fetching matchup data for game {GAME_ID}...\n")

    matchups = boxscorematchupsv3.BoxScoreMatchupsV3(game_id=GAME_ID)
    df = matchups.get_data_frames()[0]

    print(f"Got {len(df)} matchup rows.\n")
    df = clean_matchups(df)

    print(df["Player"].unique())

    #Comparison takes place based on PlayerID
    TARGET_PLAYER = "A. Edwards"
    TARGET_ID = df.loc[df["Player"] == TARGET_PLAYER, "PlayerID"].iloc[0]
    player_matchups = find_player_matchups(df, TARGET_ID)

    if player_matchups.empty:
        print(f"No rows found for '{TARGET_PLAYER}'. Try checking the exact")
        print("name format -- print(df['Player'].unique()) to see all options.")
        print("They may also have not played in this particular game.")
    else:
        print(f"All matchups involving {TARGET_PLAYER} in this game")
        print("(Role shows whether they were the offensive player or the defender):\n")
        print(player_matchups)