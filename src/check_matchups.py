"""
Feasibility check v2: does nba_api expose defender-matchup data directly?

This replaces the pbpstats approach. NBA.com has deprecated some older
endpoints pbpstats relies on internally, which is why you were getting
KeyError: 'resultSets'. This script uses BoxScoreMatchupsV3 instead,
a newer nba_api endpoint built specifically for offense-vs-defense
matchup stats.

Usage:
    pip install nba_api
    python check_matchups_v3.py
"""

from nba_api.stats.endpoints import boxscorematchupsv3
import pandas as pd

# Show all columns and don't wrap/truncate the display, so wide
# DataFrames (like this one) print in full instead of getting cut off.
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

GAME_ID = "0022201135"

print(f"Fetching matchup data for game {GAME_ID}...\n")

matchups = boxscorematchupsv3.BoxScoreMatchupsV3(game_id=GAME_ID)
df = matchups.get_data_frames()[0]  # PlayerStats dataset

# Normalize column names to uppercase, same convention used across all
# scripts in this project. BoxScoreMatchupsV3 uses camelCase (nameIOff,
# matchupMinutes, etc.) which is yet another different style from
# LeagueGameFinder (GAME_ID) and PlayerGameLog (Game_ID) -- normalizing
# avoids KeyErrors when you copy patterns between scripts later.
df.columns = df.columns.str.upper()

print(f"Got {len(df)} matchup rows.\n")

# Rename the columns we care about to friendlier labels. This is
# different from just relabeling a list of strings -- rename() actually
# changes the DataFrame's column names, so df[friendly_cols] below
# will find them.
df = df.rename(columns={
    "NAMEIOFF": "Player",
    "NAMEIDEF": "Defender",
    "MATCHUPMINUTES": "MatchupMins",
    "PLAYERPOINTS": "PtsScored",
    "MATCHUPFIELDGOALSMADE": "MatchupFGM",
    "MATCHUPFIELDGOALSATTEMPTED": "MatchupFGA",
})

friendly_cols = [
    "Player", "Defender", "MatchupMins",
    "PtsScored", "MatchupFGM", "MatchupFGA",
]


def find_player_matchups(df, player_name, cols=friendly_cols):
    """
    Return every row involving player_name, whether they were on
    offense (Player column) or defense (Defender column), tagged
    with which role they played in each row.

    This saves you from having to know in advance which side of the
    matchup your target player was on -- useful since most players
    both score against and guard other players in the same game.
    """
    on_offense = df[df["Player"] == player_name].copy()
    on_offense["Role"] = "Offense"

    on_defense = df[df["Defender"] == player_name].copy()
    on_defense["Role"] = "Defense"

    combined = pd.concat([on_offense, on_defense], ignore_index=True)
    return combined[["Role"] + cols]


# ---- Set this to whichever player you want to isolate ----
TARGET_PLAYER = "S. Curry"

player_matchups = find_player_matchups(df, TARGET_PLAYER)

if player_matchups.empty:
    print(f"No rows found for '{TARGET_PLAYER}'. Try checking the exact")
    print("name format -- print(df['Player'].unique()) to see all options.")
    print("They may also have not played in this particular game.")
else:
    print(f"All matchups involving {TARGET_PLAYER} in this game")
    print("(Role shows whether they were the offensive player or the defender):\n")
    print(player_matchups)

print("\n" + "=" * 70)
print("WHAT THIS MEANS")
print("=" * 70)
print("""
Each row here is one offense/defense player pairing for this game:
  - Player / Defender: the offensive player and the defender guarding them
  - MatchupMins: how long that specific pairing was on court together
  - PtsScored: points the offensive player scored while guarded by that defender
  - MatchupFGM/FGA: shooting stats specific to that matchup

This is exactly the shape of data PDelta needs:
    PDelta = PtsScored (vs this defender) - Season PPG (baseline)

Next steps if this worked:
  1. Loop this over every game in a season to build a full matchup dataset
  2. Filter out pairings with very few MatchupMins (small sample, unreliable)
  3. Aggregate by player-pair across the season, not just one game
""")