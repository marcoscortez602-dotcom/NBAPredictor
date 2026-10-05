"""
Player search utility.

Look up a player's ID by name, then pull their game log for a season
(with Game IDs included) so you can feed those IDs into
check_matchups_v3.py or your future matchup-pulling pipeline.

Usage:
    python find_players.py
"""

from nba_api.stats.static import players
from nba_api.stats.endpoints import playergamelog


def search_player(name_fragment):
    """
    Search players by partial name match. Returns list of matches.
    Must be in the full name, first name or last name
    example: Lebron James, Lebron or James
    """
    matches = [
        p for p in players.get_players()
        if name_fragment.lower() in p["full_name"].lower()
    ]
    return matches


def get_game_log(player_id, season="2022-23"):
    """Return a DataFrame of a player's games for a given season.
    Column names are normalized to uppercase, since nba_api endpoints
    are inconsistent about casing (e.g. PlayerGameLog returns "Game_ID"
    while LeagueGameFinder returns "GAME_ID"). Normalizing avoids
    chasing this bug every time you switch endpoints.
    """
    gamelog = playergamelog.PlayerGameLog(player_id=player_id, season=season)
    df = gamelog.get_data_frames()[0]
    df.columns = df.columns.str.upper()
    return df

if __name__ == "__main__":
    # ---- Change this to whichever player/season you want to look up ----
    search_name = "Lebron James"
    season = "2024-25"

    print(f"Searching for players matching '{search_name}'...\n")
    matches = search_player(search_name)

    if not matches:
        print("No players found. Try a different spelling or fragment.")
    else:
        for p in matches:
            print(f"  {p['id']}  -  {p['full_name']}")

        # Use the first ACTIVE match as an example (avoids retired players
        # whose game log for a recent season is empty)
        active_matches = [p for p in matches if p["is_active"]]
        chosen = active_matches[0] if active_matches else matches[0]
        print(f"\nPulling {season} game log for {chosen['full_name']}...\n")

        #Player's game logs for that season
        df = get_game_log(chosen["id"], season=season)

        if df.empty:
            print(f"{chosen['full_name']} has no games in {season}.")
            print("They may be retired, injured all season, or not yet drafted then.")
        else:
            # Columns are normalized to uppercase in get_game_log(), so
            # GAME_ID works here regardless of the endpoint's raw casing.
            print(df[["GAME_ID", "GAME_DATE", "MATCHUP", "PTS"]])
            print("\nCopy any GAME_ID above into check_matchups_v3.py to see")
            print("that player's specific defender matchups for that game.")