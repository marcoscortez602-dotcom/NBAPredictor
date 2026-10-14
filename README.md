CSUN COMP 569 - Introduction to Artificial Intelligence
Fall 2026
NBA Player Performance Prediction

This project utilizes the nba_api library to predict player performance.

Steps to run:

1) Activate virtual environment
2) pip install -r requirements.txt
3) Find player or game id using find_players.py or find_game_ids.py
4) Use associated id to check matchups

10/14/26 Pipeline Overview:
Steps 1-3 below pull data from the NBA API and save in data/raw locally(not in git)
Steps 4-7 work on the saved files

Step 1.) find_game_ids.py
Lists every regular-season game ID and date for a season. confirms the NBA API is reachable (prints "(1230, 2)" for 2021-22).

Step 2.) build_season_matchups.py
Downloads matchup data (offensive player vs. defender, per game) to 'data/raw/matchups_<seasons>.csv'.
Slow (20+ min) and resumable. NBA may throttle, so rerun later if it stops. 

Step 3.) save_player_logs.py
Saves official box-score stats for every player-game to 'data/raw/player_game_logs_<season>.csv'.

Step 4.) check_data.py
Validation checks on the matchup file, including a comparison of matchup points to real box-score totals (printout only). 

Step 5.) build_adjusted_points.py
Rescales matchup points so each player-game adds up to the official box score. Prints checks on the result. 

Step 6.) aggregate_defenders.py
Summarizes one player's matchups by defender (minutes, points, points per minute). 
Its 'main()' tests 

Step 7.) pdelta.py
Computes the player's baseline points per minute, shrinks small-sample defenders toward it, and outputs P-Delta.
Its 'main()' runs the Curry example and minutes-bucket tables. 