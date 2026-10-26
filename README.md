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

## Full pipeline, start to finish (updated 10/25/26)

Seasons used: 2021-22 through 2025-26. Chronological split (never random):
training = 2021-22, 2022-23, 2023-24 | validation = 2024-25 | test = 2025-26 (touched once, at the end).
Season lists and split live in `src/config.py`.

All commands run from the project root with the virtual environment active.
Processed files are per machine: if a script says a file is missing, run the earlier steps on that machine.

### A. Pull data from the NBA API (saved to `data/raw/`)

Run each command once per season: `2021-22`, `2022-23`, `2023-24`, `2024-25`, `2025-26`.
`save_player_logs.py` -> Official box-score stats for every player-game. Takes seconds. Writes `player_game_logs_<season>.csv`
`build_season_matchups.py` -> Offensive player vs. defender rows for every game. **Slow (30-60 min per season)**. Resumable: if the NBA throttles you or the run stops, rerun the same command and it skips games already saved. 
                                Done when it prints `Done. 1230 games saved`. Run one season at a time.

### B. Validate and build the training table (saved to `data/processed/`)

**Run in this order**. Each step prints checks; every check should say `True`.

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/check_data.py` | Validation checks on the matchup file (matchup points vs. box score). Printout only. |
| 2 | `python src/build_adjusted_points.py` | Rescales matchup points so each player-game adds up to the official box score (`AdjPts`). |
| 3 | `python src/pair_history.py` | Optional. Confirms the fast running-totals method matches the original per-defender method. Should print `ALL MATCH: True`. |
| 4 | `python src/build_spine.py` | One row per player-game with pre-game form features (rolling averages, rest days, home/away) and the opponent. Runs a leak check and prints baseline MAE (season average, last-10 average) for train and validation. Writes `spine.csv`. |
| 5 | `python src/build_rotation.py` | Estimates each team's expected rotation (who is likely to play) from its previous 10 games. Writes `rotation.csv`. |
| 6 | `python src/build_features.py` | Computes the P-Delta features (v1, v2), coverage, and exposure for each player-game using only earlier games. Fits the exposure ratios on games before the first validation game. Runs a comparison against the original functions and a truncation (leakage) test. Writes `features.csv`. |

If you only have some seasons on disk the scripts still run, using whatever is in `data/raw/`.
`build_features.py` prints a warning if the validation season (2024-25) is missing, because the exposure ratios would then be fit on all games.

### C. Supporting modules (imported by the steps above)

- `config.py`: seasons, train/validation/test split, shrinkage constant `K_SHRINKAGE`, rotation settings.
- `aggregate_defenders.py`: summarizes one player's matchups by defender (minutes, points, points per minute).
- `pdelta.py`: baseline points per minute, shrinkage toward the baseline, exposure-bucket ratios, P-Delta v1 and v2. Its `main()` runs the Curry example and minutes-bucket tables.