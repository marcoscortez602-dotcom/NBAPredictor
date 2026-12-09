CSUN COMP 569 - Introduction to Artificial Intelligence
Fall 2026
NBA Player Performance Prediction

This project utilizes the nba_api library to predict player performance: a player's next-game
points (ideally rebounds and assists) from information known before tip-off. It tests whether a
custom matchup feature (P-Delta: how a player scores against specific defenders, shrunk for small
samples) improves on simple averages.

How to run our Streamlit frontend: pull our latest code, then streamlit run src/app.py

Last updated: 12/9/26

---

## Quick start for teammates who only want to model

You do not need to pull any data or rebuild anything.

1) `git pull` to get the latest code
2) Activate the virtual environment
   - Mac/Linux: `source .venv/bin/activate`
   - Windows: `.venv\Scripts\activate`
3) `pip install -r requirements.txt`
4) Download `features_trainval.csv` from the team Drive into `data/processed/`
5) Open a new notebook in `src/` and load the shared table (see "D. Modeling: how to train" below)

`features_trainval.csv` has one row per player-game for 2021-22 through 2024-25.
The 2025-26 test season is deliberately NOT in this file (see "Modeling rules").

To look up a player or game ID, use `find_players.py` or `find_game_ids.py`.

### What the columns mean

| Column(s) | Meaning |
|---|---|
| `BoxPTS`, `BoxREB`, `BoxAST` | The targets: official box-score stats for that game |
| `Split` | `train` (2021-22 to 2023-24) or `val` (2024-25) |
| `IsHome`, `RestDays` | Home/away and days since the player's previous game |
| `GamesBefore`, `SeasonGamesBefore` | Number of earlier games the player has played (career / this season) |
| `PTS_`, `REB_`, `AST_`, `Min_` + `SeasonAvg`, `CareerAvg`, `Last5`, `Last10` | Averages over the player's EARLIER games only |
| `OppTeamID` | The opposing team |
| `PDelta_v1` | Expected extra points per minute vs. the opponent's likely rotation, compared with the player's own average |
| `PDelta_v2` | Same, but compared with what is typical for a defender who has guarded him this many minutes |
| `coverage` | Share of the opponent's rotation (by weight) the player has any history against. 0 = no history |
| `PairMinWtd` | Average minutes of history against the rotation, weighted by expected minutes |

Every feature is computed from games strictly before the game's date (checked with leakage tests).

---

## Modeling rules (keep these identical so everyone's numbers compare)

- Chronological split, never random:
  - Train = 2021-22, 2022-23, 2023-24
  - Validation = 2024-25
  - Test = 2025-26 (held out; used once at the end, by one person, on the full `features.csv`)
- Only use rows where `GamesBefore >= 10` and `Min_Last10 >= 15` (the `usable_rows` rule in `build_spine.py`).
- Games where a player played 0 minutes are dropped. The model predicts points GIVEN that the player plays.
- Report MAE, RMSE and R-squared on validation.
- Tune settings (for example `K_SHRINKAGE`) on validation only.
- Feature sets to compare: form only vs. form + P-Delta (`PDelta_v1`, `PDelta_v2`, both).

Baselines to beat (usable rows, MAE in points):

| Split | Rows | Season average | Last 10 games |
|---|---|---|---|
| train | 56,329 | 5.046 | 5.091 |
| val | 19,805 | 5.107 | 5.141 |

---

## 10/14/26 early pipeline overview (kept for reference; the full pipeline below supersedes it)

Steps 1-3 pull data from the NBA API and save in data/raw locally (not in git).
Steps 4-7 work on the saved files.

Step 1.) find_game_ids.py
Lists every regular-season game ID and date for a season. Confirms the NBA API is reachable (prints "(1230, 2)" for 2021-22).

Step 2.) build_season_matchups.py
Downloads matchup data (offensive player vs. defender, per game) to 'data/raw/matchups_<season>.csv'.
Slow (20+ min) and resumable. NBA may throttle, so rerun later if it stops.

Step 3.) save_player_logs.py
Saves official box-score stats for every player-game to 'data/raw/player_game_logs_<season>.csv'.

Step 4.) check_data.py
Validation checks on the matchup file, including a comparison of matchup points to real box-score totals (printout only).

Step 5.) build_adjusted_points.py
Rescales matchup points so each player-game adds up to the official box score. Prints checks on the result.

Step 6.) aggregate_defenders.py
Summarizes one player's matchups by defender (minutes, points, points per minute).
Its 'main()' tests that a date cutoff only uses earlier games (no future games leak in).

Step 7.) pdelta.py
Computes the player's baseline points per minute, shrinks small-sample defenders toward it, and outputs P-Delta.
Its 'main()' runs the Curry example and minutes-bucket tables.

---

## Full pipeline, start to finish (updated 11/2/26)

Seasons used: 2021-22 through 2025-26. Season lists, the split and tuning constants live in `src/config.py`.

All commands run from the project root with the virtual environment active.
Everything in `data/` is gitignored, so each person who rebuilds creates their own copy by running
these steps in order. Processed files are per machine: if a script says a file is missing, run the
earlier steps on that machine.

### A. Pull data from the NBA API (saved to `data/raw/`)

Run the last two commands once per season: `2021-22`, `2022-23`, `2023-24`, `2024-25`, `2025-26`.

| Script | Command | What it does |
|---|---|---|
| `find_game_ids.py` | `python src/find_game_ids.py` | Sanity check that the API is reachable (prints `(1230, 2)` for 2021-22). |
| `save_player_logs.py` | `python src/save_player_logs.py 2022-23` | Official box-score stats for every player-game. Takes seconds. Writes `player_game_logs_<season>.csv`. |
| `build_season_matchups.py` | `python src/build_season_matchups.py 2022-23` | Offensive player vs. defender rows for every game. **Slow (30-60 min per season).** Resumable: if the NBA throttles you or the run stops, rerun the same command and it skips games already saved. Done when it prints `Done. 1230 games saved`. Run one season at a time. |

Raw files are not in git. Share them through the Drive if several people split the pulls.
Do NOT share the raw 2025-26 files with the team: they contain the test season's results.

### B. Validate and build the tables (saved to `data/processed/`)

**Run in this order.** Each step prints checks; every check should say `True`.

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/check_data.py` | Validation checks on a matchup file (duplicates, dates, rows per game, matchup points vs. box score). Printout only. Change `SEASON` at the top of the file to check another season. |
| 2 | `python src/build_adjusted_points.py` | Rescales matchup points so each player-game adds up to the official box score (`AdjPts`). Its `main()` prints the check for 2021-22; the other scripts import its functions for every season. |
| 3 | `python src/pair_history.py` | Optional. Confirms the fast running-totals method matches the original per-defender method. Should print `ALL MATCH: True`. |
| 4 | `python src/build_spine.py` | One row per player-game with the targets and pre-game form features (rolling averages, rest days, home/away), the opponent and the split. Drops games where the player played 0 minutes (prints how many). Runs a leak check and prints baseline MAE for train and validation only. Writes `spine.csv`. |
| 5 | `python src/build_rotation.py` | Estimates each team's expected rotation (who is likely to play) from its previous 10 games. Writes `rotation.csv`. |
| 6 | `python src/build_features.py` | Computes the P-Delta features (v1, v2), coverage, and exposure for each player-game using only earlier games. Fits the exposure ratios on games before the first validation game. Runs a comparison against the original functions and a truncation (leakage) test. Writes `features.csv` (all seasons, includes the test season) and `features_trainval.csv` (train + validation only; this is the file to share). |

If you only have some seasons on disk the scripts still run, using whatever is in `data/raw/`.
`build_features.py` prints a warning if the validation season (2024-25) is missing, because the exposure
ratios would then be fit on all games.

When the spine changes (for example a different row filter), rerun steps 4 and 6.
Step 5 only needs a rerun if the player logs change.

### C. Supporting modules (imported by the steps above)

- `config.py`: seasons, train/validation/test split, shrinkage constant `K_SHRINKAGE`, rotation settings.
- `check_matchups.py`, `find_players.py`: helpers for cleaning matchup columns and looking up players and game logs.
- `aggregate_defenders.py`: summarizes one player's matchups by defender (minutes, points, points per minute).
- `pdelta.py`: baseline points per minute, shrinkage toward the baseline, exposure-bucket ratios, P-Delta v1 and v2. Its `main()` runs the Curry example and minutes-bucket tables.

### D. Modeling: how to train

All team modeling uses `src/modeling_common.py` so everyone has identical rows, features and metrics.
Do not copy its logic into your notebook; import it.

1) Create your own notebook in `src/` (for example `model_person1.ipynb`). One notebook per person, to avoid git conflicts.
2) First cell:
   ```python
   from modeling_common import *
   df = load_table()
   train, val = split(df)
   baseline_results(train, val)      # season-average reference; val MAE should be about 5.107
   ```
   If the baseline numbers don't match the table above, stop and tell the team.
3) Run your models on every feature set:
   ```python
   from sklearn.linear_model import LinearRegression
   results = run_experiments({"LinearRegression": LinearRegression()}, train, val)
   results[results["split"] == "val"]
   ```
   `run_experiments` trains each model on each feature set (form only, +v1, +v2, +both, +both +exposure) using the
   train seasons, reports MAE / RMSE / R2 on train and validation, and saves validation predictions to `results/`.
4) Tune on validation only, and keep a log of every setting you try.
5) Compare two models fairly with the paired bootstrap:
   ```python
   a = load_predictions(RESULTS_DIR / "LinearRegression__form_only.csv")
   b = load_predictions(RESULTS_DIR / "LinearRegression__v1.csv")
   m = a.merge(b, on=["GameID", "PlayerID"], suffixes=("_a", "_b"))
   paired_bootstrap(m["Actual_a"], m["Pred_a"], m["Pred_b"], m["GameDate_a"])
   # returns (average gain, low, high). Positive with low > 0 means model A is really better.
   ```

Who owns what (validation results due Sun Nov 8):
- Person 1: linear models (Linear, Ridge, Lasso, coefficients)
- Person 2: tree models (Random Forest, Gradient Boosting)
- Person 3: P-Delta ablation, tuning `k`, combining results, SHAP

Other files:
- `src/baseline_models_21-22.ipynb`, `src/baseline_models_all_seasons.ipynb`: early baselines. Useful references; the team comparison uses `modeling_common.py`.
- `app.py`: early Streamlit starter; to be rebuilt around the agent.

---

## Rules that keep the results honest

- Never split randomly. Always train on earlier games and evaluate on later ones.
- Every feature for a game uses only games strictly before its date.
- Tune on validation only. The test season (2025-26) is evaluated once, at the end.
- Do not share or open files that contain the test season's results before the final evaluation.
