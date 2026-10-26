"""
Builds each team's EXPECTED ROTATION before every game: who is likely to be on
the floor, and for how many minutes, judged only from that team's previous
games this season. Used to decide which defenders to look up for a player.

For team T in game n, each player's expected minutes are
(his minutes in T's previous 10 games) / (number of those games)
counting games he missed as 0. We keep the top 10 players by expected minutes
and turn those minutes into weights that sum to 1.

Reads:   data/raw/player_game_logs_<season>.csv for every season on disk
Writes:  data/processed/rotation.csv
         (TeamID, Season, GameID, GameDate, PlayerID, ExpMin, Weight)
"""
import numpy as np
import pandas as pd
from build_adjusted_points import load_player_logs_multi
from build_spine import available_seasons
from config import PROCESSED_DIR, ROTATION_GAMES

TOP_DEFENDERS = 10   # keep this many players per team-game


def build_rotation(logs, n_games=ROTATION_GAMES, top=TOP_DEFENDERS):
    """
        Expected rotation for every team-game, from that team's previous games.

        For each team and game, adds up each player's minutes over the team's
        previous `n_games` games THIS SEASON (missed games count as 0), divides by
        the number of games available, keeps the top `top` players, and turns
        their minutes into weights that sum to 1.

        Args:
            logs: player-game table with Season, GameID, GameDate, PlayerID,
                  TeamID and Min (e.g. from load_player_logs_multi).
            n_games: how many previous team games to look back over.
            top: how many players to keep per team-game.
        Returns:
            One row per team-game-player: TeamID, Season, GameID, GameDate,
            PlayerID, ExpMin (expected minutes) and Weight. A team's first game of
            a season has no rows, because there are no earlier games to learn from.
    """

    #Step 1: Number each team's games within a season: 0, 1, 2, ...
    team_games = (logs[["TeamID", "Season", "GameID", "GameDate"]]
                  .drop_duplicates()
                  .sort_values(["TeamID", "GameDate", "GameID"]))
    team_games["TeamGameNo"] = team_games.groupby(["TeamID", "Season"]).cumcount()

    #Step 2: Every player-game, tagged with that game's number for his team
    played = logs[["TeamID", "Season", "GameID", "PlayerID", "Min"]].merge(
        team_games[["TeamID", "Season", "GameID", "TeamGameNo"]],
        on=["TeamID", "Season", "GameID"])

    #Step 3: A game numbered m feeds the rotation of the next n_games games (m+1 ... m+n)
    pieces = []
    for k in range(1, n_games + 1):
        shifted = played.assign(TargetNo=played["TeamGameNo"] + k)
        pieces.append(shifted[["TeamID", "Season", "TargetNo", "PlayerID", "Min"]])
    exp = (pd.concat(pieces, ignore_index=True)
             .groupby(["TeamID", "Season", "TargetNo", "PlayerID"], as_index=False)["Min"]
             .sum())

    #Step 4: Attach the real game those numbers belong to; drop numbers past the schedule
    targets = team_games.rename(columns={"TeamGameNo": "TargetNo"})
    exp = exp.merge(targets, on=["TeamID", "Season", "TargetNo"])

    #Step 5: Average over the games actually available (fewer than n early in a season)
    exp["ExpMin"] = exp["Min"] / np.minimum(n_games, exp["TargetNo"])

    #Step 6: Keep the top players per team-game and normalise to weights
    exp = exp.sort_values(["GameID", "TeamID", "ExpMin"], ascending=[True, True, False])
    exp["Rank"] = exp.groupby(["GameID", "TeamID"]).cumcount()
    exp = exp[exp["Rank"] < top].copy()
    exp["Weight"] = exp["ExpMin"] / exp.groupby(["GameID", "TeamID"])["ExpMin"].transform("sum")
    return exp[["TeamID", "Season", "GameID", "GameDate", "PlayerID", "ExpMin", "Weight"]]


def check_rotation(logs, rotation, n_games=ROTATION_GAMES, top=TOP_DEFENDERS):
    """
        Sanity checks on the rotation table. Prints each result and returns True
        only if all pass.

        1. Weights sum to 1 for every team-game.
        2. One team-game with a full window is recomputed by hand and must match.
        3. Adding minutes to that game and every later game must not change its
           rotation (a game cannot see itself or the future).
    """

    ok = True
    # weights add up to 1 for every team-game
    sums = rotation.groupby(["GameID", "TeamID"])["Weight"].sum()
    w_ok = bool(np.allclose(sums, 1.0))
    print("weights sum to 1 for every team-game:", w_ok)
    ok &= w_ok

    # hand recomputation for one team-game with a full 10-game window
    tg = (logs[["TeamID", "Season", "GameID", "GameDate"]].drop_duplicates()
          .sort_values(["TeamID", "GameDate", "GameID"]))
    tg["No"] = tg.groupby(["TeamID", "Season"]).cumcount()
    row = tg[tg["No"] >= n_games + 2].iloc[len(tg[tg["No"] >= n_games + 2]) // 2]
    prev = tg[(tg["TeamID"] == row["TeamID"]) & (tg["Season"] == row["Season"])
              & (tg["No"] >= row["No"] - n_games) & (tg["No"] < row["No"])]
    mine = logs[(logs["TeamID"] == row["TeamID"]) & logs["GameID"].isin(prev["GameID"])]
    manual = (mine.groupby("PlayerID")["Min"].sum() / n_games).nlargest(top)
    table = rotation[(rotation["GameID"] == row["GameID"])
                     & (rotation["TeamID"] == row["TeamID"])].set_index("PlayerID")["ExpMin"]
    m_ok = (set(manual.index) == set(table.index)
            and np.allclose(manual.sort_index(), table.sort_index()))
    print(f"hand check, team {row['TeamID']} game {row['GameID']}: matches: {bool(m_ok)}")
    ok &= bool(m_ok)

    # a team's rotation for game n must not depend on game n or anything later
    changed = logs.copy()
    late = (changed["TeamID"] == row["TeamID"]) & (changed["GameDate"] >= row["GameDate"])
    changed.loc[late, "Min"] += 50
    after = build_rotation(changed, n_games, top)
    pick = lambda r: (r[(r["GameID"] == row["GameID"]) & (r["TeamID"] == row["TeamID"])]
                      .set_index("PlayerID")["ExpMin"].sort_index())
    f_ok = bool(pick(rotation).equals(pick(after)))
    print("rotation unchanged when this game and later games are altered:", f_ok)
    ok &= f_ok
    return bool(ok)


def main():
    seasons = available_seasons()
    print("seasons found on disk:", seasons)
    logs = load_player_logs_multi(seasons)
    rotation = build_rotation(logs)
    print("rotation rows:", len(rotation),
          "| team-games covered:", rotation.groupby(["GameID", "TeamID"]).ngroups,
          "| of", logs[["GameID", "TeamID"]].drop_duplicates().shape[0])
    check_rotation(logs, rotation)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / "rotation.csv"
    rotation.to_csv(path, index=False)
    print("saved", path)


if __name__ == "__main__":
    main()