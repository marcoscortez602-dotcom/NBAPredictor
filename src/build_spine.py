"""
Builds the SPINE of the training table: one row per player-game with the
targets (BoxPTS / BoxREB / BoxAST) and "form" features computed ONLY from that
player's EARLIER games. Every feature is shifted by one game, so a game never
sees its own result.

Reads:   data/raw/player_game_logs_<season>.csv for every season in config.py
         that exists on disk
Writes:  data/processed/spine.csv
"""
import numpy as np
import pandas as pd
from build_adjusted_points import load_player_logs_multi
from config import SEASONS, RAW_DIR, PROCESSED_DIR, assign_split, MIN_MPG

STATS = ["BoxPTS", "BoxREB", "BoxAST"]   # targets, also used to make form features
WINDOWS = (5, 10)                         # "last N games" windows


def available_seasons():
    """Seasons from config.py whose player-log file is on disk."""
    found = [s for s in SEASONS
             if (RAW_DIR / f"player_game_logs_{s.replace('-', '_')}.csv").exists()]
    if found != SEASONS[:len(found)]:
        print("WARNING: seasons on disk are not consecutive from 2021-22:", found)
    return found

def add_opponent_and_home(logs):
    """Add OppTeamID (the other team in the same game) and IsHome (1/0)."""
    teams = logs[["GameID", "TeamID"]].drop_duplicates()
    opp = teams.merge(teams, on="GameID", suffixes=("", "_opp"))
    opp = opp[opp["TeamID"] != opp["TeamID_opp"]]
    opp = opp.rename(columns={"TeamID_opp": "OppTeamID"})
    out = logs.merge(opp, on=["GameID", "TeamID"], how="left")
    if len(out) != len(logs):
        raise ValueError("Opponent join changed the row count: a game has more "
                         "than two teams in the logs.")
    # MATCHUP looks like 'GSW vs. LAC' (home) or 'GSW @ LAC' (away)
    out["IsHome"] = out["Matchup"].str.contains(" vs. ", regex=False).astype(int)
    return out


def add_form_features(spine, stats=STATS, windows=WINDOWS):
    """
    Add features built from each player's PREVIOUS games only:
      GamesBefore / SeasonGamesBefore   how many earlier games he has
      RestDays                          days since his previous game
      <stat>_SeasonAvg                   average so far this season
      <stat>_CareerAvg                  average over all earlier games
      <stat>_Last5 / _Last10            average of his last 5 / 10 games
    for PTS, REB, AST and Min. shift(1) is what keeps the current game out.
    """
    df = spine.sort_values(["PlayerID", "GameDate", "GameID"]).reset_index(drop=True)

    df["GamesBefore"] = df.groupby("PlayerID").cumcount()
    df["SeasonGamesBefore"] = df.groupby(["PlayerID", "Season"]).cumcount()
    df["RestDays"] = df.groupby("PlayerID")["GameDate"].diff().dt.days

    for col in list(stats) + ["Min"]:
        tag = col.replace("Box", "")
        by_player = df.groupby("PlayerID")[col]
        by_season = df.groupby(["PlayerID", "Season"])[col]
        df[f"{tag}_SeasonAvg"] = by_season.transform(
            lambda s: s.shift(1).expanding().mean())
        df[f"{tag}_CareerAvg"] = by_player.transform(
            lambda s: s.shift(1).expanding().mean())
        for w in windows:
            df[f"{tag}_Last{w}"] = by_player.transform(
                lambda s: s.shift(1).rolling(w, min_periods=1).mean())
    return df


def usable_rows(df):
    """Rows we will train/evaluate on, using only information known pre-game."""
    return (df["GamesBefore"] >= 10) & (df["Min_Last10"] >= MIN_MPG)


def baseline_mae(df):
    """Mean absolute error (points) of two simple predictors on usable rows."""
    rows = df[usable_rows(df)]
    season_avg = rows["PTS_SeasonAvg"].fillna(rows["PTS_CareerAvg"])
    result = {
        "rows": int(len(rows)),
        "season average": float((rows["BoxPTS"] - season_avg).abs().mean()),
        "last 10 games": float((rows["BoxPTS"] - rows["PTS_Last10"]).abs().mean()),
    }
    return result


def check_no_leak(logs):
    """
    Change one game's points by +100 and rebuild. That game's own features must
    NOT move (it can't see itself); later games of that player must move.
    """
    base = add_form_features(add_opponent_and_home(logs))
    counts = base.groupby("PlayerID").size()
    pid = counts.index[counts.argmax()]                 # a player with many games
    player_rows = base[base["PlayerID"] == pid].reset_index(drop=True)
    target = player_rows.iloc[len(player_rows) // 2]    # a game in the middle
    key = (target["GameID"], pid)

    changed = logs.copy()
    hit = (changed["GameID"] == key[0]) & (changed["PlayerID"] == pid)
    changed.loc[hit, "BoxPTS"] += 100
    after = add_form_features(add_opponent_and_home(changed))

    feat = [c for c in base.columns if c.endswith(("_SeasonAvg", "_CareerAvg",
                                                    "_Last5", "_Last10"))]
    b = base.set_index(["GameID", "PlayerID"])[feat]
    a = after.set_index(["GameID", "PlayerID"])[feat]

    same_row = np.allclose(b.loc[key].astype(float), a.loc[key].astype(float),
                           equal_nan=True)
    later = base[(base["PlayerID"] == pid) & (base["GameDate"] > target["GameDate"])]
    later_keys = list(zip(later["GameID"], later["PlayerID"]))
    moved = (not later_keys) or (
        not np.allclose(b.loc[later_keys].to_numpy(dtype=float),
                        a.loc[later_keys].to_numpy(dtype=float), equal_nan=True))
    print(f"leak check on player {pid}: own-game features unchanged: {same_row} "
          f"| later games react: {moved}")
    return bool(same_row and moved)


def main():
    seasons = available_seasons()
    print("seasons found on disk:", seasons)
    logs = load_player_logs_multi(seasons)

    n_before = len(logs)
    logs = logs[logs["Min"] > 0].reset_index(drop=True)   # keep only games the player actually played
    print(f"dropped {n_before - len(logs)} rows where the player played 0 minutes")

    spine = add_form_features(add_opponent_and_home(logs))
    spine["Split"] = spine["Season"].map(assign_split)
    print("spine shape:", spine.shape)

    check_no_leak(logs)

    # val and train only: the test split is not looked at until the very end
    for split in ["train", "val"]:
        part = spine[spine["Split"] == split]
        if len(part):
            res = baseline_mae(part)
            print(f"\n{split}: {res['rows']} usable rows | MAE season average: "
                  f"{res['season average']:.3f} | MAE last 10 games: {res['last 10 games']:.3f}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / "spine.csv"
    spine.to_csv(path, index=False)
    print("\nsaved", path)


if __name__ == "__main__":
    main()