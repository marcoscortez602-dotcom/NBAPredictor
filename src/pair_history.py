"""
Running (cumulative) player-vs-defender totals, plus an "as of" lookup that
only sees games strictly BEFORE a given date. Replaces calling
aggregate_by_defender once per player-game (too slow for the full table).

Reads:   a matchups table (PlayerID, DefenderID, GameDate, MatchupMins, AdjPts)
Writes:  nothing (functions return DataFrames)
"""
import numpy as np
import pandas as pd
from aggregate_defenders import aggregate_by_defender, parse_matchup_minutes
from build_adjusted_points import load_matchups, load_player_logs, add_adjusted_points


def add_minutes(matchups):
    """
    Converts M:SS into decimal minutes
    """
    out = matchups.copy()
    out["Minutes"] = out["MatchupMins"].apply(parse_matchup_minutes).astype(float)
    return out


def build_pair_cumulative(matchups, pts_col="AdjPts"):
    """
    Running totals for each player vs defender matchup
    At each game data we add matchupMins and matchupAdjPts
    to CumMins and CumPts
    """
    df = matchups if "Minutes" in matchups.columns else add_minutes(matchups)
    df = df.sort_values(["PlayerID", "DefenderID", "GameDate"])
    grouped = df.groupby(["PlayerID", "DefenderID"])
    df = df.assign(CumMin=grouped["Minutes"].cumsum(),
                   CumPts=grouped[pts_col].cumsum())
    return df[["PlayerID", "DefenderID", "GameDate", "CumMin", "CumPts"]]


def totals_before(queries, cum):
    """
    For each query row (PlayerID, DefenderID, GameDate) return the pair's
    running totals from games STRICTLY BEFORE that GameDate. A pair never
    faced before the date gets 0 and 0.
    Output is sorted by GameDate, so match rows back to the table
    using the key columns, not the row order.
    """
    out = pd.merge_asof(queries.sort_values("GameDate"),
                        cum.sort_values("GameDate"),
                        on="GameDate", by=["PlayerID", "DefenderID"],
                        allow_exact_matches=False)
    out[["CumMin", "CumPts"]] = out[["CumMin", "CumPts"]].fillna(0.0) #No earlier games finds nothing(0,0)
    return out.reset_index(drop=True)


def check_equivalence(matchups, player_id, cutoff, pts_col="AdjPts", cum=None):
    """
    Compare the fast lookup with the slow, trusted aggregate_by_defender for
    one player and one cutoff date. Prints and returns True if they agree.
    """
    slow = aggregate_by_defender(matchups, player_id, pts_col, before=cutoff)
    if cum is None:
        cum = build_pair_cumulative(matchups, pts_col)

    # ask the fast version about EVERY defender this player ever faced
    every = (matchups.loc[matchups["PlayerID"] == player_id, ["DefenderID"]]
                     .drop_duplicates()
                     .assign(PlayerID=player_id, GameDate=pd.Timestamp(cutoff)))
    fast = totals_before(every, cum)

    both = slow.merge(fast, on="DefenderID", how="outer").fillna(0.0)
    same_min = np.allclose(both["Minutes"], both["CumMin"])
    same_pts = np.allclose(both["Pts"], both["CumPts"])
    print(f"player {player_id}, cutoff {cutoff}: "
          f"{len(slow)} defenders (slow) | minutes match: {same_min} | points match: {same_pts}")
    return bool(same_min and same_pts)


def main():
    season = "2021-22"
    matchups = add_adjusted_points(load_matchups(season), load_player_logs(season))
    cum = build_pair_cumulative(matchups)          # built once, reused below
    all_ok = True
    for pid in [201939, 2544, 203507, 203999]:     # Curry, LeBron, Giannis, Jokic
        for cutoff in ["2021-11-15", "2022-01-01", "2022-03-01", "2000-01-01"]:
            all_ok &= check_equivalence(matchups, pid, cutoff, cum=cum)
    print("ALL MATCH:", all_ok)


if __name__ == "__main__":
    main()