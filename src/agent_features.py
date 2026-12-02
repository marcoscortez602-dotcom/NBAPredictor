"""
Features for ONE game, for the agent: given a player, an opponent, a date and
home/away, build the same row the model was trained on, using only games
strictly before that date, and predict with the final blend.

It reuses the pipeline's own functions (add_form_features, build_rotation,
pdelta_features, the same exposure ratios), so a row built here matches the row
in features.csv for a game that was already played. Run the checks in
final_eval-style: see check_matches_table() and check_no_leak() at the bottom.

Works for a game that has not happened (the data just has to be up to date) and
for replaying a past game "as of" its date.

Usage:
    from agent_features import FeatureBuilder, predict_game
    fb = FeatureBuilder()                                  # loads data once (about a minute)
    fb.find_player("Curry")                                # -> candidates with PlayerID
    fb.find_team("DEN")                                    # -> TeamID
    out = predict_game(fb, player_id=201939, opponent="DEN", date="2026-01-20", is_home=True)

Reads:   data/raw/player_game_logs_<season>.csv and matchups_<season>.csv
         (every season on disk), models/ensemble_blend_final.joblib
Writes:  nothing
"""
import re
import unicodedata

import numpy as np
import pandas as pd

from build_adjusted_points import (add_adjusted_points, load_matchups_multi,
                                   load_player_logs_multi)
from build_features import available_matchup_seasons, pdelta_features, ratio_cutoff
from build_rotation import build_rotation
from build_spine import add_form_features, available_seasons
from config import MIN_MPG, TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from modeling_common import FEATURE_SETS
from pair_history import add_minutes
from pdelta import fit_exposure_ratios

def plain(text):
    """Lower case with accents removed, so 'Jokic' finds 'Jokić'."""
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


MIN_GAMES = 10                        # same rule as usable_rows
ALL_COLUMNS = FEATURE_SETS["+both +exposure"]    # every column the blend reads
PDELTA_COLUMNS = ["PDelta_v1", "PDelta_v2", "coverage", "PairMinWtd"]
EXTRA_FORM_COLUMNS = [f"{s}_{k}" for s in ("REB", "AST") for k in ("SeasonAvg", "CareerAvg", "Last5", "Last10")]


class CannotPredict(ValueError):
    """The model was not trained for this player-game. The message says why, in
    words the agent can pass on."""


def season_label(date):
    """'2025-26' for a date in the 2025-26 season (the season starts in the autumn)."""
    start = date.year if date.month >= 9 else date.year - 1
    return f"{start}-{(start + 1) % 100:02d}"


class FeatureBuilder:
    def __init__(self):
        seasons = available_seasons()
        mseasons = available_matchup_seasons()
        self.logs = load_player_logs_multi(seasons)
        self.played = self.logs[self.logs["Min"] > 0].reset_index(drop=True)
        self.matchups = add_minutes(add_adjusted_points(load_matchups_multi(mseasons), self.logs))
        # the same exposure ratios the training rows used (fit before the validation season)
        self.ratios = fit_exposure_ratios(self.matchups, before=ratio_cutoff(self.matchups))
        # team id -> abbreviation, from 'GSW vs. LAC' / 'GSW @ LAC'
        self.abbr = (self.logs.assign(A=self.logs["Matchup"].str.split().str[0])
                     .groupby("TeamID")["A"].agg(lambda s: s.mode().iloc[0]).to_dict())
        self.last_date = self.logs["GameDate"].max()
        self._plain_names = self.logs["PlayerName"].map(plain)      # searched by find_player

    # ------------------------------------------------------------ lookups
    def find_player(self, text, limit=10):
        """Players whose name contains the text, most games first."""
        hit = self.logs[self._plain_names.str.contains(re.escape(plain(text)), na=False)]
        if hit.empty:
            return pd.DataFrame(columns=["PlayerID", "PlayerName", "Team", "Games", "LastGame"])
        last = hit.sort_values("GameDate").groupby("PlayerID").tail(1)
        games = self.played[self.played["PlayerID"].isin(last["PlayerID"])].groupby("PlayerID").size()
        out = pd.DataFrame({"PlayerID": last["PlayerID"].to_numpy(),
                            "PlayerName": last["PlayerName"].to_numpy(),
                            "Team": last["TeamID"].map(self.abbr).to_numpy(),
                            "LastGame": last["GameDate"].dt.date.to_numpy()})
        out["Games"] = out["PlayerID"].map(games).fillna(0).astype(int)
        return out.sort_values("Games", ascending=False).head(limit).reset_index(drop=True)

    def find_team(self, team):
        """TeamID from an abbreviation ('DEN') or a TeamID."""
        if isinstance(team, (int, np.integer)) and team in self.abbr:
            return int(team)
        text = str(team).strip().upper()
        for tid, a in self.abbr.items():
            if a.upper() == text:
                return int(tid)
        raise CannotPredict(f"I do not recognise the team '{team}'. Use a three-letter abbreviation such as DEN.")

    def period_of(self, date):
        """A sentence about how the date relates to the modeling seasons, or None for
        dates after the end of our data."""
        date = pd.Timestamp(date).normalize()
        if date > self.last_date:
            return None
        label = season_label(date)
        if label in TEST_SEASONS:
            return "in the test season (2025-26), reserved for the team's one-time final evaluation"
        if label in TRAIN_SEASONS + VAL_SEASONS:
            return "in the 2025-26 season, which the final models never trained on, so this is a fair test of the model"
        return "outside the seasons used for modeling"

    def game_on(self, player_id, date):
        """Who this player's team played on a date, and whether it was home or away,
        read from our game logs (so it only works for dates the data covers).
        Returns a dict with found=True and team / opponent / is_home, or found=False
        and a reason. Never returns the points scored."""
        date = pd.Timestamp(date).normalize()
        if date > self.last_date:
            return {"found": False, "reason": "after_data", "data_through": str(self.last_date.date())}
        mine = self.logs[self.logs["PlayerID"] == player_id].sort_values("GameDate")
        if mine.empty:
            return {"found": False, "reason": "unknown_player"}
        rows = mine[mine["GameDate"] == date]
        if rows.empty:                                  # he may have sat out: use his team's game that night
            before = mine[mine["GameDate"] < date]
            team = int((before if len(before) else mine).iloc[-1 if len(before) else 0]["TeamID"])
            rows = self.logs[(self.logs["TeamID"] == team) & (self.logs["GameDate"] == date)]
            if rows.empty:
                later = self.logs[(self.logs["TeamID"] == team) & (self.logs["GameDate"] > date)]["GameDate"]
                return {"found": False, "reason": "no_game", "team": self.abbr.get(team, str(team)),
                        "next_game_in_data": str(later.min().date()) if len(later) else None}
        r = rows.iloc[0]
        text = r["Matchup"]
        label = season_label(date)
        period = self.period_of(date)
        return {"found": True, "date": str(date.date()), "team": self.abbr.get(int(r["TeamID"]), text.split()[0]),
                "opponent": text.split()[-1], "is_home": " vs. " in text, "season": label, "period": period}

    # ------------------------------------------------------------ the row
    def build_row(self, player_id, opponent, date, is_home):
        """One-row DataFrame with every column the blend reads (cleaned the way
        load_table cleans), plus a few context columns. Raises CannotPredict when
        the model was not trained for this player-game."""
        date = pd.Timestamp(date).normalize()
        opp = self.find_team(opponent)
        season = season_label(date)

        # --- form features: the player's earlier games plus one placeholder row
        hist = self.played[(self.played["PlayerID"] == player_id) & (self.played["GameDate"] < date)]
        if len(hist) < MIN_GAMES:
            raise CannotPredict(f"This player has only {len(hist)} earlier game(s) before {date.date()}; "
                                f"the model needs at least {MIN_GAMES}.")
        cols = ["Season", "GameID", "GameDate", "PlayerID", "BoxPTS", "BoxREB", "BoxAST", "Min"]
        placeholder = pd.DataFrame([{"Season": season, "GameID": "UPCOMING", "GameDate": date,
                                     "PlayerID": player_id, "BoxPTS": np.nan, "BoxREB": np.nan,
                                     "BoxAST": np.nan, "Min": np.nan}])
        frame = add_form_features(pd.concat([hist[cols], placeholder], ignore_index=True))
        row = frame[frame["GameID"] == "UPCOMING"].iloc[0].copy()
        row["PTS_SeasonAvg"] = row["PTS_CareerAvg"] if pd.isna(row["PTS_SeasonAvg"]) else row["PTS_SeasonAvg"]
        row["Min_SeasonAvg"] = row["Min_CareerAvg"] if pd.isna(row["Min_SeasonAvg"]) else row["Min_SeasonAvg"]
        for s_ in ("REB", "AST"):                       # rebounds / assists: same fill as for points
            row[f"{s_}_SeasonAvg"] = row[f"{s_}_CareerAvg"] if pd.isna(row[f"{s_}_SeasonAvg"]) else row[f"{s_}_SeasonAvg"]
        row["RestDays"] = 10.0 if pd.isna(row["RestDays"]) else min(float(row["RestDays"]), 10.0)
        if row["Min_Last10"] < MIN_MPG:
            raise CannotPredict(f"This player averaged {row['Min_Last10']:.1f} minutes over his last 10 games; "
                                f"the model was only trained on players averaging at least {MIN_MPG}.")

        # --- P-Delta features: the opponent's expected rotation for this game
        opp_logs = self.logs[(self.logs["TeamID"] == opp) & (self.logs["Season"] == season)
                             & (self.logs["GameDate"] < date)][
            ["TeamID", "Season", "GameID", "GameDate", "PlayerID", "Min"]]
        pseudo = pd.DataFrame([{"TeamID": opp, "Season": season, "GameID": "UPCOMING",
                                "GameDate": date, "PlayerID": 0, "Min": 0.0}])
        rotation = build_rotation(pd.concat([opp_logs, pseudo], ignore_index=True))
        rotation = rotation[rotation["GameID"] == "UPCOMING"]
        spine_one = pd.DataFrame({"GameID": ["UPCOMING"], "PlayerID": [player_id],
                                  "GameDate": [date], "OppTeamID": [opp]})
        earlier = self.matchups[(self.matchups["PlayerID"] == player_id) & (self.matchups["GameDate"] < date)]
        if rotation.empty or earlier.empty:
            pdelta = {c: 0.0 for c in PDELTA_COLUMNS}      # same as the pipeline: no history -> zeros
        else:
            pdelta = pdelta_features(spine_one, rotation, earlier, self.ratios).iloc[0][PDELTA_COLUMNS].to_dict()

        out = {c: float(row[c]) for c in FEATURE_SETS["form only"] if c != "IsHome"}
        out["IsHome"] = int(bool(is_home))
        out.update({c: float(v) for c, v in pdelta.items()})
        out.update({c: float(row[c]) for c in EXTRA_FORM_COLUMNS})
        out = pd.DataFrame([out])[ALL_COLUMNS + EXTRA_FORM_COLUMNS]
        out["PlayerID"], out["OppTeamID"], out["GameDate"] = player_id, opp, date
        out["HistoryGames"] = len(hist)
        return out


# ----------------------------------------------------------------- predict
def predict_game(fb, player_id, opponent, date, is_home, blend=None):
    """Predict a player's points for one game. Returns a plain dict the agent can
    read. Raises CannotPredict when the model was not trained for this case."""
    if blend is None:
        from final_eval import load_final
        blend, _ = load_final()
    row = fb.build_row(player_id, opponent, date, is_home)
    members = blend.predict_members(row)
    pred = float(blend.predict(row)[0])
    name = fb.logs.loc[fb.logs["PlayerID"] == player_id, "PlayerName"].iloc[-1]
    r = row.iloc[0]
    return {
        "player": name, "player_id": int(player_id),
        "opponent": fb.abbr[int(r["OppTeamID"])], "date": str(pd.Timestamp(date).date()),
        "home": bool(r["IsHome"]),
        "predicted_points": round(pred, 1),
        "model_predictions": {k: round(float(v), 1) for k, v in members.iloc[0].items()},
        "features": {k: round(float(r[k]), 2) for k in
                     ["PTS_SeasonAvg", "PTS_Last10", "PTS_Last5", "PTS_CareerAvg", "Min_Last10",
                      "RestDays", "PDelta_v1", "coverage"]},
        "earlier_games_used": int(r["HistoryGames"]),
        "data_through": str(fb.last_date.date()),
    }


# ----------------------------------------------------------------- checks
def check_matches_table(fb, n=40, seed=0, path=None):
    """Rebuild n already-played rows from history and compare with features.csv
    (cleaned the way load_table cleans). Prints the result; True if all match."""
    from build_spine import usable_rows
    from config import PROCESSED_DIR
    table = pd.read_csv(path or PROCESSED_DIR / "features.csv", parse_dates=["GameDate"],
                        dtype={"GameID": str})
    table = table[usable_rows(table)]
    table = table.sample(n, random_state=seed)
    cols = ALL_COLUMNS
    bad = 0
    for _, t in table.iterrows():
        mine = fb.build_row(int(t["PlayerID"]), int(t["OppTeamID"]), t["GameDate"], bool(t["IsHome"]))
        want = t[cols].astype(float).copy()
        want["PTS_SeasonAvg"] = t["PTS_CareerAvg"] if pd.isna(t["PTS_SeasonAvg"]) else t["PTS_SeasonAvg"]
        want["Min_SeasonAvg"] = t["Min_CareerAvg"] if pd.isna(t["Min_SeasonAvg"]) else t["Min_SeasonAvg"]
        want["RestDays"] = 10.0 if pd.isna(t["RestDays"]) else min(float(t["RestDays"]), 10.0)
        if not np.allclose(mine[cols].iloc[0].astype(float).to_numpy(), want.to_numpy(), atol=1e-9):
            bad += 1
            diff = (mine[cols].iloc[0].astype(float) - want).abs()
            print("  mismatch", t["GameID"], int(t["PlayerID"]), diff[diff > 1e-9].round(6).to_dict())
    print(f"rebuilt rows match features.csv: {bad == 0}  ({n - bad} of {n})")
    return bad == 0


def check_no_leak(fb, n=10, seed=0):
    """Add 100 points to the player's games on and after the date (and to the
    matchup history from that date on): the row for that date must not move."""
    rng = np.random.default_rng(seed)
    pool = fb.played[fb.played["GameDate"] > fb.played["GameDate"].min() + pd.Timedelta(days=200)]
    picks = pool.iloc[rng.choice(len(pool), n, replace=False)]
    good = 0
    for _, g in picks.iterrows():
        opp = fb.find_team(int(fb.logs[(fb.logs["GameID"] == g["GameID"]) & (fb.logs["TeamID"] != g["TeamID"])]["TeamID"].iloc[0]))
        try:
            before = fb.build_row(int(g["PlayerID"]), opp, g["GameDate"], True)
        except CannotPredict:
            good += 1
            continue
        saved_played, saved_match, saved_logs = fb.played, fb.matchups, fb.logs
        fb.played = saved_played.copy()
        fb.logs = saved_logs.copy()
        fb.matchups = saved_match.copy()
        fb.played.loc[fb.played["GameDate"] >= g["GameDate"], "BoxPTS"] += 100
        fb.logs.loc[fb.logs["GameDate"] >= g["GameDate"], ["BoxPTS", "Min"]] += [100, 50]
        fb.matchups.loc[fb.matchups["GameDate"] >= g["GameDate"], ["AdjPts", "PtsScored"]] += 100
        try:
            after = fb.build_row(int(g["PlayerID"]), opp, g["GameDate"], True)
        finally:
            fb.played, fb.logs, fb.matchups = saved_played, saved_logs, saved_match
        same = np.allclose(before[ALL_COLUMNS].to_numpy(dtype=float), after[ALL_COLUMNS].to_numpy(dtype=float))
        good += bool(same)
    print(f"row unchanged when that game and later games are altered: {good == n}  ({good} of {n})")
    return good == n
