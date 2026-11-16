"""
The tools the Claude agent can call. Each tool is an ordinary function that
returns a plain dictionary; Claude decides which to call and in what order, and
every number it reports comes from one of these results.

Tools:
    find_player        player name -> PlayerID (needed by the other tools)
    get_game           who a player's team played on a date, and home or away (from our game logs)
    get_player_form    recent scoring and minutes before a date
    get_matchup_info   P-Delta and coverage for a player against an opponent
    predict_points     the final blend's prediction for one game, with an 80% range
    compare_players    predictions for several players side by side

Errors are returned as {"error": "..."} instead of raised, so the agent can read
them and recover (for example by asking the user which player they meant).

    explain_prediction why the model predicted that number (SHAP, in points)

predict_points also returns an 80% range when models/range_model_final.joblib exists
(made by `python src/prediction_ranges.py fit`); without it, it falls back to the
model's typical error on validation (about 5 points).

Reads:   data through agent_features.FeatureBuilder, models/ensemble_blend_final.joblib,
         models/range_model_final.joblib (optional)
Writes:  nothing
"""
import numpy as np
import pandas as pd

from prediction_ranges import load_range_model
from agent_features import CannotPredict, FeatureBuilder, predict_game, season_label

# Validation MAE of the blend (2024-25). A rough guide to "how far off", not a range.
TYPICAL_ERROR_POINTS = 5.0

TEAM_ALIASES = {       # abbreviation -> names a user might type (lowercase, matched exactly)
    "ATL": ["hawks", "atlanta", "atlanta hawks"], "BOS": ["celtics", "boston", "boston celtics"],
    "BKN": ["nets", "brooklyn", "brooklyn nets"], "CHA": ["hornets", "charlotte", "charlotte hornets"],
    "CHI": ["bulls", "chicago", "chicago bulls"], "CLE": ["cavaliers", "cavs", "cleveland", "cleveland cavaliers"],
    "DAL": ["mavericks", "mavs", "dallas", "dallas mavericks"], "DEN": ["nuggets", "denver", "denver nuggets"],
    "DET": ["pistons", "detroit", "detroit pistons"], "GSW": ["warriors", "golden state", "golden state warriors"],
    "HOU": ["rockets", "houston", "houston rockets"], "IND": ["pacers", "indiana", "indiana pacers"],
    "LAC": ["clippers", "la clippers", "los angeles clippers"], "LAL": ["lakers", "la lakers", "los angeles lakers"],
    "MEM": ["grizzlies", "memphis", "memphis grizzlies"], "MIA": ["heat", "miami", "miami heat"],
    "MIL": ["bucks", "milwaukee", "milwaukee bucks"],
    "MIN": ["timberwolves", "wolves", "minnesota", "minnesota timberwolves"],
    "NOP": ["pelicans", "new orleans", "new orleans pelicans"], "NYK": ["knicks", "new york", "new york knicks"],
    "OKC": ["thunder", "oklahoma city", "oklahoma city thunder"], "ORL": ["magic", "orlando", "orlando magic"],
    "PHI": ["76ers", "sixers", "philadelphia", "philadelphia 76ers"], "PHX": ["suns", "phoenix", "phoenix suns"],
    "POR": ["trail blazers", "blazers", "portland", "portland trail blazers"],
    "SAC": ["kings", "sacramento", "sacramento kings"], "SAS": ["spurs", "san antonio", "san antonio spurs"],
    "TOR": ["raptors", "toronto", "toronto raptors"], "UTA": ["jazz", "utah", "utah jazz"],
    "WAS": ["wizards", "washington", "washington wizards"],
}

TOOL_SCHEMAS = [
    {"name": "find_player",
     "description": "Look up a player by (part of) his name. Returns matching players with their PlayerID, "
                    "team, number of games in the data and date of his last game. Call this first to get a "
                    "PlayerID; if several players match, ask the user which one they mean.",
     "input_schema": {"type": "object",
                      "properties": {"name": {"type": "string", "description": "Part of the player's name, e.g. 'Curry'"}},
                      "required": ["name"]}},
    {"name": "get_player_form",
     "description": "A player's recent scoring and minutes before a date: season average, last 5 and last 10 "
                    "game averages, his average since our data starts (2021-22, not his full career) and his last five games. Use it to describe how a player "
                    "has been playing.",
     "input_schema": {"type": "object",
                      "properties": {"player_id": {"type": "integer"},
                                     "date": {"type": "string", "description": "YYYY-MM-DD; only earlier games are used"}},
                      "required": ["player_id", "date"]}},
    {"name": "get_game",
     "description": "Look up who a player's team played on a date and whether it was a home or away game, from "
                    "our game logs. Works for any date up to the end of our data. For later dates it cannot know the "
                    "schedule: then ask the user for the opponent and home or away. Also says if the date is in "
                    "data the model was trained on.",
     "input_schema": {"type": "object",
                      "properties": {"player_id": {"type": "integer"},
                                     "date": {"type": "string", "description": "YYYY-MM-DD"}},
                      "required": ["player_id", "date"]}},
    {"name": "get_matchup_info",
     "description": "How a player's history against the opponent's expected rotation compares with his usual "
                    "scoring (P-Delta). Report pdelta_v1_percent_of_baseline (positive = scored more than his own average "
                    "against those defenders); never convert it into points. "
                    "'coverage' is the share of the opponent's rotation he has faced; low coverage means the "
                    "signal is weak. In our tests P-Delta adds only a very small improvement to predictions.",
     "input_schema": {"type": "object",
                      "properties": {"player_id": {"type": "integer"},
                                     "opponent": {"type": "string", "description": "Team abbreviation or name, e.g. DEN or Nuggets; leave out to look it up from the date"},
                                     "date": {"type": "string", "description": "YYYY-MM-DD"}},
                      "required": ["player_id", "date"]}},
    {"name": "predict_points",
     "description": "Predict how many points a player will score in one game, using the team's final model "
                    "(an average of three models). Returns the prediction, an 80% range (range_low to range_high), "
                    "each model's prediction and the inputs it used. If there is no range, the model's typical "
                    "error is about 5 points.",
     "input_schema": {"type": "object",
                      "properties": {"player_id": {"type": "integer"},
                                     "opponent": {"type": "string", "description": "Team abbreviation or name; leave out to look it up from the date"},
                                     "date": {"type": "string", "description": "YYYY-MM-DD"},
                                     "is_home": {"type": "boolean", "description": "true if the player's team is at home; leave out to look it up from the date"}},
                      "required": ["player_id", "date"]}},
    {"name": "explain_prediction",
     "description": "Explain why the model predicted what it did: how many points each theme (recent scoring, "
                    "minutes, matchup, home or away, rest) added to or took from the average player-game, plus the "
                    "individual inputs with the biggest effect. Use it for 'why' questions.",
     "input_schema": {"type": "object",
                      "properties": {"player_id": {"type": "integer"},
                                     "opponent": {"type": "string", "description": "Team abbreviation or name; leave out to look it up from the date"},
                                     "date": {"type": "string", "description": "YYYY-MM-DD"},
                                     "is_home": {"type": "boolean", "description": "leave out to look it up from the date"}},
                      "required": ["player_id", "date"]}},
    {"name": "compare_players",
     "description": "Predict points for several players on the same date and rank them, for questions like "
                    "'who should I start?'. Opponent and home/away are looked up from the date when left out.",
     "input_schema": {"type": "object",
                      "properties": {"date": {"type": "string", "description": "YYYY-MM-DD"},
                                     "players": {"type": "array",
                                                 "items": {"type": "object",
                                                           "properties": {"player_id": {"type": "integer"},
                                                                          "opponent": {"type": "string"},
                                                                          "is_home": {"type": "boolean"}},
                                                           "required": ["player_id"]}}},
                      "required": ["date", "players"]}},
]


class AgentTools:
    def __init__(self, fb=None, blend=None):
        self.fb = fb or FeatureBuilder()
        if blend is None:
            from final_eval import load_final
            blend, _ = load_final()
        self.blend = blend
        self.ranges, self.range_meta = load_range_model()    # None until the range model is fit
        self._explainer = None
        self.schemas = TOOL_SCHEMAS

    @property
    def data_through(self):
        return str(self.fb.last_date.date())

    # ------------------------------------------------------------ dispatch
    def run(self, name, args):
        """Run one tool by name. Never raises: problems come back as {'error': ...}."""
        fn = getattr(self, f"_{name}", None) if name in {s["name"] for s in self.schemas} else None
        if fn is None:
            return {"error": f"Unknown tool '{name}'."}
        try:
            return fn(**args)
        except CannotPredict as e:
            return {"error": str(e)}
        except TypeError as e:
            return {"error": f"Bad arguments for {name}: {e}"}
        except Exception as e:                       # keep the agent loop alive
            return {"error": f"{name} failed: {type(e).__name__}: {e}"}

    def _team(self, text):
        """Accept an abbreviation, a TeamID, or a team name / nickname."""
        t = str(text).strip().lower()
        for abbr, names in TEAM_ALIASES.items():
            if t == abbr.lower() or t in names:
                return self.fb.find_team(abbr)
        try:
            return self.fb.find_team(text)
        except CannotPredict:
            raise CannotPredict(f"I do not recognise the team '{text}'. Use a team name such as Nuggets, or an abbreviation such as DEN.")

    def _resolve(self, player_id, opponent, date, is_home):
        """Fill in a missing opponent or home/away from our game logs. If the user gave
        an opponent that disagrees with the logs, say so instead of guessing."""
        if opponent is not None and is_home is not None:
            return opponent, bool(is_home)
        game = self.fb.game_on(player_id, date)
        if not game["found"]:
            why = {"after_data": f"The date is after the end of our data ({self.data_through}), so I cannot look up "
                                 f"the schedule. Ask the user who the opponent is and whether the player's team is at home.",
                   "no_game": f"Our data shows no game for {game.get('team')} on that date"
                              + (f" (their next game in the data is {game['next_game_in_data']})."
                                 if game.get("next_game_in_data") else "."),
                   "unknown_player": "No games found for this player."}[game["reason"]]
            raise CannotPredict(why)
        if opponent is not None and self._team(opponent) != self.fb.find_team(game["opponent"]):
            raise CannotPredict(f"Our data shows {game['team']} played {game['opponent']} that day, not {opponent}.")
        return game["opponent"] if opponent is None else opponent, game["is_home"] if is_home is None else bool(is_home)

    # ------------------------------------------------------------ tools
    def _get_game(self, player_id, date):
        game = self.fb.game_on(player_id, date)
        if not game["found"]:
            self._resolve(player_id, None, date, None)       # raises with the right message
        return game

    def _find_player(self, name):
        found = self.fb.find_player(name)
        if found.empty:
            return {"error": f"No player found matching '{name}'."}
        return {"matches": found.assign(LastGame=found["LastGame"].astype(str)).to_dict("records")}

    def _get_player_form(self, player_id, date):
        date = pd.Timestamp(date).normalize()
        hist = self.fb.played[(self.fb.played["PlayerID"] == player_id)
                              & (self.fb.played["GameDate"] < date)].sort_values("GameDate")
        if hist.empty:
            return {"error": "No games for this player before that date."}
        season = hist[hist["Season"] == season_label(date)]
        last5 = hist.tail(5)
        name = self.fb.logs.loc[self.fb.logs["PlayerID"] == player_id, "PlayerName"].iloc[-1]
        return {
            "player": name, "before": str(date.date()), "games_in_data": int(len(hist)),
            "season_games": int(len(season)),
            "points_season_avg": round(float(season["BoxPTS"].mean()), 1) if len(season) else None,
            "points_last5": round(float(last5["BoxPTS"].mean()), 1),
            "points_last10": round(float(hist.tail(10)["BoxPTS"].mean()), 1),
            "points_avg_since_data_start": round(float(hist["BoxPTS"].mean()), 1),
            "data_starts": str(self.fb.logs["Season"].min()),
            "minutes_last10": round(float(hist.tail(10)["Min"].mean()), 1),
            "last_five_games": [{"date": str(r.GameDate.date()), "matchup": r.Matchup,
                                 "minutes": float(r.Min), "points": int(r.BoxPTS)}
                                for r in last5.itertuples()],
        }

    def _get_matchup_info(self, player_id, date, opponent=None):
        opponent, _ = self._resolve(player_id, opponent, date, None) if opponent is None else (opponent, None)
        row = self.fb.build_row(player_id, self._team(opponent), date, True).iloc[0]
        when = pd.Timestamp(date).normalize()
        mine = self.fb.matchups[(self.fb.matchups["PlayerID"] == player_id) & (self.fb.matchups["GameDate"] < when)]
        baseline = float(mine["AdjPts"].sum() / mine["Minutes"].sum()) if len(mine) and mine["Minutes"].sum() > 0 else None
        v1 = float(row["PDelta_v1"])
        pct = round(100 * v1 / baseline, 1) if baseline else None
        return {
            "opponent": self.fb.abbr[int(row["OppTeamID"])], "date": str(when.date()),
            "pdelta_v1": round(v1, 3),
            "pdelta_v1_percent_of_baseline": pct,
            "pdelta_v2": round(float(row["PDelta_v2"]), 3),
            "coverage": round(float(row["coverage"]), 2),
            "note": "P-Delta compares how this player has scored against the opponent's expected rotation with "
                    "his own overall scoring rate in tracked matchups. Use pdelta_v1_percent_of_baseline: "
                    "positive means he has scored that much more than his own average against those defenders, "
                    "negative means less. The units are tracked-matchup minutes, not game minutes, so do NOT "
                    "multiply it by minutes played or add it to the prediction. Values near 0 or low coverage "
                    "mean little matchup information.",
        }

    def _predict_points(self, player_id, date, opponent=None, is_home=None):
        opponent, is_home = self._resolve(player_id, opponent, date, is_home)
        out = predict_game(self.fb, player_id, self._team(opponent), date, is_home, blend=self.blend)
        out["typical_error_points"] = TYPICAL_ERROR_POINTS
        period = self.fb.period_of(date)
        if period:
            out["date_note"] = f"About this date: it is {period}."
        if self.ranges is not None:
            row = self.fb.build_row(player_id, self._team(opponent), date, is_home)
            low, high = self.ranges.predict_range(row, point=[out["predicted_points"]])
            out["range_low"] = int(np.floor(low[0]))
            out["range_high"] = int(np.ceil(high[0]))
            out["range_level"] = "80%"
            out["range_note"] = (
                f"About 8 in 10 games like this should land between range_low and range_high. In our "
                f"validation check, {self.range_meta['validation_check_coverage']:.0%} of actual games did. "
                f"One game in five lands outside, so a single result can still surprise.")
        return out

    def _explain_prediction(self, player_id, date, opponent=None, is_home=None):
        opponent, is_home = self._resolve(player_id, opponent, date, is_home)
        if self._explainer is None:
            from explain import BlendExplainer
            self._explainer = BlendExplainer(self.blend)
        row = self.fb.build_row(player_id, self._team(opponent), date, is_home)
        name = self.fb.logs.loc[self.fb.logs["PlayerID"] == player_id, "PlayerName"].iloc[-1]
        out = self._explainer.explain(row)
        out.update({"player": name, "opponent": self.fb.abbr[int(row.iloc[0]["OppTeamID"])],
                    "date": str(pd.Timestamp(date).date()),
                    "note": "base_points is the average prediction over all training games. Each group's points "
                            "are how far that theme moved this prediction above (+) or below (-) that average; "
                            "base_points plus all groups equals the prediction. Explains the model, not "
                            "what causes scoring. P-Delta is one small piece of the matchup group."})
        return out

    def _compare_players(self, date, players):
        if not players or len(players) < 2:
            return {"error": "Give at least two players to compare."}
        results = []
        for p in players:
            r = self._predict_points(p["player_id"], date, p.get("opponent"), p.get("is_home"))
            results.append(r)
        ranked = sorted(results, key=lambda r: -r["predicted_points"])
        gap = round(ranked[0]["predicted_points"] - ranked[1]["predicted_points"], 1)
        return {
            "date": str(pd.Timestamp(date).date()),
            "ranking": [{"player": r["player"], "opponent": r["opponent"], "home": r["home"],
                         "predicted_points": r["predicted_points"],
                         **({"range_low": r["range_low"], "range_high": r["range_high"]} if "range_low" in r else {})}
                        for r in ranked],
            "gap_between_top_two": gap,
            "typical_error_points": TYPICAL_ERROR_POINTS,
            "note": ("The gap is smaller than the model's typical error, so this is close to a toss-up."
                     if gap < TYPICAL_ERROR_POINTS / 2 else
                     "The top pick is ahead by more than half the model's typical error, but a single game is noisy."),
        }
