"""
The tools the Claude agent can call. Each tool is an ordinary function that
returns a plain dictionary; Claude decides which to call and in what order, and
every number it reports comes from one of these results.

Tools:
    find_player        player name -> PlayerID (needed by the other tools)
    get_game           who a player's team played on a date, and home or away (from our game logs)
    get_player_form    recent points, rebounds, assists and minutes before a date
    get_matchup_info   P-Delta and coverage for a player against an opponent (points)
    predict_stat       the final blend's prediction of points, rebounds or assists for one game,
                       with an 80% range
    explain_prediction why the model predicted that number (SHAP, in the stat's own units)
    compare_players    predictions for several players side by side, for any one stat

Errors are returned as {"error": "..."} instead of raised, so the agent can read
them and recover (for example by asking the user which player they meant).

Points use models/ensemble_blend_final.joblib and models/range_model_final.joblib
(optional). Rebounds and assists use models/<stat>_blend_final.joblib and
models/<stat>_range_final.joblib (made by python src/stat_models.py fit / fit-ranges);
a stat whose model has not been fit says so instead of guessing. Without a range, the
result carries the model's typical error on validation instead.

Reads:   data through agent_features.FeatureBuilder and the model files above
Writes:  nothing
"""
import numpy as np
import pandas as pd

from agent_features import CannotPredict, FeatureBuilder, season_label
from prediction_ranges import load_range_model
from stat_models import build_stat_row, load_stat_model, load_stat_ranges

STATS = ["points", "rebounds", "assists"]
SHORT = {"points": "PTS", "rebounds": "REB", "assists": "AST"}
# Validation MAE of the points blend (2024-25). Rebounds and assists read theirs from the model's record.
TYPICAL_ERROR = {"points": 5.0, "rebounds": 2.0, "assists": 1.5}
TYPICAL_ERROR_POINTS = TYPICAL_ERROR["points"]       # kept for older code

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
     "description": "A player's recent numbers before a date: points, rebounds and assists (season average, last 5 "
                    "and last 10 games), minutes, his points average since our data starts (2021-22, not his full "
                    "career) and his last five games. Use it to describe how a player has been playing.",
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
                    "scoring (P-Delta, a points measure). Report pdelta_v1_percent_of_baseline (positive = scored more "
                    "than his own average against those defenders); never convert it into points. "
                    "'coverage' is the share of the opponent's rotation he has faced; low coverage means the "
                    "signal is weak. In our tests P-Delta adds only a very small improvement to predictions.",
     "input_schema": {"type": "object",
                      "properties": {"player_id": {"type": "integer"},
                                     "opponent": {"type": "string", "description": "Team abbreviation or name, e.g. DEN or Nuggets; leave out to look it up from the date"},
                                     "date": {"type": "string", "description": "YYYY-MM-DD"}},
                      "required": ["player_id", "date"]}},
    {"name": "predict_stat",
     "description": "Predict how many points, rebounds or assists a player will have in one game, using the team's "
                    "final model for that stat (an average of three models). Returns the prediction, an 80% range "
                    "(range_low to range_high), each model's prediction and the inputs it used. For a full stat line "
                    "call it once per stat.",
     "input_schema": {"type": "object",
                      "properties": {"player_id": {"type": "integer"},
                                     "stat": {"type": "string", "enum": STATS, "description": "points (default), rebounds or assists"},
                                     "opponent": {"type": "string", "description": "Team abbreviation or name; leave out to look it up from the date"},
                                     "date": {"type": "string", "description": "YYYY-MM-DD"},
                                     "is_home": {"type": "boolean", "description": "true if the player's team is at home; leave out to look it up from the date"}},
                      "required": ["player_id", "date"]}},
    {"name": "explain_prediction",
     "description": "Explain why the model predicted what it did for one stat: how much each theme (the player's own "
                    "history, minutes, opponent tendencies or matchup, home or away, rest) added to or took from the "
                    "average player-game, plus the individual inputs with the biggest effect, in the stat's own units. "
                    "Use it for 'why' questions.",
     "input_schema": {"type": "object",
                      "properties": {"player_id": {"type": "integer"},
                                     "stat": {"type": "string", "enum": STATS, "description": "points (default), rebounds or assists"},
                                     "opponent": {"type": "string", "description": "Team abbreviation or name; leave out to look it up from the date"},
                                     "date": {"type": "string", "description": "YYYY-MM-DD"},
                                     "is_home": {"type": "boolean", "description": "leave out to look it up from the date"}},
                      "required": ["player_id", "date"]}},
    {"name": "compare_players",
     "description": "Predict one stat (points by default) for several players on the same date and rank them, for "
                    "questions like 'who should I start?'. Opponent and home/away are looked up from the date when left out.",
     "input_schema": {"type": "object",
                      "properties": {"date": {"type": "string", "description": "YYYY-MM-DD"},
                                     "stat": {"type": "string", "enum": STATS, "description": "points (default), rebounds or assists"},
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
        self.ranges, self.range_meta = load_range_model()    # points ranges; None until fit
        self._bundles, self._explainers = {}, {}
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

        def avg(frame, col):
            return round(float(frame[col].mean()), 1) if len(frame) else None

        return {
            "player": name, "before": str(date.date()), "games_in_data": int(len(hist)),
            "season_games": int(len(season)),
            "points_season_avg": avg(season, "BoxPTS"), "points_last5": avg(last5, "BoxPTS"),
            "points_last10": avg(hist.tail(10), "BoxPTS"),
            "points_avg_since_data_start": avg(hist, "BoxPTS"),
            "rebounds_season_avg": avg(season, "BoxREB"), "rebounds_last5": avg(last5, "BoxREB"),
            "rebounds_last10": avg(hist.tail(10), "BoxREB"),
            "assists_season_avg": avg(season, "BoxAST"), "assists_last5": avg(last5, "BoxAST"),
            "assists_last10": avg(hist.tail(10), "BoxAST"),
            "data_starts": str(self.fb.logs["Season"].min()),
            "minutes_last10": avg(hist.tail(10), "Min"),
            "last_five_games": [{"date": str(r.GameDate.date()), "matchup": r.Matchup, "minutes": float(r.Min),
                                 "points": int(r.BoxPTS), "rebounds": int(r.BoxREB), "assists": int(r.BoxAST)}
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
                    "mean little matchup information. It is a points measure only.",
        }

    # ------------------------------------------------------------ one stat
    def _stat(self, stat):
        stat = (stat or "points").strip().lower()
        if stat not in STATS:
            raise CannotPredict(f"I can predict points, rebounds or assists, not '{stat}'.")
        return stat

    def _bundle(self, stat):
        """The blend, its record and the range model for one stat (loaded once)."""
        if stat not in self._bundles:
            if stat == "points":
                self._bundles[stat] = {"blend": self.blend, "meta": None,
                                       "ranges": self.ranges, "range_meta": self.range_meta}
            else:
                blend, meta = load_stat_model(stat)
                if blend is None:
                    raise CannotPredict(f"The {stat} model has not been set up yet on this computer. "
                                        f"Run: python src/stat_models.py fit {stat}")
                ranges, range_meta = load_stat_ranges(stat)
                self._bundles[stat] = {"blend": blend, "meta": meta, "ranges": ranges, "range_meta": range_meta}
        return self._bundles[stat]

    def _row(self, stat, player_id, opponent_id, date, is_home):
        if stat == "points":
            return self.fb.build_row(player_id, opponent_id, date, is_home)
        return build_stat_row(self.fb, stat, player_id, opponent_id, date, is_home)

    def _typical_error(self, stat, meta):
        if stat == "points" or meta is None:
            return TYPICAL_ERROR[stat]
        return round(float(meta["validation_MAE_train_only"]), 1)

    def _predict_stat(self, player_id, date, stat="points", opponent=None, is_home=None):
        stat = self._stat(stat)
        opponent, is_home = self._resolve(player_id, opponent, date, is_home)
        b = self._bundle(stat)
        row = self._row(stat, player_id, self._team(opponent), date, is_home)
        members = b["blend"].predict_members(row)
        pred = round(float(b["blend"].predict(row)[0]), 1)
        r = row.iloc[0]
        s = SHORT[stat]
        shown = [f"{s}_SeasonAvg", f"{s}_Last10", f"{s}_Last5", f"{s}_CareerAvg", "Min_Last10", "RestDays"]
        shown += (["PDelta_v1", "coverage"] if stat == "points" else
                  [c for c in b["blend"].columns if c.startswith("Opp_")])
        out = {
            "stat": stat, "player": self.fb.logs.loc[self.fb.logs["PlayerID"] == player_id, "PlayerName"].iloc[-1],
            "player_id": int(player_id), "opponent": self.fb.abbr[int(r["OppTeamID"])],
            "date": str(pd.Timestamp(date).date()), "home": bool(r["IsHome"]),
            "predicted": pred,
            "model_predictions": {k: round(float(v), 1) for k, v in members.iloc[0].items()},
            "features": {k: round(float(r[k]), 2) for k in shown},
            "earlier_games_used": int(r["HistoryGames"]), "data_through": self.data_through,
            "typical_error": self._typical_error(stat, b["meta"]),
        }
        period = self.fb.period_of(date)
        if period:
            out["date_note"] = f"About this date: it is {period}."
        if b["ranges"] is not None:
            low, high = b["ranges"].predict_range(row, point=[pred])
            out["range_low"] = int(np.floor(low[0]))
            out["range_high"] = int(np.ceil(high[0]))
            out["range_level"] = "80%"
            out["range_note"] = (
                f"About 8 in 10 games like this should land between range_low and range_high. In our "
                f"validation check, {b['range_meta']['validation_check_coverage']:.0%} of actual games did. "
                f"One game in five lands outside, so a single result can still surprise.")
        return out

    def _explain_prediction(self, player_id, date, stat="points", opponent=None, is_home=None):
        stat = self._stat(stat)
        opponent, is_home = self._resolve(player_id, opponent, date, is_home)
        b = self._bundle(stat)
        if stat not in self._explainers:
            from explain import BlendExplainer
            self._explainers[stat] = BlendExplainer(b["blend"])
        row = self._row(stat, player_id, self._team(opponent), date, is_home)
        name = self.fb.logs.loc[self.fb.logs["PlayerID"] == player_id, "PlayerName"].iloc[-1]
        out = self._explainers[stat].explain(row)
        out.update({"stat": stat, "player": name, "opponent": self.fb.abbr[int(row.iloc[0]["OppTeamID"])],
                    "date": str(pd.Timestamp(date).date()),
                    "note": f"base_value is the average prediction of {stat} over all training games. Each group's "
                            f"points are how far that theme moved this prediction above (+) or below (-) that average, "
                            f"in {stat}; base_value plus all groups equals the prediction. Explains the model, not what "
                            f"causes {stat}. P-Delta (points only) is one small piece of the matchup group."})
        return out

    def _compare_players(self, date, players, stat="points"):
        stat = self._stat(stat)
        if not players or len(players) < 2:
            return {"error": "Give at least two players to compare."}
        results = [self._predict_stat(p["player_id"], date, stat, p.get("opponent"), p.get("is_home")) for p in players]
        ranked = sorted(results, key=lambda r: -r["predicted"])
        gap = round(ranked[0]["predicted"] - ranked[1]["predicted"], 1)
        typical = ranked[0]["typical_error"]
        return {
            "stat": stat, "date": str(pd.Timestamp(date).date()),
            "ranking": [{"player": r["player"], "opponent": r["opponent"], "home": r["home"],
                         "predicted": r["predicted"],
                         **({"range_low": r["range_low"], "range_high": r["range_high"]} if "range_low" in r else {})}
                        for r in ranked],
            "gap_between_top_two": gap,
            "typical_error": typical,
            "note": ("The gap is smaller than half the model's typical error, so this is close to a toss-up."
                     if gap < typical / 2 else
                     "The top pick is ahead by more than half the model's typical error, but a single game is noisy."),
        }
