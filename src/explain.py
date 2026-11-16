"""
Explains one prediction: which inputs pushed the blend's number up or down, in
points, using SHAP values.

The blend is an equal-weight average of Ridge, LightGBM and a shallow gradient
boosting model. Each member's SHAP values are exact (Ridge: coefficient x how far
the input is from the training average; the two tree models: TreeExplainer), and
an average of models has the average of its members' SHAP values, so the result
explains the final blend itself, not just one member. A check inside explain()
confirms that

    base value + sum of all contributions = the blend's prediction

Output of explain():
    base_points     the average prediction over the training rows
    prediction      the blend's prediction for this game
    groups          contributions added up by theme (recent scoring, minutes, matchup, ...)
    top_features    the individual inputs with the largest effect, with their values

Needs:   pip install shap
Reads:   nothing (works on the blend and a one-row DataFrame)
Writes:  nothing
"""
import numpy as np
import pandas as pd

GROUPS = {
    "scoring history (season, career, last 5 and 10)": ["PTS_SeasonAvg", "PTS_CareerAvg", "PTS_Last5", "PTS_Last10"],
    "minutes and role": ["Min_SeasonAvg", "Min_Last5", "Min_Last10"],
    "home or away": ["IsHome"],
    "rest": ["RestDays"],
    "experience": ["GamesBefore"],
    "matchup (P-Delta)": ["PDelta_v1", "PDelta_v2", "coverage", "PairMinWtd"],
}
LABELS = {
    "PTS_SeasonAvg": "season scoring average", "PTS_CareerAvg": "scoring average since 2021-22",
    "PTS_Last5": "points, last 5 games", "PTS_Last10": "points, last 10 games",
    "Min_SeasonAvg": "season minutes average", "Min_Last5": "minutes, last 5 games",
    "Min_Last10": "minutes, last 10 games", "IsHome": "home game (1) or away (0)",
    "RestDays": "days of rest", "GamesBefore": "games played before",
    "PDelta_v1": "P-Delta v1", "PDelta_v2": "P-Delta v2",
    "coverage": "share of opponent rotation he has faced", "PairMinWtd": "matchup exposure (minutes)",
}
_GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}


class BlendExplainer:
    """Builds the explainers once; explain() is then fast."""

    def __init__(self, blend):
        try:
            import shap
        except ImportError:
            raise ImportError("The shap package is missing. Run: pip install shap")
        from modeling_common import FEATURE_SETS
        self.blend = blend
        self.features = {n: FEATURE_SETS[fs] for n, (_, fs) in blend.members.items()}
        self.kind, self.tree = {}, {}
        for name, model in blend.fitted_.items():
            if hasattr(model, "steps"):                       # scaler + Ridge
                self.kind[name] = "linear"
            else:
                self.kind[name] = "tree"
                self.tree[name] = shap.TreeExplainer(model)

    def _member(self, name, x):
        """(base value, {feature: contribution}) for one member and one-row frame x."""
        cols = self.features[name]
        model = self.blend.fitted_[name]
        if self.kind[name] == "linear":
            scaler, ridge = model.steps[0][1], model.steps[-1][1]
            phi = ridge.coef_ * (x[cols].to_numpy(float)[0] - scaler.mean_) / scaler.scale_
            return float(ridge.intercept_), dict(zip(cols, phi))
        ex = self.tree[name]
        phi = np.asarray(ex.shap_values(x[cols]))[0]
        return float(np.ravel(ex.expected_value)[0]), dict(zip(cols, phi))

    def explain(self, row, top=5):
        """row: a one-row DataFrame with the blend's columns (from build_row)."""
        base, contrib = 0.0, {}
        for name, w in self.blend.weights.items():
            b, phi = self._member(name, row)
            base += w * b
            for f, v in phi.items():
                contrib[f] = contrib.get(f, 0.0) + w * float(v)
        prediction = float(self.blend.predict(row)[0])
        gap = abs(base + sum(contrib.values()) - prediction)
        if gap > 1e-3:
            raise ValueError(f"SHAP values do not add up to the prediction (off by {gap:.4f})")

        groups = {}
        for f, v in contrib.items():
            groups[_GROUP_OF.get(f, "other")] = groups.get(_GROUP_OF.get(f, "other"), 0.0) + v
        r = row.iloc[0]
        ranked = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:top]
        return {
            "base_points": round(base, 1),
            "prediction": round(prediction, 1),
            "groups": [{"group": g, "points": round(v, 1)}
                       for g, v in sorted(groups.items(), key=lambda kv: -abs(kv[1]))],
            "top_features": [{"feature": LABELS.get(f, f), "value": round(float(r[f]), 2),
                              "points": round(v, 2)} for f, v in ranked],
        }
