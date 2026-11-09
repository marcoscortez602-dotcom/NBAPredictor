"""
The blended final model: the average of three models that tied for best on
validation. Each member is fit on its own feature set; the blend is the
(equally weighted) mean of their predictions.

Best Validation Models chosen for blend:
1. Ridge alpha=100 on +v1 is the overall best single model.
    It is a regularized linear model with the shrunk P-Delta v1 column.
2. LightGBM default on +both +exposure is the best tree model
3. Gradient boosting shallow on +both +exposure is the second-best tree model.
    Its depth is limited to 2, so it behaves quite differently from LightGBM.

Usage:
    from ensemble_model import EnsembleBlend
    blend = EnsembleBlend().fit(train)          # train = rows from split()
    preds = blend.predict(val)                   # one number per row
    detail = blend.predict_members(val)          # one column per member

Every column any member needs is in the "+both +exposure" feature set, so a
function that builds that set for an upcoming game can feed the blend.

Reads:   nothing (works on DataFrames you pass in)
Writes:  nothing
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from modeling_common import FEATURE_SETS, TARGET


def default_members():
    """name -> (unfitted model, feature set name). Settings are the ones used in the team's experiments."""
    return {
        "Ridge alpha=100 (+v1)": (
            make_pipeline(StandardScaler(), Ridge(alpha=100)),
            "+v1",
        ),
        "LightGBM default (+both +exposure)": (
            LGBMRegressor(
                objective="regression", n_estimators=300, learning_rate=0.03,
                num_leaves=15, max_depth=4, min_child_samples=20, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                random_state=42, n_jobs=-1, verbosity=-1),
            "+both +exposure",
        ),
        "GB shallow (+both +exposure)": (
            GradientBoostingRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=2,
                min_samples_leaf=5, random_state=42),
            "+both +exposure",
        ),
    }


class EnsembleBlend:
    """Weighted average of several models, each with its own feature set."""

    def __init__(self, members=None, weights=None):
        self.members = members if members is not None else default_members()
        names = list(self.members)
        if weights is None:
            weights = {n: 1.0 / len(names) for n in names}
        if set(weights) != set(names):
            raise ValueError("weights must have exactly one entry per member")
        total = sum(weights.values())
        self.weights = {n: w / total for n, w in weights.items()}   # normalised to sum to 1
        self.fitted_ = {}

    @property
    def needed_columns(self):
        """Every column the blend reads."""
        cols = []
        for _, fs in self.members.values():
            cols += [c for c in FEATURE_SETS[fs] if c not in cols]
        return cols

    def fit(self, df):
        """Fit every member on its own feature set using df (needs the TARGET column)."""
        self.fitted_ = {}
        for name, (model, fs) in self.members.items():
            cols = FEATURE_SETS[fs]
            self.fitted_[name] = clone(model).fit(df[cols], df[TARGET])
        return self

    def predict_members(self, df):
        """One column per member, in the same row order as df."""
        if not self.fitted_:
            raise RuntimeError("Call fit() first")
        out = {}
        for name, (_, fs) in self.members.items():
            out[name] = self.fitted_[name].predict(df[FEATURE_SETS[fs]])
        return pd.DataFrame(out, index=df.index)

    def predict(self, df):
        """The blended prediction, one number per row."""
        detail = self.predict_members(df)
        return sum(self.weights[n] * detail[n] for n in detail.columns).to_numpy()