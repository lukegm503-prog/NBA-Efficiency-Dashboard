"""Shot preparation shared by every stage: zone families, distance and angle, game clock,
and the top shot descriptions (prepare). The spline logistic model below was the first
version of stage 1 and is kept for comparison; the current expected FG% model is the
gradient-boosted one in xfg_gbm.py.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer

FAMILY = {
    "Restricted Area": "Rim",
    "In The Paint (Non-RA)": "Paint",
    "Mid-Range": "Mid-range",
    "Left Corner 3": "Corner 3",
    "Right Corner 3": "Corner 3",
    "Above the Break 3": "Above-break 3",
}
FAMILIES = ["Rim", "Paint", "Mid-range", "Corner 3", "Above-break 3"]


def prepare(shots: pd.DataFrame, top_actions=None) -> pd.DataFrame:
    s = shots[shots.SHOT_ZONE_BASIC.isin(FAMILY)].copy()  # drops backcourt heaves
    s["family"] = s.SHOT_ZONE_BASIC.map(FAMILY)
    s["is3"] = s.SHOT_TYPE.str.startswith("3").astype(int)
    s["dist_ft"] = np.hypot(s.LOC_X, s.LOC_Y) / 10
    s["angle"] = np.degrees(np.arctan2(s.LOC_X, s.LOC_Y.clip(lower=-50) + 1e-6))
    s["abs_angle"] = s.angle.abs()
    s["secs_left"] = s.MINUTES_REMAINING * 60 + s.SECONDS_REMAINING
    s["late_clock"] = (s.secs_left <= 3).astype(int)  # end-of-quarter heaves
    if top_actions is None:
        top_actions = s.ACTION_TYPE.value_counts().index[:30]
    s["action"] = s.ACTION_TYPE.where(s.ACTION_TYPE.isin(top_actions), "Other")
    s["period_c"] = s.PERIOD.clip(upper=5).astype(str)  # all OTs pooled
    return s


def _interact_is3(X):
    # angle spline that only applies behind the arc (corner vs wing vs top of key)
    X = np.asarray(X, dtype=float)
    return X[:, :1] * X[:, 1:2]


def make_model(C=1.0, season=False):
    ct = ColumnTransformer([
        ("dist", SplineTransformer(n_knots=12, degree=3, extrapolation="linear"), ["dist_ft"]),
        ("angle", SplineTransformer(n_knots=8, degree=3), ["abs_angle"]),
        ("ang3", make_pipeline(FunctionTransformer(_interact_is3),
                               SplineTransformer(n_knots=6, degree=3)), ["is3", "abs_angle"]),
        ("clock", SplineTransformer(n_knots=6, degree=3), ["secs_left"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["action", "period_c"] + (["season"] if season else [])),
        ("bin", "passthrough", ["is3", "late_clock"]),
    ])
    return make_pipeline(ct, LogisticRegression(C=C, max_iter=3000))


def cross_fit(s: pd.DataFrame, n_folds=5, C=1.0, season=False, weights=None) -> np.ndarray:
    """Out-of-fold xFG. Folds are whole games, so no game is split across folds."""
    oof = np.zeros(len(s))
    for tr, te in GroupKFold(n_splits=n_folds).split(s, groups=s.GAME_ID):
        kw = {} if weights is None else {"logisticregression__sample_weight": np.asarray(weights)[tr]}
        m = make_model(C, season).fit(s.iloc[tr], s.SHOT_MADE_FLAG.iloc[tr], **kw)
        oof[te] = m.predict_proba(s.iloc[te])[:, 1]
    return oof
