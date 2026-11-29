"""Stage 1 (current version): pooled gradient-boosted xFG with play-by-play context.

Trained on all seasons at once with a season feature. Predictions used for player
evaluation are out-of-fold (5 folds, whole games), so no shot's own outcome leaks into
its expected value.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

BASE = ["LOC_X", "LOC_Y", "dist_ft", "abs_angle", "is3", "secs_left", "PERIOD", "action", "season"]
PBP = ["poss_start", "poss_secs", "oreb_secs", "shot_num", "clock_proxy", "margin", "ato",
       "transition", "putback"]


class XFG:
    def __init__(self, use_pbp=True, seasons=None, actions=None, poss_starts=None):
        self.cols = BASE + (PBP if use_pbp else [])
        self.cats = {"season": seasons, "action": actions, "poss_start": poss_starts}

    def X(self, df):
        out = df[self.cols].copy()
        for c, cats in self.cats.items():
            if c in out:
                out[c] = out[c].astype(pd.CategoricalDtype(cats))
        if "margin" in out:
            out["margin"] = out.margin.clip(-30, 30)
        return out

    @staticmethod
    def _model():
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=800, max_leaf_nodes=31,
                                              min_samples_leaf=200, categorical_features="from_dtype",
                                              early_stopping=True, validation_fraction=0.1,
                                              n_iter_no_change=30, random_state=0)

    def fit(self, df):
        self.m = self._model().fit(self.X(df), df.SHOT_MADE_FLAG)
        return self

    def predict(self, df):
        return self.m.predict_proba(self.X(df))[:, 1]

    def cross_fit(self, df, n_folds=5):
        oof = np.zeros(len(df))
        for a, b in GroupKFold(n_folds).split(df, groups=df.GAME_ID):
            m = self._model().fit(self.X(df.iloc[a]), df.SHOT_MADE_FLAG.iloc[a])
            oof[b] = m.predict_proba(self.X(df.iloc[b]))[:, 1]
        return oof


def categories(s):
    return dict(seasons=sorted(s.season.unique()), actions=sorted(s.action.unique()),
                poss_starts=sorted(s.poss_start.dropna().unique()))
