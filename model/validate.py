"""Out-of-sample check of the two-stage model.

    python model/validate.py            # uses tables/_scored_shots.parquet from build_tables.py

Everything is fit on shots before Jan 16, 2026 and scored on the rest of the 2025-26 regular
season, which no model has seen:
  - log loss of four predictors of each shot: league average, zone averages, expected FG%
    (stage 1), and expected FG% plus player shot-making skill (stage 2)
  - for players with 100+ test shots: how far predicted makes were from actual makes (RMSE),
    and how often the 80% interval contained the actual number
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from hier import HierSkill
from xfg_gbm import XFG, categories

CUTOFF = 20260116
HERE = Path(__file__).resolve().parent


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def player_rmse(df, pred, min_n=100):
    g = pd.DataFrame({"p": df.PLAYER_ID.values, "y": df.SHOT_MADE_FLAG.values, "pred": pred}).groupby("p")
    t = g.agg(n=("y", "size"), makes=("y", "sum"), pred=("pred", "sum"))
    t = t[t.n >= min_n]
    return len(t), float(np.sqrt(np.mean((t.pred - t.makes) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=str(HERE.parent / "tables"))
    args = ap.parse_args()
    tables = Path(args.tables)

    s = pd.read_parquet(tables / "_scored_shots.parquet").drop(columns=["xfg"])
    seasons = sorted(s.season.unique())
    test_mask = (s.season == seasons[-1]) & (s.GAME_DATE >= CUTOFF)
    tr, te = s[~test_mask].copy(), s[test_mask].copy()
    y = te.SHOT_MADE_FLAG.to_numpy()
    log(f"train {len(tr):,} shots | test {len(te):,} shots ({seasons[-1]} from {CUTOFF})")

    res = {"train_shots": len(tr), "test_shots": len(te)}
    res["logloss_league_avg"] = log_loss(y, np.full(len(te), tr.SHOT_MADE_FLAG.mean()))
    zone = tr.groupby("family").SHOT_MADE_FLAG.mean()
    res["logloss_zone_avg"] = log_loss(y, te.family.map(zone).to_numpy())

    x = XFG(True, **categories(s))
    log("stage 1: cross-fitting expected FG% on training shots (5 folds by game)")
    tr["xfg"] = x.cross_fit(tr)
    log("stage 1: fitting on all training shots for the test set")
    te["xfg"] = x.fit(tr).predict(te)
    res["logloss_xfg"] = log_loss(y, te.xfg)

    log("stage 2: fitting the skill model")
    sk = HierSkill(seasons=seasons, use_season=True, season_ar=True).fit(tr)
    p = sk.predict(te)
    res["logloss_xfg_plus_skill"] = log_loss(y, p)

    n, res["player_makes_rmse_xfg_only"] = player_rmse(te, te.xfg.to_numpy())
    _, res["player_makes_rmse_with_skill"] = player_rmse(te, p)
    iv = sk.predict_makes_interval(te)
    iv = iv[iv.n >= 100]
    res["players_100plus_test_shots"] = n
    res["interval80_coverage"] = float(((iv.makes >= iv.lo) & (iv.makes <= iv.hi)).mean())
    res["skill_sigmas"] = {k: float(v) for k, v in sk.sigma.items()}
    res["season_rho"] = float(sk.rho)
    res = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}
    (tables / "validation.json").write_text(json.dumps(res, indent=2))
    log(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
