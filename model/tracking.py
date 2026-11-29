"""Tracking layer: shot context (defender distance, dribbles, touch time, shot clock, shot type).

The tracking pulls are player-season totals per bucket, not individual shots. They do report
makes and attempts separately for 2s and 3s, and the "Less Than 10 ft" stack gives the close 2s
in each bucket. So for every player, bucket and shot class (2 under 10 ft, 2 from 10 ft+, 3) we
know attempts and makes exactly.

Expected makes for a player's shots in bucket b and class c:
    n(p,b,c) * mean over his class-c shots of sigmoid(logit(xfg_i) + g[b,c])
xfg_i is the location/context model. g[b,c] is a league-wide bucket effect, set so that league
expected makes equal league actual makes in every bucket x class cell (calibration). Within a
class, the player's shots are treated as equally likely to fall in each bucket, since tracking
doesn't say which shots they were.

Outputs tables/tracking.parquet (player-season-variable-bucket rows) and
tables/tracking_effects.parquet (the fitted g and league rates).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

CLASSES = ["2 under 10 ft", "2 from 10 ft+", "3"]
VALUE = {"2 under 10 ft": 2, "2 from 10 ft+": 2, "3": 3}

# variable -> (bucket file, bucket column, close-shot source, bucket order, labels, remainder label)
VARS = {
    "Defender distance": ("def", "def", "def_10ft_plus",
                          ["0-2 Feet - Very Tight", "2-4 Feet - Tight", "4-6 Feet - Open", "6+ Feet - Wide Open"],
                          ["0-2 ft (very tight)", "2-4 ft (tight)", "4-6 ft (open)", "6+ ft (wide open)"], None),
    "Dribbles": ("dribbles", "dribbles", "general_x_dribbles",
                 ["0 Dribbles", "1 Dribble", "2 Dribbles", "3-6 Dribbles", "7+ Dribbles"],
                 ["0", "1", "2", "3-6", "7+"], None),
    "Touch time": ("touch", "touch", "general_x_touch",
                   ["Touch < 2 Seconds", "Touch 2-6 Seconds", "Touch 6+ Seconds"],
                   ["Under 2 sec", "2-6 sec", "6+ sec"], None),
    "Shot clock": ("shotclock", "shotclock", "general_x_shotclock",
                   ["24-22", "22-18 Very Early", "18-15 Early", "15-7 Average", "7-4 Late", "4-0 Very Late"],
                   ["24-22", "22-18", "18-15", "15-7", "7-4", "4-0"], "Clock off"),
    "Shot type": ("general", "general", None,
                  ["Catch and Shoot", "Pullups", "Less Than 10 ft"],
                  ["Catch and shoot", "Pull-up", "Under 10 ft"], "Other 10 ft+"),
}


def cells_for(root, season, var):
    """Attempts and makes per player x bucket x class for one variable."""
    f, col, close, order, labels, rem = VARS[var]
    t = root / season / "tracking"
    a = pd.read_csv(t / f"{f}.csv")
    a = a[a[col].isin(order)]
    g = a.groupby(["PLAYER_ID", col])[["FG2A", "FG2M", "FG3A", "FG3M"]].sum()
    out = pd.DataFrame(index=g.index)
    if var == "Defender distance":
        far = pd.read_csv(t / f"{close}.csv").groupby(["PLAYER_ID", col])[["FG2A", "FG2M"]].sum()
        far = far.reindex(g.index, fill_value=0)
        out["n_2 from 10 ft+"], out["m_2 from 10 ft+"] = far.FG2A, far.FG2M
        out["n_2 under 10 ft"], out["m_2 under 10 ft"] = g.FG2A - far.FG2A, g.FG2M - far.FG2M
    elif var == "Shot type":
        lt = g.index.get_level_values(1) == "Less Than 10 ft"
        out["n_2 under 10 ft"] = np.where(lt, g.FG2A, 0)
        out["m_2 under 10 ft"] = np.where(lt, g.FG2M, 0)
        out["n_2 from 10 ft+"] = np.where(lt, 0, g.FG2A)
        out["m_2 from 10 ft+"] = np.where(lt, 0, g.FG2M)
    else:
        c = pd.read_csv(t / f"{close}.csv")
        c = c[c.general == "Less Than 10 ft"].groupby(["PLAYER_ID", col])[["FG2A", "FG2M"]].sum()
        c = c.reindex(g.index, fill_value=0)
        out["n_2 under 10 ft"], out["m_2 under 10 ft"] = c.FG2A, c.FG2M
        out["n_2 from 10 ft+"], out["m_2 from 10 ft+"] = g.FG2A - c.FG2A, g.FG2M - c.FG2M
    out["n_3"], out["m_3"] = g.FG3A, g.FG3M
    out = out.clip(lower=0).reset_index().rename(columns={col: "bucket"})
    out["bucket"] = out.bucket.map(dict(zip(order, labels)))
    if rem:  # whatever the overall totals hold beyond the listed buckets
        o = pd.read_csv(t / "overall.csv").set_index("PLAYER_ID")
        s = out.groupby("PLAYER_ID")[[c for c in out.columns if c[:2] in ("n_", "m_")]].sum()
        s = s.reindex(o.index, fill_value=0)
        r = pd.DataFrame(index=o.index)
        two_n, two_m = o.FG2A - s["n_2 under 10 ft"] - s["n_2 from 10 ft+"], o.FG2M - s["m_2 under 10 ft"] - s["m_2 from 10 ft+"]
        if var == "Shot type":  # by definition every leftover shot is from 10 ft+
            r["n_2 under 10 ft"], r["m_2 under 10 ft"] = 0, 0
        else:  # leftover close 2s = player's close 2s (general.csv) minus those already in a bucket
            gen = pd.read_csv(t / "general.csv")
            gen = gen[gen.general == "Less Than 10 ft"].set_index("PLAYER_ID")[["FG2A", "FG2M"]].reindex(o.index, fill_value=0)
            r["n_2 under 10 ft"] = (gen.FG2A - s["n_2 under 10 ft"]).clip(lower=0).clip(upper=two_n.clip(lower=0))
            r["m_2 under 10 ft"] = (gen.FG2M - s["m_2 under 10 ft"]).clip(lower=0).clip(upper=r["n_2 under 10 ft"])
            two_n, two_m = two_n - r["n_2 under 10 ft"], two_m - r["m_2 under 10 ft"]
        r["n_2 from 10 ft+"], r["m_2 from 10 ft+"] = two_n, two_m
        r["n_3"], r["m_3"] = o.FG3A - s.n_3, o.FG3M - s.m_3
        r = r.clip(lower=0).reset_index()
        r["bucket"] = rem
        out = pd.concat([out, r], ignore_index=True)
    out["season"], out["variable"] = season, var
    return out


def shot_classes(shots):
    cls = np.where(shots.is3 == 1, "3", np.where(shots.dist_ft < 10, "2 under 10 ft", "2 from 10 ft+"))
    return pd.Series(cls, index=shots.index)


def fit(root, tables):
    shots = pd.read_parquet(tables / "shots.parquet", columns=["season", "PLAYER_ID", "is3", "dist_ft", "xfg", "made"])
    shots["cls"] = shot_classes(shots)
    L = logit(shots.xfg.clip(1e-4, 1 - 1e-4)).to_numpy()
    key = pd.MultiIndex.from_frame(shots[["season", "PLAYER_ID", "cls"]])
    codes, uniq = pd.factorize(key)
    grp = pd.DataFrame(list(uniq), columns=["season", "PLAYER_ID", "cls"])
    cnt = np.bincount(codes)

    def mean_rate(g):  # per (season, player, class) mean of sigmoid(L + g)
        return np.bincount(codes, weights=expit(L + g)) / cnt

    grid = np.linspace(-1.5, 1.5, 121)  # precompute on a grid, interpolate per group
    table = np.vstack([mean_rate(g) for g in grid])  # (grid, groups)
    gidx = pd.Series(range(len(grp)), index=pd.MultiIndex.from_frame(grp))

    def f_of(g, idx):
        j = np.clip(np.searchsorted(grid, g) - 1, 0, len(grid) - 2)
        w = (g - grid[j]) / (grid[j + 1] - grid[j])
        return table[j, idx] * (1 - w) + table[j + 1, idx] * w

    rows, effects = [], []
    for var in VARS:
        seasons = sorted(p.name for p in root.iterdir() if (p / "tracking" / "def.csv").exists())
        cells = pd.concat([cells_for(root, s, var) for s in seasons], ignore_index=True)
        long = []
        for c in CLASSES:
            d = cells[["season", "PLAYER_ID", "bucket", f"n_{c}", f"m_{c}"]].rename(columns={f"n_{c}": "n", f"m_{c}": "m"})
            d["cls"] = c
            long.append(d)
        long = pd.concat(long, ignore_index=True).dropna(subset=["n"])
        long = long[long.n > 0]
        k = pd.MultiIndex.from_frame(long[["season", "PLAYER_ID", "cls"]])
        long["gi"] = gidx.reindex(k).to_numpy()
        long = long.dropna(subset=["gi"]).astype({"gi": int})
        long["xr0"] = table[np.searchsorted(grid, 0.0), long.gi]  # location-only rate (g = 0)
        long["g"] = 0.0
        for (b, c), d in long.groupby(["bucket", "cls"]):
            target = d.m.sum()
            fn = lambda g: (d.n * f_of(g, d.gi.to_numpy())).sum() - target
            lo, hi = fn(grid[0]), fn(grid[-1] - 1e-9)
            g = grid[0] if lo > 0 else grid[-1] - 1e-9 if hi < 0 else brentq(fn, grid[0], grid[-1] - 1e-9)
            long.loc[d.index, "g"] = g
            effects.append(dict(variable=var, bucket=b, cls=c, g=g, n=d.n.sum(), fg=target / d.n.sum(),
                                loc_fg=(d.n * d.xr0).sum() / d.n.sum()))
        long["xr"] = f_of(long.g.to_numpy(), long.gi.to_numpy())
        long["val"] = long.cls.map(VALUE)
        long["pts"], long["xpts"], long["xpts0"] = long.m * long.val, long.n * long.xr * long.val, long.n * long.xr0 * long.val
        long["variable"] = var
        rows.append(long)
    long = pd.concat(rows, ignore_index=True)
    agg = long.groupby(["season", "PLAYER_ID", "variable", "bucket"], as_index=False)[["n", "m", "pts", "xpts", "xpts0"]].sum()
    tot = long.groupby(["PLAYER_ID", "variable", "bucket"], as_index=False)[["n", "m", "pts", "xpts", "xpts0"]].sum()
    tot["season"] = "All"
    agg = pd.concat([agg, tot], ignore_index=True)
    return agg, pd.DataFrame(effects), long


def build(root, tables, log=print):
    """Shot-level version (see tracking_shots.py)."""
    from tracking_shots import build as build_shots
    return build_shots(root, tables, log=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    a = ap.parse_args()
    build(Path(a.root), Path(a.root) / "tables")


if __name__ == "__main__":
    main()
