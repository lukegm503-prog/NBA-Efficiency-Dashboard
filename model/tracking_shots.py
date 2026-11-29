"""Shot-level tracking estimates.

The NBA publishes tracking splits (defender distance, dribbles, touch time, shot clock, shot type) only as
player-season totals. This module learns, for every individual shot, how likely it was to fall in each bucket,
using what the shot data does record: shot type (step-back, cutting dunk...), distance, transition, putbacks,
how the possession started, seconds into the possession and the estimated shot clock.

Model: a multinomial logit P(bucket | shot features), fit by "learning from label proportions". The training
signal is each player's bucket counts for each shot class (2 under 10 ft, 2 from 10 ft+, 3); the loss asks the
average predicted probability over a player's shots in a class to match his observed bucket shares. Afterwards
each player's probabilities are raked (iterative proportional fitting) so they add up exactly to his totals.

Defender-adjusted expected FG% for a shot is then sum_b w_b * sigmoid(logit(xfg) + g[b, class]), where g is a
league-wide bucket effect calibrated so league expected makes equal actual makes in every bucket and class.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit, log_softmax

from tracking import CLASSES, VALUE, VARS, cells_for

FEATURE_COLS = ["GAME_ID", "GAME_EVENT_ID", "season", "PLAYER_ID", "is3", "dist_ft", "LOC_X", "LOC_Y", "ACTION_TYPE", "transition", "putback",
                "poss_start", "poss_secs", "clock_proxy", "PERIOD", "MINUTES_REMAINING", "SECONDS_REMAINING",
                "margin", "xfg", "made", "value"]


def shot_class(df):
    return np.where(df.is3 == 1, "3", np.where(df.dist_ft < 10, "2 under 10 ft", "2 from 10 ft+"))


def design(s):
    """Sparse one-hot design matrix (shots x features)."""
    cls = pd.Series(shot_class(s), index=s.index)
    d = s.dist_ft.clip(0, 40)
    dist_bin = np.select([d < 3, d < 6, d < 10, d < 14, d < 18, d < 22, d < 24, d < 26, d < 28],
                         ["0-3", "3-6", "6-10", "10-14", "14-18", "18-22", "22-24", "24-26", "26-28"], "28+")
    corner = np.where((s.is3 == 1) & (s.LOC_Y < 92), "corner", "")
    act = s.ACTION_TYPE.where(s.ACTION_TYPE.map(s.ACTION_TYPE.value_counts()) >= 300, "rare")
    psec = pd.cut(s.poss_secs, [-1, 4, 8, 12, 16, 20, 99], labels=False).astype(str)
    clk = pd.cut(s.clock_proxy, [-1, 4, 7, 11, 15, 18, 22, 99], labels=False).astype(str).where(s.clock_proxy.notna(), "off")
    secs_left = s.MINUTES_REMAINING * 60 + s.SECONDS_REMAINING
    endq = np.where(secs_left <= 24, "end", "")
    mbin = pd.cut(s.margin, [-99, -15, -6, 5, 14, 99], labels=False).astype(str)
    blocks = {
        "cls": cls, "cls_dist": cls + "|" + dist_bin + "|" + corner, "act": act, "cls_act": cls + "|" + act,
        "trans": cls + "|" + s.transition.astype(str), "putback": s.putback.astype(str),
        "pstart": s.poss_start.astype(str), "psec": cls + "|" + psec, "clock": cls + "|" + clk, "endq": endq,
        "margin": mbin, "season": s.season.astype(str),
    }
    mats, names = [], []
    n = len(s)
    for k, v in blocks.items():
        codes, uniq = pd.factorize(pd.Series(v, index=s.index).astype(object).fillna("na").astype(str))
        mats.append(sp.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, len(uniq))))
        names += [f"{k}={u}" for u in uniq]
    X = sp.hstack(mats + [sp.csr_matrix(np.ones((n, 1)))]).tocsr()
    return X, names + ["intercept"]


def bag_targets(root, var, seasons):
    """Observed bucket counts per (season, player, class) bag -> long frame."""
    cells = pd.concat([cells_for(root, se, var) for se in seasons], ignore_index=True)
    rows = []
    for c in CLASSES:
        d = cells[["season", "PLAYER_ID", "bucket", f"n_{c}", f"m_{c}"]].rename(columns={f"n_{c}": "n", f"m_{c}": "m"})
        d["cls"] = c
        rows.append(d)
    t = pd.concat(rows, ignore_index=True).dropna(subset=["n"])
    return t[t.n > 0]


def fit_llp(X, bag, T, lam=1.0, maxiter=300):
    """Learning from label proportions. bag: int bag id per shot (-1 = no target). T: (bags x K) target counts."""
    n, F = X.shape
    K = T.shape[1]
    use = bag >= 0
    Xu, bu = X[use], bag[use]
    nb = np.bincount(bu, minlength=T.shape[0]).astype(float)
    Tsum = T.sum(1)
    ok = (Tsum > 0) & (nb > 0)

    def f(wflat):
        W = wflat.reshape(F, K)
        Z = Xu @ W
        lp = log_softmax(Z, axis=1)
        P = np.exp(lp)
        Q = np.vstack([np.bincount(bu, weights=P[:, k], minlength=T.shape[0]) for k in range(K)]).T
        Q = np.where(nb[:, None] > 0, Q / np.maximum(nb[:, None], 1), 1.0 / K)
        Q = np.clip(Q, 1e-12, None)
        loss = -(T[ok] * np.log(Q[ok])).sum() + 0.5 * lam * (W[:-1] ** 2).sum()
        R = np.where(ok[:, None], T / (Q * np.maximum(nb[:, None], 1)), 0.0)  # bag weights
        Rb = R[bu]
        G = -P * (Rb - (Rb * P).sum(1, keepdims=True))
        grad = Xu.T @ G
        grad[:-1] += lam * W[:-1]
        return loss / T.sum(), np.asarray(grad).ravel() / T.sum()

    res = minimize(f, np.zeros(F * K), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
    W = res.x.reshape(F, K)
    return W, res


def rake(P, bag, T, iters=30):
    """Scale each shot's bucket probabilities so every bag's shares match its targets (rows still sum to 1)."""
    W = P.copy()
    use = bag >= 0
    b = bag[use]
    tgt = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    nb = np.bincount(b, minlength=T.shape[0]).astype(float)
    for _ in range(iters):
        Wu = W[use]
        col = np.vstack([np.bincount(b, weights=Wu[:, k], minlength=T.shape[0]) for k in range(T.shape[1])]).T
        want = tgt * nb[:, None]
        fac = np.where(col > 1e-12, want / np.maximum(col, 1e-12), 0.0)
        fac = np.where(T.sum(1, keepdims=True) > 0, fac, 1.0)
        Wu = Wu * fac[b]
        Wu = Wu / np.maximum(Wu.sum(1, keepdims=True), 1e-12)
        W[use] = Wu
    return W


def calibrate(L, cls, W, rates, buckets):
    """League bucket x class effect g so the weighted expected FG% of each bucket and class equals the
    actual FG% in the tracking totals. rates: dict (class, bucket) -> actual league FG%."""
    G = np.zeros((len(CLASSES), len(buckets)))
    for ci, c in enumerate(CLASSES):
        m = cls == c
        for k, b in enumerate(buckets):
            w = W[m, k]
            if w.sum() < 50 or (c, b) not in rates:
                continue
            target = rates[(c, b)] * w.sum()
            fn = lambda g: (w * expit(L[m] + g)).sum() - target
            G[ci, k] = brentq(fn, -4, 4) if fn(-4) < 0 < fn(4) else 0.0
    return G


def league_rates(cells):
    """cells: long frame with cls, bucket, n, m -> dict (class, bucket) -> FG%."""
    g = cells.groupby(["cls", "bucket"])[["n", "m"]].sum()
    return {k: r.m / r.n for k, r in g.iterrows() if r.n > 0}


def run(root, tables, var, shots=None, X=None, train_seasons=None, lam=1.0):
    """Fit one variable. Returns shot-level probabilities (raked), bucket labels, effects and diagnostics."""
    root, tables = Path(root), Path(tables)
    if shots is None:
        shots = pd.read_parquet(tables / "shots.parquet", columns=FEATURE_COLS)
    if X is None:
        X, _ = design(shots)
    seasons = sorted(p.name for p in root.iterdir() if (p / "tracking" / "def.csv").exists())
    buckets = list(VARS[var][4]) + ([VARS[var][5]] if VARS[var][5] else [])
    tg = bag_targets(root, var, seasons)
    piv = tg.pivot_table(index=["season", "PLAYER_ID", "cls"], columns="bucket", values="n", aggfunc="sum",
                         fill_value=0).reindex(columns=buckets, fill_value=0)
    cls = shot_class(shots)
    key = pd.MultiIndex.from_arrays([shots.season, shots.PLAYER_ID, cls])
    bag = piv.index.get_indexer(key)
    T = piv.to_numpy(float)
    fit_bag = bag.copy()
    if train_seasons is not None:
        fit_bag[~shots.season.isin(train_seasons).to_numpy()] = -1
    Wt, res = fit_llp(X, fit_bag, T, lam=lam)
    P = np.exp(log_softmax(X @ Wt, axis=1))
    R = rake(P, bag, T)
    return dict(P=P, W=R, buckets=buckets, bag=bag, T=T, piv=piv, coef=Wt, res=res, cls=cls)


GEN_GROUP = {"Catch and shoot": "Catch and shoot", "Pull-up": "Pull-up", "Under 10 ft": "Other", "Other 10 ft+": "Other"}


def defender_bags(root, shots, cls, gen_label, joint_seasons):
    """Bags for the defender model. In joint_seasons, 10 ft+ shots are split further by shot type
    (catch and shoot / pull-up / other) using the def_x_general pull; elsewhere bags are player x class."""
    root = Path(root)
    seasons = sorted(p.name for p in root.iterdir() if (p / "tracking" / "def.csv").exists())
    order, labels = VARS["Defender distance"][3], VARS["Defender distance"][4]
    dmap = dict(zip(order, labels))
    base = bag_targets(root, "Defender distance", seasons)  # season, PLAYER_ID, bucket, n, m, cls
    base["grp"] = "all"
    rows = [base[["season", "PLAYER_ID", "cls", "grp", "bucket", "n"]]]
    for se in joint_seasons:
        d = pd.read_csv(root / se / "tracking" / "def_x_general.csv")
        d = d[d.general.isin(["Catch and Shoot", "Pullups"])].copy()
        d["bucket"] = d["def"].map(dmap)
        d["grp"] = d.general.map({"Catch and Shoot": "Catch and shoot", "Pullups": "Pull-up"})
        for c, col in [("2 from 10 ft+", "FG2A"), ("3", "FG3A")]:
            x = d.groupby(["PLAYER_ID", "grp", "bucket"])[col].sum().rename("n").reset_index()
            x["season"], x["cls"] = se, c
            tot = base[(base.season == se) & (base.cls == c)].groupby(["PLAYER_ID", "bucket"]).n.sum()
            used = x.groupby(["PLAYER_ID", "bucket"]).n.sum().reindex(tot.index, fill_value=0)
            other = (tot - used).clip(lower=0).rename("n").reset_index()
            other["grp"], other["season"], other["cls"] = "Other", se, c
            rows.append(x)
            rows.append(other)
    t = pd.concat(rows, ignore_index=True)
    # in joint seasons the 10 ft+ classes use the split bags instead of the "all" bag
    joint = t.season.isin(joint_seasons) & (t.cls != "2 under 10 ft")
    t = t[~(joint & (t.grp == "all"))]
    piv = t.pivot_table(index=["season", "PLAYER_ID", "cls", "grp"], columns="bucket", values="n", aggfunc="sum",
                        fill_value=0).reindex(columns=labels, fill_value=0)
    grp = np.where(np.isin(shots.season, list(joint_seasons)) & (cls != "2 under 10 ft"), gen_label, "all")
    key = pd.MultiIndex.from_arrays([shots.season, shots.PLAYER_ID, cls, grp])
    return piv, piv.index.get_indexer(key)


def marginal_bags(root, var, shots, cls, seasons):
    buckets = list(VARS[var][4]) + ([VARS[var][5]] if VARS[var][5] else [])
    tg = bag_targets(root, var, seasons)
    piv = tg.pivot_table(index=["season", "PLAYER_ID", "cls"], columns="bucket", values="n", aggfunc="sum",
                         fill_value=0).reindex(columns=buckets, fill_value=0)
    key = pd.MultiIndex.from_arrays([shots.season, shots.PLAYER_ID, cls])
    return piv, piv.index.get_indexer(key), buckets


ADJ_VARS = ["Defender distance", "Shot type", "Dribbles", "Touch time", "Shot clock"]


def fit_probabilities(root, tables, shots, X, cls, maxiter=400, log=print):
    """Per-shot bucket probabilities (raked to every player's totals) for each tracking variable."""
    seasons = sorted(p.name for p in Path(root).iterdir() if (p / "tracking" / "def.csv").exists())
    probs, buckets, gen_label = {}, {}, None
    for var in ["Shot type", "Defender distance", "Dribbles", "Touch time", "Shot clock"]:
        if var == "Defender distance":
            piv, bag = defender_bags(root, shots, cls, gen_label, seasons)
            b = list(VARS[var][4])
        else:
            piv, bag, b = marginal_bags(root, var, shots, cls, seasons)
        T = piv.to_numpy(float)
        coef, res = fit_llp(X, bag, T, maxiter=maxiter)
        W = rake(np.exp(log_softmax(X @ coef, axis=1)), bag, T)
        probs[var], buckets[var] = W.astype(np.float32), b
        if var == "Shot type":
            gen_label = np.array([GEN_GROUP[b[k]] for k in W.argmax(1)])
        log(f"tracking: {var} probabilities ({res.nit} iterations)")
    return probs, buckets, seasons


def _mix_shift(O, W, g):
    """logit of the bucket-mixture probability minus the offset: how much this variable moves each shot."""
    p = (W * expit(O[:, None] + g)).sum(1) / np.maximum(W.sum(1), 1e-9)
    return logit(np.clip(p, 1e-6, 1 - 1e-6)) - O


def adjusted_logit(L, ci, probs, G, delta, sel, iters=4):
    """Per-shot logit with the selected adjustments. Each variable's shift is the logit of the probability
    averaged over its likely buckets, given the other variables' shifts (solved by a few passes)."""
    s = {v: np.zeros_like(L) for v in sel}
    base = L + np.asarray(delta)[ci]
    for _ in range(iters):
        for v in sel:
            O = base + sum(s[u] for u in sel if u != v)
            s[v] = _mix_shift(O, probs[v], np.asarray(G[v])[ci])
    return base + sum(s.values()), s


def fit_adjustment(L, xfg, ci, probs, rates, sel, outer=6, min_shots=300):
    """Bucket effects g[var][class, bucket] and a per-class re-centering delta for the selected variables,
    fit jointly by backfitting: each variable's effects are set so its buckets' expected FG% (given the other
    variables' adjustments) equal the actual tracking FG%, then each class is re-centered so total expected
    makes equal the location model's. Returns G, delta and the worst bucket calibration error."""
    nC = len(CLASSES)
    G = {v: np.zeros((nC, probs[v].shape[1])) for v in sel}
    delta = np.zeros(nC)
    s = {v: np.zeros_like(L) for v in sel}
    masks = [ci == c for c in range(nC)]
    for _ in range(outer):
        for v in sel:
            O = L + delta[ci] + sum(s[u] for u in sel if u != v)
            W = probs[v]
            for c in range(nC):
                m = masks[c]
                Wc, Oc = W[m].astype(np.float64), O[m]
                tot = Wc.sum(0)
                r = np.array([rates[v].get((CLASSES[c], b), np.nan) for b in range(W.shape[1])])
                ok = (tot >= min_shots) & np.isfinite(r)
                g = G[v][c].copy()
                for _ in range(6):  # Newton, all buckets at once
                    P = expit(Oc[:, None] + g[None, :])
                    f = (Wc * P).sum(0) - r * tot
                    d = (Wc * P * (1 - P)).sum(0)
                    g = np.where(ok, np.clip(g - f / np.maximum(d, 1e-9), -4, 4), 0.0)
                G[v][c] = g
            s[v] = _mix_shift(O, W, G[v][ci])
        z = L + sum(s.values())
        for c in range(nC):  # re-center
            m = masks[c]
            T = xfg[m].sum()
            dd = delta[c]
            for _ in range(8):
                p = expit(z[m] + dd)
                dd -= (p.sum() - T) / (p * (1 - p)).sum()
            delta[c] = dd
    # worst calibration error over buckets with enough shots
    zfin, sfin = adjusted_logit(L, ci, probs, G, delta, sel)
    worst = 0.0
    for v in sel:
        O = zfin - sfin[v]
        for c in range(nC):
            m = masks[c]
            Wc = probs[v][m].astype(np.float64)
            tot = Wc.sum(0)
            pb = (Wc * expit(O[m][:, None] + G[v][c][None, :])).sum(0) / np.maximum(tot, 1e-9)
            for b in range(Wc.shape[1]):
                r = rates[v].get((CLASSES[c], b))
                if tot[b] >= min_shots and r is not None:
                    worst = max(worst, abs(pb[b] - r))
    return G, delta, worst


def build(root, tables, maxiter=400, log=print, reuse=False):
    """Fit all tracking variables at the shot level and write:
    shot_context.parquet     per shot: class, estimated shot type, bucket probabilities for every variable
    tracking_meta.json       variables, buckets, and fitted bucket effects for every combination of adjustments
    tracking_cells.parquet   actual attempts/makes per player-season, variable, bucket and class (from tracking)
    tracking_effects.parquet league FG% per bucket and class vs location-only expectation"""
    import itertools
    import json
    root, tables = Path(root), Path(tables)
    shots = pd.read_parquet(tables / "shots.parquet", columns=FEATURE_COLS).reset_index(drop=True)
    X, _ = design(shots)
    cls = shot_class(shots)
    ci = pd.Series(cls).map({c: i for i, c in enumerate(CLASSES)}).to_numpy().astype(np.int8)
    xfg = shots.xfg.to_numpy(float)
    L = logit(np.clip(xfg, 1e-4, 1 - 1e-4))
    cache = tables / "_tracking_probs.npz"
    if reuse and cache.exists():
        z = np.load(cache)
        probs = {v: z[v] for v in ADJ_VARS}
        seasons = sorted(p.name for p in root.iterdir() if (p / "tracking" / "def.csv").exists())
        buckets = {v: list(VARS[v][4]) + ([VARS[v][5]] if VARS[v][5] and v != "Defender distance" else [])
                   for v in ADJ_VARS}
    else:
        probs, buckets, seasons = fit_probabilities(root, tables, shots, X, cls, maxiter=maxiter, log=log)

    cells, rates, effects = [], {}, []
    for v in ADJ_VARS:
        t = bag_targets(root, v, seasons)
        t["variable"] = v
        cells.append(t)
        lr = league_rates(t)
        rates[v] = {(c, buckets[v].index(b)): r for (c, b), r in lr.items() if b in buckets[v]}
        for c_i, c in enumerate(CLASSES):
            m = ci == c_i
            for k, b in enumerate(buckets[v]):
                w = probs[v][m, k].astype(float)
                if w.sum() > 0 and (c, b) in lr:
                    effects.append(dict(variable=v, bucket=b, cls=c, shots=w.sum(), fg=lr[(c, b)],
                                        loc_fg=(w * xfg[m]).sum() / w.sum()))

    combos, worst_all = {}, 0.0
    for k in range(1, len(ADJ_VARS) + 1):
        for sel in itertools.combinations(ADJ_VARS, k):
            G, delta, worst = fit_adjustment(L, xfg, ci, probs, rates, list(sel))
            combos["|".join(sel)] = dict(g={v: G[v].round(5).tolist() for v in sel}, delta=delta.round(6).tolist(),
                                         worst=round(float(worst), 5))
            worst_all = max(worst_all, worst)
    log(f"tracking: {len(combos)} adjustment combinations fit (worst bucket calibration error "
        f"{100 * worst_all:.2f} FG% points)")

    out = shots[["GAME_ID", "GAME_EVENT_ID"]].copy()
    out["cls"] = ci
    out["shot_type"] = np.array(buckets["Shot type"])[probs["Shot type"].argmax(1)]
    for v_i, v in enumerate(ADJ_VARS):
        for k in range(probs[v].shape[1]):
            out[f"w{v_i}_{k}"] = probs[v][:, k].astype(np.float16)
    out.to_parquet(tables / "shot_context.parquet", index=False, compression="zstd", compression_level=19)
    pd.concat(cells, ignore_index=True).to_parquet(tables / "tracking_cells.parquet", index=False)
    pd.DataFrame(effects).to_parquet(tables / "tracking_effects.parquet", index=False)
    meta = dict(variables=ADJ_VARS, buckets=buckets, classes=CLASSES, combos=combos,
                worst_calibration_error=worst_all)
    (tables / "tracking_meta.json").write_text(json.dumps(meta))
    np.savez_compressed(tables / "_tracking_probs.npz", **{v: probs[v] for v in ADJ_VARS})
    write_app_files(tables, probs, ci, out.shot_type.to_numpy(), meta, log=log)
    return meta


APP_COLS = ["PLAYER_ID", "TEAM_NAME", "OPP_TEAM_NAME", "season", "zone", "LOC_X", "LOC_Y", "made", "xfg", "value"]


def write_app_files(tables, probs, ci, shot_type, meta, log=print):
    """Precompute what the app needs so it starts fast and toggles are instant:
    app_shots.feather    compact chart columns, sorted by player and season (the app slices instead of grouping)
    app_probs_<k>.npy    per-shot bucket probabilities in the same order (memory-mapped by the app)
    tracking_adj.parquet expected points removed by every combination of adjustments, per player-season,
                         player-season-zone and team-season-side (with "All" seasons)"""
    import json
    import time
    tables = Path(tables)
    s = pd.read_parquet(tables / "shots.parquet", columns=APP_COLS)
    xfg = s.xfg.to_numpy(np.float64)
    L = logit(np.clip(xfg, 1e-4, 1 - 1e-4))
    val = s.value.to_numpy(np.float64)
    keys = pd.DataFrame({"season": s.season.to_numpy(), "PLAYER_ID": s.PLAYER_ID.to_numpy(),
                         "zone": s.zone.to_numpy(), "TEAM_NAME": s.TEAM_NAME.to_numpy(),
                         "OPP_TEAM_NAME": s.OPP_TEAM_NAME.to_numpy()})
    parts = []
    for key, combo in meta["combos"].items():
        sel = key.split("|")
        z, _ = adjusted_logit(L, ci, probs, combo["g"], combo["delta"], sel)
        keys["d"] = (xfg - expit(z)) * val
        for kind, k in [("player", ["PLAYER_ID"]), ("zone", ["PLAYER_ID", "zone"]),
                        ("team_Offense", ["TEAM_NAME"]), ("team_Defense", ["OPP_TEAM_NAME"])]:
            a = keys.groupby(["season"] + k, observed=True).d.sum().reset_index()
            b = keys.groupby(k, observed=True).d.sum().reset_index()
            b["season"] = "All"
            t = pd.concat([a, b], ignore_index=True)
            if kind.startswith("team"):
                t = t.rename(columns={k[0]: "team"})
                t["side"] = kind.split("_")[1]
                kind = "team"
            t["kind"], t["combo"] = kind, key
            parts.append(t)
    adj = pd.concat(parts, ignore_index=True)
    for col in ["kind", "combo", "season", "zone", "team", "side"]:
        adj[col] = adj[col].astype("category")
    adj["d"] = adj.d.astype(np.float32)
    adj.to_parquet(tables / "tracking_adj.parquet", index=False, compression="zstd")

    order = np.lexsort((s.season.to_numpy(), s.PLAYER_ID.to_numpy()))
    a = pd.DataFrame({
        "PLAYER_ID": s.PLAYER_ID.to_numpy()[order].astype(np.int32),
        "TEAM_NAME": pd.Categorical(s.TEAM_NAME.to_numpy()[order]),
        "OPP_TEAM_NAME": pd.Categorical(s.OPP_TEAM_NAME.to_numpy()[order]),
        "season": pd.Categorical(s.season.to_numpy()[order]),
        "zone": pd.Categorical(s.zone.to_numpy()[order]),
        "x": (s.LOC_X.to_numpy()[order] / 10).astype(np.float32),
        "y": (s.LOC_Y.to_numpy()[order] / 10).astype(np.float32),
        "made": s.made.to_numpy()[order].astype(np.int8),
        "xfg": xfg[order].astype(np.float32),
        "value": s.value.to_numpy()[order].astype(np.int8),
        "shot_type": pd.Categorical(np.asarray(shot_type)[order]),
        "cls": np.asarray(ci)[order].astype(np.int8),
    })
    build_id = f"{len(a)}-{int(time.time())}"
    a.to_feather(tables / "app_shots.feather", compression="lz4")
    for i, v in enumerate(meta["variables"]):
        np.save(tables / f"app_probs_{i}.npy", np.asarray(probs[v])[order].astype(np.float16))
    meta = dict(meta, app_build=build_id, app_rows=len(a))
    (tables / "tracking_meta.json").write_text(json.dumps(meta))
    log(f"tracking: app files written ({len(a):,} shots, {len(meta['combos'])} combinations precomputed)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--reuse", action="store_true", help="reuse saved shot probabilities (skip the slow fits)")
    ap.add_argument("--tables", default=None, help="tables folder (default: <root>/tables)")
    ap.add_argument("--app-only", action="store_true",
                    help="only rewrite the app files from the saved probabilities and fitted combinations")
    a = ap.parse_args()
    t = Path(a.tables) if a.tables else Path(a.root) / "tables"
    if a.app_only:
        import json
        meta = json.loads((t / "tracking_meta.json").read_text())
        z = np.load(t / "_tracking_probs.npz")
        sc = pd.read_parquet(t / "shot_context.parquet", columns=["cls", "shot_type"])
        write_app_files(t, {v: z[v] for v in ADJ_VARS}, sc.cls.to_numpy(), sc.shot_type.to_numpy(), meta)
    else:
        build(a.root, t, reuse=a.reuse)
    import resource
    print(f"tracking: peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
