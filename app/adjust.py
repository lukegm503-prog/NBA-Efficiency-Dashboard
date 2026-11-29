"""Page-wide tracking adjustments.

Expected points normally come from the location model (where and how each shot was taken). The toggles add
adjustments for defender distance, shot type, dribbles, touch time and shot clock, estimated per shot from the
NBA's tracking totals (model/tracking_shots.py). Every number on a page (cards, chart, tables) then uses the
adjusted expected values.
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

from common import TABLES, _all_shots

ADJ_VARS = ["Defender distance", "Shot type", "Dribbles", "Touch time", "Shot clock"]
DEFAULT = list(ADJ_VARS)
VALUE = np.array([2, 2, 3])  # by class: 2 under 10 ft, 2 from 10 ft+, 3


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p) - np.log1p(-p)


@st.cache_resource(show_spinner=False)
def _ctx():
    """Tracking estimates written by model/tracking_shots.py. Per-shot probabilities are memory-mapped, so only
    the shots on screen are read from disk."""
    meta_p = TABLES / "tracking_meta.json"
    if not meta_p.exists():
        return None
    meta = json.loads(meta_p.read_text())
    s = _all_shots()
    files = [TABLES / f"app_probs_{i}.npy" for i in range(len(meta.get("variables", [])))]
    if "combos" not in meta or meta.get("app_rows") != len(s) or not all(f.exists() for f in files) or \
            "cls" not in s or not (TABLES / "tracking_adj.parquet").exists():
        return None
    probs = {v: np.load(f, mmap_mode="r") for v, f in zip(meta["variables"], files)}
    cells_p = TABLES / "tracking_cells.parquet"
    return dict(meta=meta, probs=probs, cells=pd.read_parquet(cells_p) if cells_p.exists() else None)


@st.cache_resource(show_spinner=False)
def _adj_table():
    return pd.read_parquet(TABLES / "tracking_adj.parquet")


def combo_key(sel):
    return "|".join(v for v in ADJ_VARS if v in sel)


def available():
    return _ctx() is not None


def adjustment_bar(page):
    """Toggle row at the top of a page. The choice carries across pages. Returns a tuple of selected variables."""
    if not available():
        return ()
    saved = st.session_state.get("adj_saved", DEFAULT)
    sel = st.pills("Adjust expected points for", ADJ_VARS, selection_mode="multi", default=saved,
                   key=f"adj-{page}",
                   help="Expected points start from where and how each shot was taken. Each toggle also accounts "
                        "for that tracking split, estimated per shot from the NBA's season tracking totals. Shot "
                        "making, shot quality, points above expected, the shot chart and the shot context tables "
                        "all update. Defender distance matters most; the others change players by much less.")
    sel = [v for v in ADJ_VARS if v in (sel or [])]
    st.session_state["adj_saved"] = sel
    return tuple(sel)


def label(sel):
    return "location only" if not sel else "location + " + ", ".join(v.lower() for v in sel)


def _adjusted_logit(L, ci, probs, combo, sel, iters=4):
    """Same calculation as model/tracking_shots.adjusted_logit."""
    G = {v: np.asarray(combo["g"][v]) for v in sel}
    base = L + np.asarray(combo["delta"])[ci]
    s = {v: np.zeros_like(L) for v in sel}
    for _ in range(iters):
        for v in sel:
            O = base + sum(s[u] for u in sel if u != v)
            W = probs[v]
            p = (W * expit(O[:, None] + G[v][ci])).sum(1) / np.maximum(W.sum(1), 1e-9)
            s[v] = logit(np.clip(p, 1e-6, 1 - 1e-6)) - O
    return base + sum(s.values()), s, G


def adjusted_xfg_rows(rows, sel):
    """Adjusted expected FG% for the given shot rows (only those shots are computed)."""
    s = _all_shots()
    xfg = s.xfg.to_numpy()[rows].astype(np.float64)
    if not sel or _ctx() is None:
        return xfg
    c = _ctx()
    L = logit(np.clip(xfg, 1e-4, 1 - 1e-4))
    sub = {v: np.asarray(c["probs"][v][rows], dtype=np.float32) for v in sel}
    z, _, _ = _adjusted_logit(L, s.cls.to_numpy()[rows], sub, c["meta"]["combos"][combo_key(sel)], [v for v in ADJ_VARS if v in sel])
    return expit(z)


@st.cache_resource(show_spinner=False, max_entries=40)
def _diffs(sel):
    """Precomputed expected points removed by the adjustments (location minus adjusted), per player-season,
    player-season-zone and team-season-side, with an "All" season. Positive = harder shots than location says."""
    t = _adj_table()
    t = t[t.combo == combo_key(sel)]
    out = {}
    for kind, keys in [("player", ["season", "PLAYER_ID"]), ("zone", ["season", "PLAYER_ID", "zone"]),
                       ("team", ["season", "team", "side"])]:
        d = t[t.kind == kind][keys + ["d"]].copy()
        for k in keys:
            if d[k].dtype.name == "category":
                d[k] = d[k].astype(str)
        out[kind] = d
    return out


def adjust_table(df, kind, sel):
    """Shift a player/zone/team table to the selected adjustments. Adds `adj` (expected points per shot removed
    by the adjustments, i.e. how much harder the shots were than location alone says)."""
    df = df.copy()
    if not sel or not available():
        df["adj"] = 0.0
        return df
    keys = {"player": ["season", "PLAYER_ID"], "zone": ["season", "PLAYER_ID", "zone"],
            "team": ["season", "team", "side"]}[kind]
    d = _diffs(sel)[kind]
    df = df.merge(d, on=keys, how="left")
    df["d"] = df.d.fillna(0.0)
    per = df.d / df.fga
    df["adj"] = per
    df["xpts"] = df.xpts - df.d
    df["xpps"] = df.xpts / df.fga
    df["shot_quality"] = df.shot_quality - per
    df["pae"] = df.pae + df.d
    df["pae_pg"] = df.pae / df.games.clip(lower=1)
    for col in ["making", "making_raw", "making_lo", "making_hi"]:
        if col in df:
            df[col] = df[col] + per
    return df.drop(columns="d")


def player_shots(shots_df, sel):
    """Swap in adjusted expected FG% for a slice of shots (needs the `row` column)."""
    if not sel or not available():
        return shots_df
    return shots_df.assign(xfg=adjusted_xfg_rows(shots_df.row.to_numpy(), sel).astype(np.float32))


def bucket_expected(pid, season, var, sel):
    """Tracking buckets for one player: actual n, m, pts and expected points under the selected adjustments.
    Expected for a bucket = his tracked shots in it x the average adjusted FG% of the shots likely in it."""
    c = _ctx()
    if c is None or c["cells"] is None:
        return None
    from common import shots_by_player
    s = _all_shots()
    mine = shots_by_player()[pid]
    rows = mine.row.to_numpy() if season == "All" else mine.row.to_numpy()[(mine.season == season).to_numpy()]
    cells = c["cells"]
    cells = cells[(cells.PLAYER_ID == pid) & (cells.variable == var)
                  & ((cells.season == season) if season != "All" else True)]
    if not len(rows) or cells.empty:
        return None
    ci = s.cls.to_numpy()[rows]
    W = np.asarray(c["probs"][var][rows], dtype=np.float64)
    xfg = s.xfg.to_numpy()[rows].astype(np.float64)
    buckets = c["meta"]["buckets"][var]
    if sel:
        sub = {v: np.asarray(c["probs"][v][rows], dtype=np.float32) for v in sel}
        z, sv, G = _adjusted_logit(logit(np.clip(xfg, 1e-4, 1 - 1e-4)), ci, sub, c["meta"]["combos"][combo_key(sel)],
                                   [v for v in ADJ_VARS if v in sel])
        if var in sel:
            q = expit((z - sv[var])[:, None] + G[var][ci])
        else:
            q = np.repeat(expit(z)[:, None], W.shape[1], 1)
    else:
        q = np.repeat(xfg[:, None], W.shape[1], 1)
    classes = c["meta"]["classes"]
    seas = np.asarray(s.season.to_numpy()[rows]).astype(str)
    out = []
    for se in np.unique(seas):
        for k, cl in enumerate(classes):
            m = (seas == se) & (ci == k)
            if not m.any():
                continue
            w = W[m]
            rate = (w * q[m]).sum(0) / np.maximum(w.sum(0), 1e-9)
            out.append(pd.DataFrame({"season": se, "cls": cl, "bucket": buckets, "rate": rate,
                                     "has": w.sum(0) > 1e-6}))
    rates = pd.concat(out)
    rates = rates[rates.has]
    d = cells.merge(rates, on=["season", "cls", "bucket"], how="left")
    d["val"] = d.cls.map(dict(zip(classes, VALUE)))
    d["pts"] = d.m * d.val
    # a class with tracked shots but none in his shot chart (rare): fall back to his average in that bucket
    d["rate"] = d.rate.fillna(d.groupby("bucket").rate.transform("mean")).fillna((d.m / d.n.clip(lower=1)))
    d["xpts"] = d.n * d.rate * d.val
    d["xm"] = d.n * d.rate
    g = d.groupby("bucket")[["n", "m", "pts", "xpts", "xm"]].sum()
    return g.reindex([b for b in buckets if b in g.index])


@st.cache_resource(show_spinner=False)
def league_bucket_shares():
    c = _ctx()
    if c is None or c["cells"] is None:
        return None
    t = c["cells"].groupby(["season", "variable", "bucket"]).n.sum()
    a = c["cells"].groupby(["variable", "bucket"]).n.sum()
    a.index = pd.MultiIndex.from_tuples([("All",) + k for k in a.index])
    t = pd.concat([t, a])
    return t / t.groupby(level=[0, 1]).transform("sum")
