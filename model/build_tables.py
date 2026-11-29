"""Build every table the app reads, from the raw data folder.

    python model/build_tables.py                  # all season folders found in the data folder
    python model/build_tables.py --seasons 2024-25 2025-26

Layout expected (the default data folder is the parent of this model/ folder):
    data/
      2023-24/shots.csv.gz, 2023-24/pbp/*.csv  (one folder per season)
      model/        <- this code
      tables/       <- written here

Pipeline
  1. Play-by-play context for every shot (possession start, time into possession,
     shot clock estimate, putbacks, transition, score margin) and free-throw trips.
  2. Stage 1: expected FG% (xFG) from pooled gradient boosting on all seasons,
     cross-fitted by game so no shot's outcome leaks into its own expected value.
  3. Stage 2: linked hierarchical skill model (career + season deviation + zone),
     giving shrunk shot-making estimates with 80% intervals.
  4. Points-based tables by player x season x zone, plus league baselines.

Outputs (Parquet): shots, player_season, player_season_zone, team_season, league, meta.json
Runtime: about 5 minutes for three seasons.
"""
import argparse
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ft import player_season as ft_player_season  # noqa: E402
from ft import trips as ft_trips  # noqa: E402
from hier import HierSkill  # noqa: E402
from pbp_features import build as pbp_build  # noqa: E402
from xfg import FAMILIES, prepare  # noqa: E402
from xfg_gbm import XFG, categories  # noqa: E402

Z80 = 1.2816


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- loading
def load_pbp(root: Path, season: str) -> pd.DataFrame:
    """Combined play-by-play for a season, cached as <season>/pbp_all.csv.gz."""
    cache = root / season / "pbp_all.csv.gz"
    files = sorted((root / season / "pbp").glob("*.csv"))
    if cache.exists() and cache.stat().st_mtime >= max((f.stat().st_mtime for f in files), default=0):
        return pd.read_csv(cache, dtype={"gameId": str})
    if not files:
        raise SystemExit(f"No play-by-play files in {root / season / 'pbp'}")
    log(f"  combining {len(files)} play-by-play files for {season}")
    df = pd.concat((pd.read_csv(f, dtype={"gameId": str}) for f in files), ignore_index=True)
    df["gameId"] = df.gameId.str.zfill(10)
    df.to_csv(cache, index=False, compression="gzip")
    return df


def load_season(root: Path, season: str):
    shots = pd.read_csv(root / season / "shots.csv.gz", dtype={"GAME_ID": str})
    shots["GAME_ID"] = shots.GAME_ID.str.zfill(10)
    shots["season"] = season
    pbp = load_pbp(root, season)
    feats = pbp_build(pbp)
    ft = ft_trips(pbp)
    ft["season"] = season
    s = shots.merge(feats, on=["GAME_ID", "GAME_EVENT_ID"], how="left")
    log(f"  {season}: {len(s):,} shots, {s.poss_start.notna().mean():.1%} matched to play-by-play")
    return s, ft


# ------------------------------------------------------- group summaries
def summarize(s: pd.DataFrame, sk: HierSkill, seasons: list) -> pd.DataFrame:
    """Shot quality / shot making by (player, season, zone), with 'All' rollups.

    Shrunk making = mean over the group's shots of value * (p_adj - xFG), where p_adj is
    the skill model's posterior-mean make probability. Its 80% interval comes from the
    delta method on the player's posterior covariance."""
    s = s.copy()
    s["p_adj"] = sk.predict(s)
    pi, C, known = sk._new(s)
    w = s.p_adj * (1 - s.p_adj) * s.value  # d(points)/d(log-odds) per shot

    levels = [("season", "family"), ("season", None), (None, "family"), (None, None)]
    out = []
    for sea, fam in levels:
        key_season = s.season if sea else pd.Series("All", index=s.index)
        key_family = s.family if fam else pd.Series("All", index=s.index)
        keys = pd.DataFrame({"PLAYER_ID": s.PLAYER_ID, "season": key_season, "zone": key_family})
        gid, uniq = pd.MultiIndex.from_frame(keys).factorize()
        uniq = pd.MultiIndex.from_tuples(list(uniq), names=["PLAYER_ID", "season", "zone"])
        G = np.zeros((len(uniq), sk.K))
        for c in range(C.shape[1]):
            np.add.at(G, (gid, C[:, c]), w.to_numpy())
        g_player = sk.players.get_indexer(uniq.get_level_values(0))
        var = np.einsum("gk,gkl,gl->g", G, sk.cov[g_player], G)
        agg = pd.DataFrame({
            "gid": gid, "fga": 1, "fgm": s.SHOT_MADE_FLAG, "pts": s.SHOT_MADE_FLAG * s.value,
            "xfgm": s.xfg, "xpts": s.xfg * s.value, "adj_pts": s.p_adj * s.value, "fg3a": s.is3,
        }).groupby("gid").sum()
        t = uniq.to_frame(index=False).iloc[agg.index]
        t = t.assign(**{c: agg[c].to_numpy() for c in agg.columns})
        n = t.fga.to_numpy()
        t["fg_pct"] = t.fgm / n
        t["xfg_pct"] = t.xfgm / n
        t["pps"] = t.pts / n                      # actual points per shot
        t["xpps"] = t.xpts / n                    # expected points per shot (shot quality)
        t["making_raw"] = t.pps - t.xpps          # actual minus expected, unshrunk
        t["making"] = (t.adj_pts - t.xpts) / n    # shrunk skill estimate
        sd = np.sqrt(var[agg.index]) / n
        t["making_lo"], t["making_hi"] = t.making - Z80 * sd, t.making + Z80 * sd
        t["making_sd"] = sd
        out.append(t.drop(columns=["adj_pts"]))
    return pd.concat(out, ignore_index=True)


def league_table(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sea in [None] + sorted(s.season.unique()):
        d = s if sea is None else s[s.season == sea]
        for fam in [None] + FAMILIES:
            e = d if fam is None else d[d.family == fam]
            rows.append({"season": sea or "All", "zone": fam or "All", "fga": len(e),
                         "fg_pct": e.SHOT_MADE_FLAG.mean(), "xfg_pct": e.xfg.mean(),
                         "pps": (e.SHOT_MADE_FLAG * e.value).mean(), "xpps": (e.xfg * e.value).mean(),
                         "zone_share": len(e) / len(d)})
    return pd.DataFrame(rows)


def team_tables(s, ft_all):
    """Offense (a team's own shots) and defense (opponents' shots against it), per season and all seasons."""
    teams_in_game = s.groupby("GAME_ID").TEAM_NAME.unique()
    s = s.assign(OPP_TEAM_NAME=[t[1] if t[0] == me else t[0] for me, t in
                                zip(s.TEAM_NAME, teams_in_game.reindex(s.GAME_ID).to_numpy())])
    # team for each free throw: play-by-play team id when present, else the player's team in that game
    ft = ft_all.copy()
    id2name = s.drop_duplicates("TEAM_ID").set_index("TEAM_ID").TEAM_NAME
    if "TEAM_ID" in ft:
        ft["TEAM_NAME"] = ft.TEAM_ID.map(id2name).astype(object)
    else:
        ft["TEAM_NAME"] = pd.Series(None, index=ft.index, dtype=object)
    pg = s.drop_duplicates(["GAME_ID", "PLAYER_ID"]).set_index(["GAME_ID", "PLAYER_ID"]).TEAM_NAME
    miss = ft.TEAM_NAME.isna()
    ft.loc[miss, "TEAM_NAME"] = pg.reindex(pd.MultiIndex.from_frame(ft.loc[miss, ["GAME_ID", "PLAYER_ID"]])).to_numpy()
    ft = ft.dropna(subset=["TEAM_NAME"])
    ft["OPP_TEAM_NAME"] = [t[1] if t[0] == me else t[0] for me, t in
                           zip(ft.TEAM_NAME, teams_in_game.reindex(ft.GAME_ID).to_numpy())]
    sh = ft[ft.kind == "shooting"]

    rows = []
    for side, key in [("Offense", "TEAM_NAME"), ("Defense", "OPP_TEAM_NAME")]:
        for sea in sorted(s.season.unique()) + ["All"]:
            d = s if sea == "All" else s[s.season == sea]
            f = sh if sea == "All" else sh[sh.season == sea]
            lg_xpps = (d.xfg * d.value).mean()
            first = f[f.k == 1]
            lg_att = len(d) + (first.n >= 2).sum()
            lg_total = ((d.SHOT_MADE_FLAG * d.value).sum() + f.made.sum()) / lg_att
            lg_sft = len(first) / lg_att
            g = d.groupby(key).agg(fga=("value", "size"), fgm=("SHOT_MADE_FLAG", "sum"), games=("GAME_ID", "nunique"),
                                   fg3a=("is3", "sum"))
            g["pts"] = (d.SHOT_MADE_FLAG * d.value).groupby(d[key]).sum()
            g["xpts"] = (d.xfg * d.value).groupby(d[key]).sum()
            g["sft_trips"] = first.groupby(first[key]).size()
            g["fouled_misses"] = first[first.n >= 2].groupby(first[key]).size()
            g["sftm"] = f.groupby(f[key]).made.sum()
            g = g.fillna(0)
            g["pps"], g["xpps"] = g.pts / g.fga, g.xpts / g.fga
            g["making"] = (g.pts - g.xpts) / g.fga
            g["pae"] = g.pts - g.xpts
            g["pae_pg"] = g.pae / g.games
            g["shot_quality"] = g.xpps - lg_xpps
            g["fg_pct"] = g.fgm / g.fga
            att = g.fga + g.fouled_misses
            g["sft_rate"] = g.sft_trips / att
            g["total_pps"] = (g.pts + g.sftm) / att
            g["league_xpps"], g["league_total_pps"], g["league_sft_rate"] = lg_xpps, lg_total, lg_sft
            rows.append(g.reset_index().rename(columns={key: "team"}).assign(season=sea, side=side))
    return pd.concat(rows, ignore_index=True), s.OPP_TEAM_NAME


# --------------------------------------------------------------------- main
def fit_skill(s, seasons, out):
    """Linked skill model: career + season deviations correlated over time (AR(1)) + zone."""
    sk = HierSkill(seasons=seasons, use_season=True, season_ar=True).fit(s)
    pickle.dump(sk.slim(), open(out / "skill_model.pkl", "wb"))
    log("Skill model sigmas: " + ", ".join(f"{k} {v:.3f}" for k, v in sk.sigma.items())
        + f", season-to-season correlation {sk.rho:.3f}")
    return sk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent), help="folder holding the season folders")
    ap.add_argument("--seasons", nargs="*", help="default: every folder with a shots.csv.gz")
    ap.add_argument("--out", default=None, help="default: <data>/tables")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse the fitted models and scored shots from the last build (tables only)")
    ap.add_argument("--refit-skill", action="store_true",
                    help="with --reuse: keep the scored shots (expected FG%%) but refit the skill model")
    ap.add_argument("--no-tracking", action="store_true", help="skip the tracking step")
    args = ap.parse_args()
    root = Path(args.data)
    out = Path(args.out) if args.out else root / "tables"
    out.mkdir(parents=True, exist_ok=True)
    seasons = args.seasons or sorted(p.name for p in root.iterdir() if (p / "shots.csv.gz").exists())
    log(f"Seasons: {', '.join(seasons)}")

    cache = out / "_scored_shots.parquet"
    if args.reuse and cache.exists() and (out / "skill_model.pkl").exists():
        s = pd.read_parquet(cache)
        ft_all = pd.read_parquet(out / "_ft_trips.parquet")
        seasons = sorted(s.season.unique())
        if args.refit_skill:
            log(f"Reusing {len(s):,} scored shots; refitting the skill model")
            sk = fit_skill(s, seasons, out)
        else:
            sk = pickle.load(open(out / "skill_model.pkl", "rb"))
            seasons = sk.seasons
            log(f"Reusing models and {len(s):,} scored shots from the last build")
    else:
        # 1. load + play-by-play context
        parts, fts = zip(*(load_season(root, se) for se in seasons))
        raw = pd.concat(parts, ignore_index=True)
        # one name per franchise: older seasons use the name at the time (Charlotte Bobcats,
        # "Los Angeles Clippers"), so map every team ID to the name in its most recent game
        latest = raw.sort_values("GAME_DATE").drop_duplicates("TEAM_ID", keep="last").set_index("TEAM_ID").TEAM_NAME
        renamed = raw.TEAM_NAME != raw.TEAM_ID.map(latest)
        if renamed.any():
            log("  team names unified: " + ", ".join(sorted(f"{a} -> {b}" for a, b in
                set(zip(raw.TEAM_NAME[renamed], raw.TEAM_ID[renamed].map(latest))))))
        raw["TEAM_NAME"] = raw.TEAM_ID.map(latest)
        ft_all = pd.concat(fts, ignore_index=True)
        s = prepare(raw)  # drops backcourt heaves, adds zone / geometry columns
        s["value"] = np.where(s.is3 == 1, 3, 2)
        log(f"Shots: {len(s):,} (dropped {len(raw) - len(s):,} backcourt heaves)")

        # 2. stage 1: cross-fitted xFG
        x = XFG(use_pbp=True, **categories(s))
        s["xfg"] = x.cross_fit(s)
        pickle.dump(x.fit(s), open(out / "xfg_model.pkl", "wb"))
        log(f"xFG: mean {s.xfg.mean():.4f} vs actual {s.SHOT_MADE_FLAG.mean():.4f}")

        # 3. stage 2: linked skill model
        sk = fit_skill(s, seasons, out)
        s.to_parquet(cache, index=False)
        ft_all.to_parquet(out / "_ft_trips.parquet", index=False)

    # 4. tables
    tab = summarize(s, sk, seasons)
    league = league_table(s)
    lg = league.set_index(["season", "zone"])
    tab["league_xpps"] = lg.xpps.reindex(pd.MultiIndex.from_frame(tab[["season", "zone"]])).to_numpy()
    tab["shot_quality"] = tab.xpps - tab.league_xpps  # expected points per shot above league average

    names = s.sort_values("GAME_DATE").groupby("PLAYER_ID").agg(PLAYER_NAME=("PLAYER_NAME", "last"))
    teams = (s.sort_values("GAME_DATE").groupby(["PLAYER_ID", "season"]).TEAM_NAME
             .agg(lambda t: " / ".join(dict.fromkeys(t))).rename("teams").reset_index())
    teams_all = s.sort_values("GAME_DATE").groupby("PLAYER_ID").TEAM_NAME.last().rename("teams").reset_index().assign(season="All")
    tab = tab.merge(names, on="PLAYER_ID").merge(pd.concat([teams, teams_all]), on=["PLAYER_ID", "season"], how="left")

    # games with at least one shot, and points above expected as a season total (actual minus expected points)
    games = s.groupby(["PLAYER_ID", "season"]).GAME_ID.nunique()
    games_all = s.groupby("PLAYER_ID").GAME_ID.nunique()
    tab["games"] = [games.get((p, se), 0) if se != "All" else games_all.get(p, 0)
                    for p, se in zip(tab.PLAYER_ID, tab.season)]
    tab["pae"] = tab.pts - tab.xpts                     # raw points above expected (what actually happened)
    tab["pae_se"] = tab.making_sd * tab.fga             # model uncertainty scaled to the total
    tab["pae_pg"] = tab.pae / tab.games.clip(lower=1)

    ps = tab[tab.zone == "All"].drop(columns="zone").copy()
    ftp = ft_player_season(ft_all)
    ftp = pd.concat([ftp, ftp.drop(columns="season").groupby("PLAYER_ID").sum().reset_index().assign(season="All")])
    ps = ps.merge(ftp, on=["season", "PLAYER_ID"], how="left").fillna({c: 0 for c in ftp.columns if c not in ("season", "PLAYER_ID")})
    ps["shot_attempts"] = ps.fga + ps.fouled_misses                # FGA + fouled misses (not FGA)
    ps["sft_rate"] = ps.sft_trips / ps.shot_attempts                # shooting fouls drawn per attempt
    ps["ft_pps"] = ps.sftm / ps.shot_attempts                       # FT points per attempt from shooting fouls
    ps["total_pps"] = (ps.pts + ps.sftm) / ps.shot_attempts         # all points generated per attempt
    lg_ft = ps.groupby("season")[["pts", "sftm", "sft_trips", "shot_attempts"]].sum()
    for col, num in [("league_sft_rate", "sft_trips"), ("league_ft_pps", "sftm")]:
        ps[col] = ps.season.map(lg_ft[num] / lg_ft.shot_attempts)
    ps["league_total_pps"] = ps.season.map((lg_ft.pts + lg_ft.sftm) / lg_ft.shot_attempts)
    psz = tab[tab.zone != "All"].copy()

    teams, opp = team_tables(s, ft_all)
    s["OPP_TEAM_NAME"] = opp.to_numpy()

    shot_cols = ["GAME_ID", "GAME_EVENT_ID", "GAME_DATE", "season", "PLAYER_ID", "PLAYER_NAME", "TEAM_NAME", "OPP_TEAM_NAME",
                 "PERIOD", "MINUTES_REMAINING", "SECONDS_REMAINING", "LOC_X", "LOC_Y", "dist_ft", "family",
                 "SHOT_ZONE_BASIC", "ACTION_TYPE", "is3", "value", "SHOT_MADE_FLAG", "xfg",
                 "poss_start", "poss_secs", "clock_proxy", "transition", "putback", "margin"]
    shots_out = s[shot_cols].rename(columns={"family": "zone", "SHOT_MADE_FLAG": "made"})
    shots_out["p_adj"] = sk.predict(s).astype("float32")
    shots_out["xfg"] = shots_out.xfg.astype("float32")

    shots_out.to_parquet(out / "shots.parquet", index=False)
    ps.to_parquet(out / "player_season.parquet", index=False)
    psz.to_parquet(out / "player_season_zone.parquet", index=False)
    league.to_parquet(out / "league.parquet", index=False)
    teams.to_parquet(out / "team_season.parquet", index=False)
    meta = {"built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seasons": seasons,
            "shots": int(len(s)), "players": int(s.PLAYER_ID.nunique()),
            "skill_sigmas": {k: round(float(v), 4) for k, v in sk.sigma.items()},
            "season_rho": round(float(getattr(sk, "rho", 0.0)), 4),
            "interval": "80% (posterior, normal approximation)",
            "last_game_date": int(s.GAME_DATE.max())}
    json.dump(meta, open(out / "meta.json", "w"), indent=2)
    log(f"Wrote {out}: shots {len(shots_out):,} | player_season {len(ps):,} | player_season_zone {len(psz):,}")
    return root, out, seasons, args.no_tracking


def run_tracking(root, out, seasons, skip=False):
    """Tracking step in a separate process, after main() has returned, so the memory held by the scored
    shots is freed first (13 seasons need it)."""
    import subprocess
    if skip or not any((root / se / "tracking" / "def.csv").exists() for se in seasons):
        return
    log("tracking: fitting shot-level estimates and adjustments (the longest step)")
    code = subprocess.call([sys.executable, str(HERE / "tracking_shots.py"), "--root", str(root),
                            "--tables", str(out)])
    log("tracking tables written" if code == 0 else f"tracking step failed (exit code {code})")


if __name__ == "__main__":
    run_tracking(*main())
