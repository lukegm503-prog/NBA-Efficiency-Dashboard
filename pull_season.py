"""
Full-season pull for the shot efficiency app.

Fixes from the probe:
  * ShotChartDetail caps a response at 102,400 rows, so shots are pulled per team
    (30 calls) and checked against the league total.
  * Play-by-play and matchups are per game, so each game is cached to disk and the
    script resumes where it left off if it is interrupted or throttled.

Usage:
    pip install nba_api pandas
    python pull_season.py 2025-26                 # shots + tracking grid + synergy (~10 min)
    python pull_season.py 2025-26 --pbp           # + play-by-play for every game (~40 min)
    python pull_season.py 2025-26 --pbp --matchups  # + defensive matchups (~80 min total)

Before 2015-16, Synergy play types are tried once and skipped if the NBA has none for that season.

Output: <this script's folder>/<season>/ ... Rerunning skips anything already saved.
"""
import argparse
import itertools
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import (
    boxscorematchupsv3,
    leaguedashplayerptshot,
    playbyplayv3,
    shotchartdetail,
    synergyplaytypes,
)
from nba_api.stats.static import teams as static_teams

ap = argparse.ArgumentParser()
ap.add_argument("season", nargs="?", default="2025-26")
ap.add_argument("--season-type", default="Regular Season")
ap.add_argument("--pbp", action="store_true", help="pull play-by-play for every game")
ap.add_argument("--matchups", action="store_true", help="pull BoxScoreMatchupsV3 for every game")
ap.add_argument("--pause", type=float, default=1.2, help="seconds between calls")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent),
                help="folder that holds the season folders (default: this script's folder)")
args = ap.parse_args()

SEASON, STYPE = args.season, args.season_type
ROOT = Path(args.out) / SEASON
for sub in ["tracking", "synergy", "pbp", "matchups"]:
    (ROOT / sub).mkdir(parents=True, exist_ok=True)


def fetch(label, fn, tries=4):
    """Call an endpoint with backoff. Returns list of DataFrames or None."""
    for k in range(tries):
        time.sleep(args.pause * (1 + 2 * k))
        try:
            return fn().get_data_frames()
        except Exception as e:  # noqa: BLE001
            print(f"  retry {k + 1}/{tries} {label}: {type(e).__name__}")
    print(f"  GAVE UP: {label}")
    return None


# ------------------------------------------------------------------ shots
shots_path = ROOT / "shots.csv.gz"
if not shots_path.exists():
    print("== Shots (per team) ==")
    parts, league_avg = [], None
    for t in static_teams.get_teams():
        d = fetch(t["abbreviation"], lambda: shotchartdetail.ShotChartDetail(
            team_id=t["id"], player_id=0, season_nullable=SEASON,
            season_type_all_star=STYPE, context_measure_simple="FGA", timeout=60))
        if d:
            parts.append(d[0])
            league_avg = d[1]
            print(f"  {t['abbreviation']}: {len(d[0]):,}")
    shots = pd.concat(parts).drop_duplicates(["GAME_ID", "GAME_EVENT_ID"])
    shots.to_csv(shots_path, index=False)
    league_avg.to_csv(ROOT / "shot_league_averages.csv", index=False)
    expected = league_avg.FGA.sum()
    print(f"  total shots {len(shots):,} vs league-average table {expected:,} "
          f"({len(shots) / expected:.1%})")
else:
    shots = pd.read_csv(shots_path, dtype={"GAME_ID": str})
    print(f"Shots cached: {len(shots):,}")

# --------------------------------------------------- tracking cross tabs
DIMS = {
    "close_def_dist_range_nullable": ["0-2 Feet - Very Tight", "2-4 Feet - Tight",
                                      "4-6 Feet - Open", "6+ Feet - Wide Open"],
    "general_range_nullable": ["Catch and Shoot", "Pullups", "Less Than 10 ft"],
    "dribble_range_nullable": ["0 Dribbles", "1 Dribble", "2 Dribbles",
                               "3-6 Dribbles", "7+ Dribbles"],
    "shot_clock_range_nullable": ["24-22", "22-18 Very Early", "18-15 Early",
                                  "15-7 Average", "7-4 Late", "4-0 Very Late"],
    "touch_time_range_nullable": ["Touch < 2 Seconds", "Touch 2-6 Seconds",
                                  "Touch 6+ Seconds"],
}
SHORT = {"close_def_dist_range_nullable": "def", "general_range_nullable": "general",
         "dribble_range_nullable": "dribbles", "shot_clock_range_nullable": "shotclock",
         "touch_time_range_nullable": "touch"}


def pt_call(filters):
    return lambda: leaguedashplayerptshot.LeagueDashPlayerPtShot(
        season=SEASON, season_type_all_star=STYPE, per_mode_simple="Totals",
        timeout=60, **filters)


def pull_grid(name, keys, extra=None):
    out = ROOT / "tracking" / f"{name}.csv"
    if out.exists():
        return
    rows = []
    for combo in itertools.product(*[DIMS[k] for k in keys]):
        f = dict(zip(keys, combo), **(extra or {}))
        d = fetch(f"{name} {combo}", pt_call(f))
        if d is None:
            return  # leave file absent so a rerun retries this grid
        df = d[0]
        for k, v in zip(keys, combo):
            df[SHORT[k]] = v
        rows.append(df)
    pd.concat(rows).to_csv(out, index=False)
    print(f"  {name}: {sum(len(r) for r in rows):,} rows")


print("== Tracking cross tabs ==")
if not (ROOT / "tracking" / "overall.csv").exists():
    d = fetch("overall", pt_call({}))
    if d:
        d[0].to_csv(ROOT / "tracking" / "overall.csv", index=False)
for k in DIMS:                                  # one-way splits
    pull_grid(SHORT[k], [k])
for a, b in itertools.combinations(DIMS, 2):    # every two-way cross tab
    pull_grid(f"{SHORT[a]}_x_{SHORT[b]}", [a, b])
# defender distance on shots 10 ft and out (the "Closest Defender 10ft+" view)
pull_grid("def_10ft_plus", ["close_def_dist_range_nullable"],
          {"shot_dist_range_nullable": ">=10.0"})

# sanity check: one-way bins should sum to the overall total
overall = pd.read_csv(ROOT / "tracking" / "overall.csv")
for k in DIMS:
    p = ROOT / "tracking" / f"{SHORT[k]}.csv"
    if p.exists():
        r = pd.read_csv(p).FGA.sum() / overall.FGA.sum()
        flag = "" if 0.95 < r < 1.02 else "  <-- check filter strings"
        print(f"  {SHORT[k]:<10} bins sum to {r:.3f} of overall FGA{flag}")

# ---------------------------------------------------------------- synergy
print("== Synergy play types ==")
OLD_SEASON = int(SEASON[:4]) < 2015  # Synergy play types may not exist this far back
PLAY_TYPES = ["Transition", "Isolation", "PRBallHandler", "PRRollman", "Postup",
              "Spotup", "Handoff", "Cut", "OffScreen", "OffRebound", "Misc"]
for pt in PLAY_TYPES:
    out = ROOT / "synergy" / f"{pt}.csv"
    if out.exists():
        continue
    d = fetch(pt, tries=1 if OLD_SEASON else 4, fn=lambda: synergyplaytypes.SynergyPlayTypes(
        season=SEASON, season_type_all_star=STYPE, player_or_team_abbreviation="P",
        play_type_nullable=pt, type_grouping_nullable="offensive",
        per_mode_simple="Totals", timeout=60))
    if d and len(d[0]):
        d[0].to_csv(out, index=False)
        print(f"  {pt}: {len(d[0])} players")
    elif OLD_SEASON:
        print("  no Synergy data for this season, skipping play types")
        break

# ----------------------------------------------------- per-game endpoints
games = sorted(shots.GAME_ID.astype(str).str.zfill(10).unique())


def per_game(kind, make):
    todo = [g for g in games if not (ROOT / kind / f"{g}.csv").exists()]
    print(f"== {kind}: {len(games) - len(todo)} cached, {len(todo)} to pull ==")
    for i, g in enumerate(todo, 1):
        d = fetch(f"{kind} {g}", make(g))
        if d:
            d[0].to_csv(ROOT / kind / f"{g}.csv", index=False)
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}")


if args.pbp:
    per_game("pbp", lambda g: lambda: playbyplayv3.PlayByPlayV3(game_id=g, timeout=60))
if args.matchups:
    per_game("matchups", lambda g: lambda: boxscorematchupsv3.BoxScoreMatchupsV3(
        game_id=g, timeout=60))

print(f"\nDone. Data in {ROOT.resolve()}")
