"""
Pull several seasons for the shot efficiency model by running pull_season.py once per
season. Keep this file in the same folder as pull_season.py. Season folders are created
next to these two scripts (e.g. ./2019-20).

Usage:
    pip install nba_api pandas
    python pull_all.py                          # every season 2013-14 through 2025-26 not already complete
    python pull_all.py 2013-14..2022-23         # a range (newest first)
    python pull_all.py 2016-17 2017-18          # specific seasons
    python pull_all.py 2013-14..2022-23 --check # just report what's complete, pull nothing
    python pull_all.py --no-pbp                 # skip play-by-play (about 10 min per season)

Seasons that are already complete (shots, all 17 tracking files, play-by-play for every game)
are skipped. Tracking data starts in 2013-14, so that is the earliest season worth pulling.

Plan for roughly 50 minutes per season with play-by-play, so 10 seasons is an overnight job.
Keep the laptop plugged in with sleep turned off. If it stops (throttling, sleep, lost Wi-Fi),
just run the same command again: anything already saved is skipped.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

FIRST, LAST = 2013, 2025          # 2013-14 (first tracked season) .. 2025-26
TRACKING_FILES = 17


def season_name(y):
    return f"{y}-{str(y + 1)[-2:]}"


def parse(specs):
    out = []
    for spec in specs:
        if ".." in spec:
            a, b = spec.split("..")
            ya, yb = int(a[:4]), int(b[:4])
            out += [season_name(y) for y in range(min(ya, yb), max(ya, yb) + 1)]
        else:
            out.append(season_name(int(spec[:4])))
    return sorted(set(out), reverse=True)  # newest first


def status(root, pbp=True):
    """(complete?, description) for one season folder."""
    shots_p = root / "shots.csv.gz"
    if not shots_p.exists():
        return False, "no shots yet"
    n_trk = len(list((root / "tracking").glob("*.csv"))) if (root / "tracking").exists() else 0
    games = pd.read_csv(shots_p, usecols=["GAME_ID"], dtype=str).GAME_ID.nunique()
    n_pbp = len(list((root / "pbp").glob("*.csv"))) if (root / "pbp").exists() else 0
    ok = n_trk >= TRACKING_FILES and (not pbp or n_pbp >= games)
    return ok, f"tracking {n_trk}/{TRACKING_FILES} | play-by-play {n_pbp}/{games} games"


ap = argparse.ArgumentParser()
ap.add_argument("seasons", nargs="*", default=[f"{season_name(FIRST)}..{season_name(LAST)}"],
                help="seasons like 2019-20, or ranges like 2013-14..2022-23")
ap.add_argument("--no-pbp", action="store_true", help="skip per-game play-by-play")
ap.add_argument("--check", action="store_true", help="only report what's complete")
args = ap.parse_args()

here = Path(__file__).resolve().parent
script = here / "pull_season.py"
if not script.exists():
    sys.exit("pull_season.py not found. Put it in the same folder as this file.")

seasons = parse(args.seasons)
todo = []
print("Season status")
for season in seasons:
    ok, desc = status(here / season, pbp=not args.no_pbp)
    print(f"  {season}: {'complete' if ok else 'to pull'} ({desc})")
    if not ok:
        todo.append(season)
if args.check or not todo:
    sys.exit(0 if not todo else None)
print(f"\nPulling {len(todo)} season(s), newest first. Roughly {50 * len(todo) / 60:.0f} hours with play-by-play.")

results = {}
for season in todo:
    print(f"\n{'=' * 60}\n  {season}\n{'=' * 60}")
    t0 = time.time()
    cmd = [sys.executable, str(script), season] + ([] if args.no_pbp else ["--pbp"])
    code = subprocess.call(cmd)
    mins = (time.time() - t0) / 60
    results[season] = "ok" if code == 0 else f"exit code {code}"
    print(f"  {season} finished in {mins:.0f} min ({results[season]})")

print("\nSummary")
incomplete = []
for season in todo:
    ok, desc = status(here / season, pbp=not args.no_pbp)
    print(f"  {season}: {'complete' if ok else 'INCOMPLETE'} ({desc})")
    if not ok:
        incomplete.append(season)
if incomplete:
    print("\nSome seasons are incomplete. Rerun the same command to resume.")
else:
    print(f"\nAll done. Data is in {here}. Tell Claude when it's done.")
