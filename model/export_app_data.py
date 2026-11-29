"""Copy the files the app reads from tables/ into app_data/, the folder the hosted demo uses.

    python model/export_app_data.py

Run it after build_tables.py (which also runs the tracking step) whenever you want to update the live app,
then commit app_data/. Every file stays under GitHub's 100 MB limit (the largest is about 40 MB).
Each update adds about 170 MB to the repository history, so update the demo occasionally rather
than after every rebuild.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["player_season.parquet", "player_season_zone.parquet", "league.parquet", "team_season.parquet",
         "meta.json", "tracking_adj.parquet", "tracking_cells.parquet", "tracking_effects.parquet",
         "tracking_meta.json", "app_shots.feather"] + [f"app_probs_{i}.npy" for i in range(5)]


def main():
    src, dst = ROOT / "tables", ROOT / "app_data"
    dst.mkdir(exist_ok=True)
    total = 0
    for name in FILES:
        f = src / name
        if not f.exists():
            raise SystemExit(f"Missing {f}. Run model/build_tables.py first.")
        size = f.stat().st_size
        if size > 95e6:
            raise SystemExit(f"{name} is {size / 1e6:.0f} MB, over GitHub's per-file limit.")
        shutil.copy2(f, dst / name)
        total += size
    print(f"Copied {len(FILES)} files ({total / 1e6:.0f} MB) to {dst}")


if __name__ == "__main__":
    main()
