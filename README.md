# NBA Shot Efficiency: Shot Making vs. Shot Selection

Field goal percentage mixes two different things: **which shots a player takes**, and **how well he makes them**. A center who only dunks and a guard who lives on contested pull-ups can shoot the same percentage for completely different reasons. This project separates the two for every NBA player since 2013-14, using 2.7 million shots, and puts the results in an interactive app.

**Live app:** https://nba-efficiency-dashboard.streamlit.app/

![Player page](docs/player.png)

It started as an Excel prototype built on nba.com's shot dashboard numbers. This version models how hard each individual shot was.

## How it works

**1. Expected FG% for every shot.** A gradient-boosted model predicts how often a league-average shooter makes each shot. It uses the exact location, the shot type (pull-up, driving layup, step-back...), the game clock, and play-by-play context known before the shot: how the possession started, time into the possession, an estimated shot clock, putbacks, transition, and score margin. Every prediction comes from a model that never saw that shot (5-fold cross-fitting by game), so a player's own makes can't leak into his expected value.

**2. Shot-making skill.** A hierarchical logistic model estimates how far each player shoots above or below expected, in three layers: career skill, a deviation for each season, and a deviation for each zone. Neighboring seasons are linked (year-to-year correlation of about 0.85), so a long career informs this season without anchoring it to a player's younger self. Small samples are pulled toward the player's level in nearby seasons, and every estimate comes with an 80% interval.

**3. Points, not percentages.** Results are reported per 100 shots, so twos and threes compare fairly. Free-throw creation counts shooting-foul free throws and treats fouled misses as attempts, because the box score drops them.

**4. Tracking adjustments.** The NBA publishes defender distance, catch-and-shoot vs. pull-up, dribbles, touch time, and shot clock only as season totals per player, not per shot. A second model estimates each shot's chances of falling in each bucket, matched exactly to every player's real totals. Toggles in the app add these to the expected points. Applied one at a time, defender distance is the only adjustment that makes shot making more consistent from year to year, so it captures difficulty that location alone misses.

## How well it predicts

Every model below was fit on shots before January 16, 2026 and tested on the rest of the 2025-26 season: 109,893 shots no model had seen. Lower log loss is better.

| Predicting each shot with | Log loss |
|---|---|
| League average for every shot | 0.6919 |
| Zone averages | 0.6572 |
| Expected FG% (location, shot type, play-by-play context) | 0.6327 |
| **Expected FG% + player shot-making skill** | **0.6308** |

Adding player skill makes the biggest difference when predicting each player's total:

- **Predicted makes per player:** for the 358 players with 100+ test shots, predicted makes missed actual makes by **9.6** on average (RMSE), against **12.5** using expected FG% alone. That's a 23% smaller error.
- **Interval calibration:** the 80% intervals contained **79.3%** of players' actual makes, close to the 80% they promise.

These numbers come from `model/validate.py` ([output](docs/validation.json)). The app's "How it works" page shows the original development run (9.57 RMSE, 80.2% coverage). The small differences come from different library versions.

![Leaderboard](docs/leaderboard.png)

## The app

- **Player:** shot chart colored by points above expected, shot making and shot quality with intervals, and shot context
- **Team:** the same views for a team's offense, or for opponents' shots against its defense
- **Leaderboard:** every player or team, sortable, with a shot quality vs. shot making scatter
- **Compare:** up to three players side by side, by zone and season by season
- **How it works:** method and validation

## Data

Shot charts, play-by-play, and player tracking totals come from nba.com through [nba_api](https://github.com/swar/nba_api): 13 regular seasons (2013-14 to 2025-26), 2,723,752 shots by 1,693 players. The raw data is several GB and not included. `pull_all.py` downloads it, about 50 minutes per season with play-by-play.

The `app_data/` folder holds the precomputed tables the hosted app reads (about 170 MB, every file under 50 MB).

## Run it yourself

```bash
pip install -r model/requirements.txt
python pull_all.py                    # raw data, one folder per season (overnight for all 13)
python model/build_tables.py          # expected FG%, skill model, tracking adjustments -> tables/
python model/validate.py              # holdout test above (about 15 minutes)
cd app && streamlit run app.py        # opens the app in your browser
```

To run the app without pulling any data, skip to the last line. It falls back to `app_data/`.

To update the live app after a rebuild, run `python model/export_app_data.py` and commit `app_data/`.

## Repository structure

```
pull_all.py, pull_season.py   download data from nba.com
model/
  pbp_features.py     possession context from play-by-play
  xfg.py, xfg_gbm.py  shot preparation and the expected FG% model
  hier.py             hierarchical shot-making skill model
  ft.py               free throws from shooting fouls
  tracking.py, tracking_shots.py   tracking-bucket estimates and adjustments
  build_tables.py     runs the full pipeline
  validate.py         out-of-sample test
  export_app_data.py  copies the app's tables into app_data/
app/                  Streamlit app (app.py is the entry point)
app_data/             precomputed tables for the hosted app
docs/                 screenshots and validation output
```

## Limitations

- No single shot's defender distance, dribbles, or touch time is known. The per-shot values are estimates, so adjusted charts are most reliable where a player has plenty of shots.
- Zone skill is estimated at the career level, not per season.
- Rookies start at league average until they build a sample.
- On team defense, the defender adjustment removes the credit for contesting shots.

---

Luke Morris | Business Analytics, Trinity University
