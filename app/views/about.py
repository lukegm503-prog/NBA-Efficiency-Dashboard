import streamlit as st

from common import load_tables

ps, psz, lg, meta = load_tables()
sig = meta["skill_sigmas"]
rho = meta.get("season_rho", 0.0)

st.markdown("### How the numbers are built")
st.markdown(f"""
Data: {meta['shots']:,} shots by {meta['players']:,} players across {', '.join(meta['seasons'])}
(regular season, backcourt heaves excluded), through games on {str(meta['last_game_date'])[:4]}-{str(meta['last_game_date'])[4:6]}-{str(meta['last_game_date'])[6:]}.
Tables built {meta['built_utc'].replace('T', ' ').replace('+00:00', ' UTC')}.

**1. Expected FG% for every shot.** A gradient-boosted model trained on all seasons predicts how often a
league-average shooter makes each shot, from its exact location, the shot type (pull-up, driving layup,
step-back...), the game clock, and play-by-play context known before the shot: how the possession started,
seconds into the possession, an estimated shot clock, putbacks, transition and score margin. Every prediction
comes from a model that never saw that shot (5-fold cross-fitting by game), so a player's makes can't leak
into his own expected value.

**2. Shot-making skill.** A hierarchical logistic model estimates how far each player sits above or below
expected, with three layers: career skill, a season deviation and a zone deviation. Season deviations are
correlated over time: neighboring seasons share more than distant ones (year-to-year correlation
{rho:.2f}), so a 13-season career doesn't anchor this season to a player's younger self. Each layer's spread is
estimated from the data: career skill varies by about {sig['career']:.2f} log-odds between players (roughly
{sig['career'] * 24.9:.1f} FG% points), seasons move a player by about {sig['season']:.2f} ({sig['season'] * 24.9:.1f} points),
and zone specialties by about {sig['zone']:.2f}. Small samples are pulled toward the player's level in nearby
seasons, and every estimate gets an 80% interval.

**3. Points, not percentages.** Everything is reported per 100 shots so 2s and 3s compare fairly.
Free-throw creation counts shooting-foul free throws and treats fouled misses as attempts, because the box
score drops them.
""")

st.markdown("**How well it predicts** (fit before Jan 16, 2026; tested on the rest of 2025-26, 109,893 shots)")
st.dataframe({
    "Model": ["League average for every shot", "Zone averages",
              "Expected FG% (location, shot type, play-by-play context)", "+ player skill (this app)"],
    "Log loss (lower is better)": [0.6919, 0.6572, 0.6328, 0.6309],
}, width="stretch", hide_index=True)
st.markdown("""
- Predicted makes for the 358 players with 100+ test shots were off by 9.57 on average (RMSE), vs 12.48 using
  expected FG% alone.
- How seasons are linked matters: treating every season as an independent deviation from one 13-season career
  level gave 9.74; using only the last 5 seasons, 9.55; correlated seasons (this app), 9.57 while keeping
  estimates for every season back to 2013-14.
- 80% intervals contained 80.2% of players' actual makes.
- Expected FG% by situation lands within 0.2 points of actual: late shot clock 30.9% vs 30.7%, transition
  53.7% vs 53.6%, putbacks 54.1% vs 54.0%.

**4. Tracking adjustments.** The NBA publishes defender distance, shot type (catch and shoot vs pull-up),
dribbles, touch time and shot clock only as season totals per player, not per shot. A second model estimates,
for every shot, how likely it was to fall in each bucket. It learns from the shot description (step-back,
cutting dunk, putback...), distance, transition, how the possession started, time into the possession and the
estimated shot clock, by matching every player's bucket totals at once (the defender model also matches the
defender x catch-and-shoot/pull-up totals). Each player's estimates are then scaled to add up exactly to his
real totals.

The toggles at the top of each page add these splits to the expected points. For every combination, bucket
effects are fit jointly (so overlapping splits like pull-ups, dribbles and touch time don't double count), set
so each bucket's expected FG% matches its actual league FG% (all within 0.5 points), with the league total
unchanged. Shot making, shot quality, points above expected, the chart and the shot context tables all use the
adjusted values; "Tracking adj." is how much the adjustments lowered (or raised) a player's expected points.

How much each adjustment matters (players with 400+ shots in back-to-back seasons, averaged over all 12
pairs of consecutive seasons):

| Adjustment | Typical change per player (pts/100) | Shot making year-to-year correlation |
|---|---|---|
| None (location and shot description only) | 0 | 0.630 |
| Defender distance | 1.8 | 0.653 |
| Shot type | 1.1 | 0.623 |
| Dribbles | 2.5 | 0.629 |
| Touch time | 1.8 | 0.628 |
| Shot clock | 0.3 | 0.626 |
| All five | 2.8 | 0.639 |

Defender distance is the one adjustment that makes shot making more repeatable, so it captures real
difficulty the location model misses. Shot type, dribbles and touch time move players noticeably but make the
number slightly less repeatable, which suggests they also absorb some genuine skill (making tough pull-ups is a
skill). Shot clock changes almost nothing.

- Wide-open shots under 10 ft go in 85.3% of the time vs 67.2% expected from location and shot description
  (many are dunks and cuts); very tight ones 47.9% vs 54.9%. On 3s: wide open 38.5% vs 36.4%, tight 29.6% vs
  35.7%.
- Tested on 2025-26 with the defender model trained only on the two seasons before it: each player's defender x
  shot-type split was off by 8.0% of shots, vs 11.3% when spreading his contest mix evenly over his shots.
- Estimated shot types match each player's official catch-and-shoot, pull-up and under-10-ft totals within a
  median 2.5 to 4.4%.

**Limits.** No single shot's defender distance, dribbles or touch time is known; the per-shot values are
estimates, so adjusted charts are most reliable where there are plenty of shots. Adjustments shift the shrunk
shot-making estimate by the unshrunk adjustment. On team defense, the defender adjustment removes the credit for
contesting shots. Zone skill is career-level rather than per season. Rookies start at league average.
""")
