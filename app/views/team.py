import numpy as np
import streamlit as st

from adjust import adjust_table, adjustment_bar, label, player_shots
from common import cards_html, load_tables, load_teams, shots_by_team
from shot_ui import shot_chart_section

ps, psz, lg, meta = load_tables()
sel = adjustment_bar("team")
teams = adjust_table(load_teams(), "team", sel)
team_names = sorted(teams.team.unique())
season_list = [s for s in sorted(teams.season.unique()) if s != "All"][::-1] + ["All"]

# default to the selected player's latest team, if there is one
default = st.session_state.get("team_name")
if default not in team_names and "player_id" in st.session_state:
    t = ps[(ps.PLAYER_ID == st.session_state["player_id"]) & (ps.season != "All")].sort_values("season")
    if len(t):
        default = str(t.teams.iloc[-1]).split(" / ")[-1]
if default not in team_names:
    default = team_names[0]

c1, c2, c3 = st.columns([2.2, 1, 1])
team = c1.selectbox("Team", team_names, index=team_names.index(default))
st.session_state["team_name"] = team
season = c2.selectbox("Season", season_list)
side = c3.radio("View", ["Offense", "Defense"], horizontal=True,
                help="Offense: the team's own shots. Defense: what opponents shot against them.")

row = teams[(teams.team == team) & (teams.season == season) & (teams.side == side)].iloc[0]
pool = teams[(teams.season == season) & (teams.side == side)]
good = 1 if side == "Offense" else -1          # on defense, allowing less is better (red)

st.markdown(f"### {team}" + (" · defense" if side == "Defense" else ""))
st.caption(f"{season} · {int(row.games)} games · {int(row.fga):,} shots"
           + (" taken" if side == "Offense" else " by opponents") + f" · {100 * row.fg3a / row.fga:.0f}% threes")


def card(label, value, col, center, sub, tip=None):
    spread = np.nanpercentile(np.abs(pool[col] - center), 90) or 1
    return dict(label=label, value=value, heat=good * (row[col] - center) / spread, tip=tip, sub=sub)


who = "" if side == "Offense" else "Opponent "
st.markdown(cards_html([
    card(f"{who}Shot making", f"{100 * row.making:+.1f}", "making", 0.0,
         f"pts/100 vs expected · {row.pae:+.2f} total points",
         tip="Points scored minus what league-average shooters would score on the same shots, per 100 shots. "
             "Total points is the season total."),
    card(f"{who}Shot quality", f"{100 * row.shot_quality:+.1f}", "shot_quality", 0.0, "pts/100 vs league",
         tip="Expected points per 100 shots minus the league average: how good the shots are, before anyone "
             "makes or misses them."),
    card(f"{who}Points per 100 attempts", f"{100 * row.total_pps:.1f}", "total_pps", row.league_total_pps,
         f"league {100 * row.league_total_pps:.1f}",
         tip="All points per 100 shot attempts, counting shooting-foul free throws and fouled misses."),
    card("Shooting fouls drawn" if side == "Offense" else "Shooting fouls committed", f"{100 * row.sft_rate:.1f}%",
         "sft_rate", row.league_sft_rate, f"league {100 * row.league_sft_rate:.1f}%",
         tip="Share of shot attempts that drew a shooting foul."),
]), unsafe_allow_html=True)
st.caption("Red = better than league average, blue = worse"
           + (" (on defense, allowing less is better)" if side == "Defense" else "") + f". Expected points from {label(sel)}."
           + (" With defender distance on, opponents' expected points already account for how closely they were "
              "guarded, so contesting shots no longer counts in the defense's favor."
              if side == "Defense" and "Defender distance" in sel else ""))

shots = player_shots(shots_by_team(side)[team], sel)
shot_chart_section(shots if season == "All" else shots[shots.season == season], "team",
                   f"t{team}-{season}-{side}-{'|'.join(sel)}", "the team's" if side == "Offense" else "opponents'",
                   rate_lim=0.10, sign=good, adj_text=label(sel))
