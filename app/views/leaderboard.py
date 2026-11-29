import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from adjust import adjust_table, adjustment_bar, label
from common import (AXIS, COLD as BLUE, INK2, MAKING_HELP, MUTED, QUALITY_HELP, TOTAL_HELP, ZONES, heat_styler,
                    load_tables, load_teams, seasons, show, style)

ADJ_HELP = ("How much harder his shots were than their locations alone suggest, given the adjustments turned on "
            "at the top, in points per 100 shots. Positive = tougher shots (blue, like low shot quality).")

ps0, psz0, lg, meta = load_tables()
st.markdown("### Leaderboard")
sel = adjustment_bar("leaderboard")
ps, psz = adjust_table(ps0, "player", sel), adjust_table(psz0, "zone", sel)
show_teams = st.radio("Show", ["Players", "Teams"], horizontal=True, label_visibility="collapsed") == "Teams"

if show_teams:
    teams = adjust_table(load_teams(), "team", sel)
    t1, t2 = st.columns([1, 3.6])
    tseason = t1.selectbox("Season", [s for s in sorted(teams.season.unique()) if s != "All"][::-1] + ["All"],
                           key="team-season")
    off = teams[(teams.season == tseason) & (teams.side == "Offense")].set_index("team")
    de = teams[(teams.season == tseason) & (teams.side == "Defense")].set_index("team").reindex(off.index)
    tt = pd.DataFrame({
        "Team": off.index,
        "Off. pts/100 att.": 100 * off.total_pps, "Def. pts/100 att.": 100 * de.total_pps,
        "Net pts/100 att.": 100 * (off.total_pps - de.total_pps),
        "Shot making": 100 * off.making, "Shot quality": 100 * off.shot_quality, "Total points": off.pae,
        "Opp. shot making": 100 * de.making, "Opp. shot quality": 100 * de.shot_quality, "Opp. total points": de.pae,
    }).sort_values("Net pts/100 att.", ascending=False)
    tt.insert(0, "Rank", range(1, len(tt) + 1))
    lgt = off.league_total_pps.iloc[0]
    centers = {"Off. pts/100 att.": 100 * lgt, "Def. pts/100 att.": 100 * lgt, "Net pts/100 att.": 0.0,
               "Shot making": 0.0, "Shot quality": 0.0, "Total points": 0.0,
               "Opp. shot making": 0.0, "Opp. shot quality": 0.0, "Opp. total points": 0.0}
    fmt = {k: "{:+.1f}" for k in centers} | {"Off. pts/100 att.": "{:.1f}", "Def. pts/100 att.": "{:.1f}",
                                              "Total points": "{:+.2f}", "Opp. total points": "{:+.2f}"}
    st.dataframe(heat_styler(tt.reset_index(drop=True), centers, fmt,
                             invert=("Def. pts/100 att.", "Opp. shot making", "Opp. shot quality", "Opp. total points")),
                 width="stretch", height=1100, hide_index=True)
    st.caption("Points per 100 attempts count shooting-foul free throws and fouled misses. Shot making and quality are "
               "per 100 shots vs expected and vs league; total points is the season total vs expected. Opp. = what "
               "opponents did against the team. Red = good for the team (on defense, allowing less is red). "
               f"Expected points from {label(sel)}.")
    st.stop()

f1, f2, f3, f4, f5 = st.columns([1, 1, 1, 1.3, 1.1])
season = f1.selectbox("Season", seasons(ps))
zone = f2.selectbox("Zone", ["All"] + ZONES)
d = ps[ps.season == season] if zone == "All" else psz[(psz.season == season) & (psz.zone == zone)]
default_min = 300 if zone == "All" else 75
if season == "All":
    default_min *= 2
min_fga = f3.number_input("Minimum shots", min_value=1, value=default_min, step=25)
per_game = f5.radio("Points above expected", ["Season total", "Per game"], horizontal=False,
                    help="Actual points minus the points a league-average shooter would score on the same shots. "
                         "Per game divides by games with at least one shot, so partial seasons compare fairly.") == "Per game"
pae_col = "pae_pg" if per_game else "pae"
sort_opts = {"Shot making (model)": "making", "Points above expected": pae_col, "Shot making (raw)": "making_raw",
             "Shot quality": "shot_quality", "Points per 100 shots": "pps"}
if zone == "All":
    sort_opts["Total points per 100 attempts"] = "total_pps"
if sel:
    sort_opts["Tracking adjustment"] = "adj"
sort_by = f4.selectbox("Sort by", list(sort_opts))
d = d[d.fga >= min_fga].sort_values(sort_opts[sort_by], ascending=False)
lgz = lg[(lg.season == season) & (lg.zone == zone)].iloc[0]
st.caption(f"{len(d)} players · league {100 * lgz.pps:.1f} points per 100 shots"
           + (f" in this zone, which is {100 * lgz.zone_share:.0f}% of all shots" if zone != "All" else "")
           + ". Making and quality are per 100 shots; points above expected is a "
           + ("per-game" if per_game else "season") + " total.")

if d.empty:
    st.info("No players meet the minimum. Lower it to see more.")
    st.stop()

# ---- table ------------------------------------------------------------------------------------------
tab = pd.DataFrame({
    "Player": d.PLAYER_NAME, "Team": d.teams, "Shots": d.fga.astype(int),
    "Shot making": 100 * d.making, "Pts above exp.": d[pae_col], "Shot quality": 100 * d.shot_quality,
    "Points/100": 100 * d.pps, "FG%": 100 * d.fg_pct,
})
centers = {"Shot making": 0.0, "Pts above exp.": 0.0, "Shot quality": 0.0, "Points/100": 100 * lgz.pps,
           "FG%": 100 * lgz.fg_pct}
if sel:
    tab.insert(tab.columns.get_loc("Shot quality") + 1, "Tracking adj.", 100 * d.adj.to_numpy())
    centers["Tracking adj."] = 0.0
if zone == "All":
    tab["Total pts/100 att."] = 100 * d.total_pps.to_numpy()
    tab["Shooting-foul rate"] = 100 * d.sft_rate.to_numpy()
    centers["Total pts/100 att."] = 100 * d.league_total_pps.iloc[0]
    centers["Shooting-foul rate"] = 100 * d.league_sft_rate.iloc[0]
tab.insert(0, "Rank", range(1, len(tab) + 1))
fmt = {"Shot making": "{:+.1f}", "Tracking adj.": "{:+.1f}", "Pts above exp.": "{:+.2f}", "Shot quality": "{:+.1f}", "Points/100": "{:.1f}", "FG%": "{:.1f}",
       "Total pts/100 att.": "{:.1f}", "Shooting-foul rate": "{:.1f}%", "Shots": "{:,}"}
num = lambda h=None: st.column_config.Column(help=h)
event = st.dataframe(
    heat_styler(tab.reset_index(drop=True), centers, {k: v for k, v in fmt.items() if k in tab},
                invert=("Tracking adj.",)), width="stretch",
    height=420, hide_index=True, on_select="rerun", selection_mode="single-row",
    column_config={"Shot making": num(MAKING_HELP + " Points per 100 shots."), "Shot quality": num(QUALITY_HELP),
                   "Pts above exp.": num("Points above expected, " + ("per game." if per_game else "season total.")),
                   "Total pts/100 att.": num(TOTAL_HELP), "Tracking adj.": num(ADJ_HELP)})
st.caption("Red = better than league, blue = worse; deeper color = further from average. "
           f"Expected points from {label(sel)}.")
sel_rows = event.selection.rows if event and hasattr(event, "selection") else []
if sel_rows:
    pid = int(d.iloc[sel_rows[0]].PLAYER_ID)
    if st.button(f"Open {d.iloc[sel_rows[0]].PLAYER_NAME}'s player page", type="primary"):
        st.session_state["player_id"] = pid
        st.switch_page(st.session_state["pages"]["player"])
else:
    st.caption("Select a row to open that player's page.")

# ---- quality vs making ------------------------------------------------------------------------------
st.markdown("**Shot quality vs shot making** · each dot is a player")
x, y = 100 * d.shot_quality, 100 * d.making
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=x, y=y, mode="markers", name="Players",
    marker=dict(size=9, color=BLUE, opacity=0.8, line=dict(color="#fcfcfb", width=1.5)),
    customdata=np.stack([d.PLAYER_NAME, d.fga, 100 * d.making_lo, 100 * d.making_hi], axis=1),
    hovertemplate=("<b>%{customdata[0]}</b> (%{customdata[1]:,} shots)<br>Shot quality %{x:+.1f}"
                   "<br>Shot making %{y:+.1f} (80%: %{customdata[2]:+.1f} to %{customdata[3]:+.1f})<extra></extra>")))
top = d.assign(x=x, y=y).nlargest(5, "making")
fig.add_trace(go.Scatter(x=top.x, y=top.y, mode="text", text=top.PLAYER_NAME, textposition="top center",
                         textfont=dict(size=11, color=INK2), hoverinfo="skip", showlegend=False))
fig.add_hline(y=0, line=dict(color=AXIS, width=1.5))
fig.add_vline(x=0, line=dict(color=AXIS, width=1.5))
pad_x, pad_y = 0.08 * (x.max() - x.min()), 0.12 * (y.max() - y.min())
x0, x1 = min(x.min(), 0) - pad_x, max(x.max(), 0) + pad_x
y0, y1 = min(y.min(), 0) - pad_y, max(y.max(), 0) + pad_y
for tx, ty, txt, xa, ya in [(x0, y1, "Hard shots, made well", "left", "top"),
                             (x1, y1, "Easy shots, made well", "right", "top"),
                             (x0, y0, "Hard shots, made poorly", "left", "bottom"),
                             (x1, y0, "Easy shots, made poorly", "right", "bottom")]:
    fig.add_annotation(x=tx, y=ty, text=txt, showarrow=False, xanchor=xa, yanchor=ya,
                       font=dict(size=11, color=MUTED))
fig.update_xaxes(range=[x0, x1], title=dict(text="Shot quality (expected pts/100 vs league)", font=dict(color=MUTED, size=12)))
fig.update_yaxes(range=[y0, y1], title=dict(text="Shot making (pts/100 vs expected)", font=dict(color=MUTED, size=12)))
show(style(fig, height=480, legend=False))
