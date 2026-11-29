import numpy as np
import streamlit as st

from adjust import adjust_table, adjustment_bar, label, player_shots
from shot_ui import shot_chart_section
from context_ui import context_section
from common import (MAKING_HELP, QUALITY_HELP, TOTAL_HELP, cards_html, default_player, load_tables, player_options,
                    pools, seasons, shots_by_player)

ps0, psz, lg, meta = load_tables()
sel = adjustment_bar("player")
ps = adjust_table(ps0, "player", sel)
opts = player_options(ps0)
ids = list(opts)
pid_default = st.session_state.get("player_id", default_player(ps))

c1, c2 = st.columns([3, 1])
pid = c1.selectbox("Player", ids, index=ids.index(pid_default) if pid_default in ids else 0,
                   format_func=opts.get)
st.session_state["player_id"] = pid
mine_ps = ps[ps.PLAYER_ID == pid]
season_list = [s for s in seasons(ps) if s in set(mine_ps.season)]
season = c2.selectbox("Season", season_list)
row = mine_ps[mine_ps.season == season].iloc[0]
pool = pools(ps, sel)[season]

st.markdown(f"### {row.PLAYER_NAME}")
st.caption(f"{row.teams} · {season} · {int(row.fga):,} shots · {100 * row.fg3a / row.fga:.0f}% threes")


# ---- headline metrics -------------------------------------------------------------------------------
def card(label, value, col, center, sub, tip=None):
    spread = np.nanpercentile(np.abs(pool[col] - center), 90) or 1
    return dict(label=label, value=value, heat=(row[col] - center) / spread, tip=tip, sub=sub)


st.markdown(cards_html([
    card("Shot making", f"{100 * row.making:+.1f}", "making", 0.0,
         f"pts/100 vs expected · {row.pae:+.2f} total points",
         tip=f"{MAKING_HELP} Expected from {label(sel)}. Total points is the actual total: {row.pae:+.2f} points "
             f"scored above expected on {int(row.fga):,} shots (raw rate {100 * row.making_raw:+.1f} per 100, before "
             f"shrinkage)."),
    card("Shot quality", f"{100 * row.shot_quality:+.1f}", "shot_quality", 0.0, "pts/100 vs league",
         tip=f"{QUALITY_HELP} Expected from {label(sel)}."),
    card("Points per 100 attempts", f"{100 * row.total_pps:.1f}", "total_pps", row.league_total_pps,
         f"league {100 * row.league_total_pps:.1f}", tip=TOTAL_HELP),
    card("Shooting fouls drawn", f"{100 * row.sft_rate:.1f}%", "sft_rate", row.league_sft_rate,
         f"league {100 * row.league_sft_rate:.1f}%",
         tip=f"Share of shot attempts that drew a shooting foul. {int(row.and_ones)} and-ones, "
             f"{int(row.fouled_misses)} fouled misses."),
]), unsafe_allow_html=True)
st.caption("Red = better than league average, blue = worse; deeper color = further from average. "
           f"Expected points from {label(sel)}.")


# ---- shot chart -------------------------------------------------------------------------------------
allshots = player_shots(shots_by_player()[pid], sel)
shot_chart_section(allshots if season == "All" else allshots[allshots.season == season], "player",
                   f"p{pid}-{season}-{'|'.join(sel)}", "his", adj_text=label(sel))

# ---- shot context (tracking) -------------------------------------------------------------------------
context_section(pid, season, row, sel)
