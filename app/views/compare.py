import numpy as np
import pandas as pd
import streamlit as st

from adjust import adjust_table, adjustment_bar, label
from common import (SERIES, ZONES, default_player, interval_chart, load_tables, player_options, pools,
                    qualifier, seasons, show, tint)

ps0, psz0, lg, meta = load_tables()
opts = player_options(ps0)

st.markdown("### Compare players")
sel = adjustment_bar("compare")
ps, psz = adjust_table(ps0, "player", sel), adjust_table(psz0, "zone", sel)
c1, c2 = st.columns([3, 1])
start = st.session_state.get("compare_ids") or [st.session_state.get("player_id", default_player(ps))]
picked = c1.multiselect("Players (up to 3)", list(opts), default=[p for p in start if p in opts],
                        format_func=lambda i: opts[i], max_selections=3)
st.session_state["compare_ids"] = picked
season = c2.selectbox("Season", seasons(ps))
if not picked:
    st.info("Pick one to three players.")
    st.stop()

rows = ps[(ps.season == season) & ps.PLAYER_ID.isin(picked)].set_index("PLAYER_ID")
missing = [opts[p] for p in picked if p not in rows.index]
if missing:
    st.warning(f"No {season} shots for: {', '.join(missing)}")
picked = [p for p in picked if p in rows.index]
if not picked:
    st.stop()
colors = {p: SERIES[i] for i, p in enumerate(picked)}  # color follows the player's slot in the selection

# ---- side-by-side numbers (colored relative to league) ----------------------------------------------
lg_all = lg[(lg.season == season) & (lg.zone == "All")].iloc[0]
lgr = ps[ps.season == season].iloc[0]
pool = pools(ps, sel)[season]
metrics = {  # label: (value fn, league value, format)
    "Shots": (lambda r: r.fga, None, "{:,.0f}"),
    "Shot making (pts/100 vs expected)": (lambda r: 100 * r.making, 0.0, "{:+.1f}"),
    "Points above expected (total)": (lambda r: r.pae, 0.0, "{:+.2f}"),
    "Points above expected (per game)": (lambda r: r.pae_pg, 0.0, "{:+.2f}"),
    "Shot quality (pts/100 vs league)": (lambda r: 100 * r.shot_quality, 0.0, "{:+.1f}"),
    "Tracking adjustment (pts/100, + = tougher)": (lambda r: 100 * r.adj, 0.0, "{:+.1f}"),
    "Points per 100 shots": (lambda r: 100 * r.pps, 100 * lg_all.pps, "{:.1f}"),
    "Points per 100 attempts (with FTs)": (lambda r: 100 * r.total_pps, 100 * lgr.league_total_pps, "{:.1f}"),
    "Shooting-foul rate": (lambda r: 100 * r.sft_rate, 100 * lgr.league_sft_rate, "{:.1f}%"),
}
if not sel:
    metrics.pop("Tracking adjustment (pts/100, + = tougher)")
vals = pd.DataFrame({rows.loc[p].PLAYER_NAME: {k: f(rows.loc[p]) for k, (f, _, _) in metrics.items()} for p in picked})
vals["League"] = [lv for _, lv, _ in metrics.values()]
spread = {k: np.nanpercentile(np.abs(np.array([f(r) for r in pool.itertuples()]) - (lv or 0)), 90) if lv is not None else None
          for k, (f, lv, _) in metrics.items()}


def color_row(r):
    lv, sc = metrics[r.name][1], spread[r.name]
    if lv is None:
        return [""] * len(r)
    sgn = -1 if r.name.startswith("Tracking") else 1  # tougher shots read like low shot quality (blue)
    return [f"background-color: {tint(sgn * (v - lv) / sc)}" if c != "League" else "" for c, v in r.items()]


def fmt_row(r):
    f, lv = metrics[r.name][2], metrics[r.name][1]
    out = []
    for c, v in r.items():
        if pd.isna(v):
            out.append("")
        else:
            out.append(f.format(v))
    return out


disp = vals.copy().astype(object)
for k in disp.index:
    disp.loc[k] = fmt_row(vals.loc[k])
st.dataframe(disp.style.apply(lambda r: color_row(vals.loc[r.name]), axis=1), width="stretch")
st.caption("Red = better than league, blue = worse; deeper color = further from average. "
           f"Expected points from {label(sel)}.")

# ---- zone skill and season trend ------------------------------------------------------------------
a, b = st.columns(2)
with a:
    st.markdown("**Shot making by zone** · pts/100 vs expected, 80% intervals")
    z = psz[(psz.season == season) & psz.PLAYER_ID.isin(picked)]
    series = [(rows.loc[p].PLAYER_NAME, z[z.PLAYER_ID == p], colors[p]) for p in picked]
    show(interval_chart(ZONES, "zone", series, height=380))
with b:
    st.markdown("**Season by season** · shot making, 80% intervals")
    t = ps[(ps.season != "All") & ps.PLAYER_ID.isin(picked)]
    ss = sorted(t.season.unique())
    series = [(rows.loc[p].PLAYER_NAME, t[t.PLAYER_ID == p], colors[p]) for p in picked]
    show(interval_chart(ss, "season", series, height=380))
st.caption("Hover a dot for the raw number and sample size. Intervals that overlap heavily mean the data "
           "can't reliably separate the players in that zone.")
