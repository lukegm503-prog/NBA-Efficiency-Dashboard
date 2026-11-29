"""Shot context section: how a player shoots by defender distance, shot type, dribbles, touch time and shot clock."""
import numpy as np
import pandas as pd
import streamlit as st

from adjust import ADJ_VARS, available, bucket_expected, label, league_bucket_shares
from common import tint

NOTES = {
    "Defender distance": "Distance to the nearest defender when the shot was released.",
    "Shot type": "Catch and shoot: 10 ft+ jumper, no dribble, held 2 seconds or less. Pull-up: 10 ft+ jumper off a "
                 "dribble. Other 10 ft+: everything else from 10 ft+ (post fades, held catches).",
    "Dribbles": "Dribbles taken before the shot.",
    "Touch time": "How long he held the ball before shooting.",
    "Shot clock": "Seconds left on the shot clock. Clock off covers end-of-quarter possessions with no shot clock.",
}
RATE_LIM = 0.25  # points per shot, same scale as the shot chart


@st.fragment
def context_section(pid, season, row, sel):
    st.markdown("#### Shot context")
    if not available():
        st.info("Run `python model/build_tables.py` (or `python model/tracking_shots.py`) from the data folder to "
                "add shot context.")
        return
    if sel:
        a = 100 * row.adj
        st.markdown(f"With the adjustments on ({', '.join(v.lower() for v in sel)}), his shots were "
                    f"**{abs(a):.1f} points per 100 {'harder' if a >= 0 else 'easier'}** than their locations alone "
                    f"suggest (league average 0), so his shot making is **{100 * row.making:+.1f}** instead of "
                    f"**{100 * (row.making - row.adj):+.1f}**.")
    else:
        st.markdown("No adjustments on: expected points come from shot location and type only. Turn on toggles at "
                    "the top of the page to account for tracking splits.")

    var = st.radio("Split by", ADJ_VARS, horizontal=True, key=f"ctx-var-{pid}")
    d = bucket_expected(pid, season, var, sel)
    if d is None or d.empty:
        st.info(f"No tracking data for {row.PLAYER_NAME} in {season}.")
        return
    d = d[d.n > 0]
    total = d.n.sum()
    shares = league_bucket_shares()
    lg = shares.loc[(season, var)] if shares is not None and (season, var) in shares.index.droplevel(2) else None
    tab = pd.DataFrame({
        "Shots": d.n.astype(int),
        "Share": 100 * d.n / total,
        "League share": 100 * lg.reindex(d.index).to_numpy() if lg is not None else np.nan,
        "FG%": 100 * d.m / d.n,
        "Expected FG%": 100 * d.xm / d.n,
        "Points per shot": d.pts / d.n,
        "Expected": d.xpts / d.n,
        "Points per shot vs expected": (d.pts - d.xpts) / d.n,
        "Total points vs expected": d.pts - d.xpts,
    })
    tab.index.name = var
    tot_lim = max(np.abs(tab["Total points vs expected"]).max(), 1.0)

    def colors(col):
        if col.name == "Points per shot vs expected":
            return [f"background-color: {tint(v / RATE_LIM)}" for v in col]
        if col.name == "Total points vs expected":
            return [f"background-color: {tint(v / tot_lim)}" for v in col]
        return [""] * len(col)

    fmt = {"Shots": "{:,}", "Share": "{:.0f}%", "League share": "{:.0f}%", "FG%": "{:.1f}", "Expected FG%": "{:.1f}",
           "Points per shot": "{:.2f}", "Expected": "{:.2f}", "Points per shot vs expected": "{:+.2f}",
           "Total points vs expected": "{:+.2f}"}
    st.dataframe(tab.style.apply(colors).format(fmt, na_rep=""), width="stretch",
                 column_config={"Expected": st.column_config.Column(
                     help="Points per shot a league-average shooter would score on his shots in this bucket, "
                          f"expected from {label(sel)}.")})
    note = ("" if var in sel else
            f" {var} isn't toggled on, so each bucket's expected value only reflects which of his shots were likely "
            f"in it; toggle it on to also account for the {var.lower()} itself.")
    st.caption(f"{NOTES[var]} {int(total):,} tracked shots. Expected = what a league-average shooter scores on these "
               f"shots ({label(sel)}).{note} Red = scored more than expected, blue = less.")
