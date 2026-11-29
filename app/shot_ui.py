"""Shot chart section shared by the Player and Team pages (controls + interactive court)."""
import streamlit as st

import chart
from common import HAS_CONTEXT
from courtchart import courtchart

SHOT_TYPES = ["All shots", "Catch and shoot", "Pull-up", "Under 10 ft", "Other 10 ft+"]


@st.fragment
def shot_chart_section(s, key_prefix, chart_id, owner="his", rate_lim=0.25, sign=1, adj_text=""):
    """s: shots with x, y, made, xfg, value. key_prefix: stable per page so chart options persist while
    switching players/teams. chart_id: changes with the player/team/season so a stale selection is cleared.
    owner: possessive used in tooltips ("his", "the team's", "opponents'"). rate_lim: color scale for points
    per shot (teams vary far less than players). sign=-1 on defense, so allowing less shows red.
    adj_text: what the expected values account for (from the page's adjustment toggles), for the caption."""
    left, right = st.columns([3.2, 1], gap="medium")
    with right:
        shot_type = "All shots"
        if HAS_CONTEXT:
            shot_type = st.selectbox("Shot type", SHOT_TYPES, key=f"{key_prefix}-stype",
                                     help="Estimated from the play-by-play shot description and situation, matched "
                                          "to each player's official tracking totals. Catch and shoot and pull-up "
                                          "are jumpers from 10 ft+.")
        color_by = st.radio("Color by", ["Points per shot", "Total points"], horizontal=True, key=f"{key_prefix}-cb",
                            help="Points per shot: points scored minus what a league-average shooter would score on "
                                 "the same shots, per shot. Total points: the same, added up over all the shots there.")
        scheme_label = st.radio("Zones", ["Hex grid", "Basic zones", "Detailed zones", "Custom zones"],
                                key=f"{key_prefix}-zones",
                                help="Hex grid: bins sized by shot volume. Basic: rim, paint, mid-range, left and "
                                     "right corner 3, above-break 3. Detailed: 13 zones built on court markings "
                                     "(lane lines extended, corner line, arc, 28 ft).")
        scheme = {"Hex grid": "hex", "Basic zones": "basic", "Detailed zones": "detailed",
                  "Custom zones": "custom"}[scheme_label]
        kw, width_ft, min_n = {}, None, None
        if scheme == "hex":
            width_ft = st.select_slider("Hex size (ft)", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], value=3.0,
                                        key=f"{key_prefix}-hex")
        else:
            if scheme == "custom":
                breaks = st.multiselect("Distance breaks (ft)", [3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22],
                                        default=[4, 10, 16], key=f"{key_prefix}-breaks")
                n_dirs = st.radio("Directions", [1, 3, 5], index=1, horizontal=True, key=f"{key_prefix}-dirs",
                                  help="1 = no split, 3 = left/center/right, 5 = baselines, wings, center")
                split = st.checkbox("Split threes into corners and above the break", value=True,
                                    key=f"{key_prefix}-split")
                kw = dict(breaks=tuple(sorted(breaks)), n_dirs=n_dirs, split_threes=split)
            min_n = st.number_input("Minimum shots to color a zone", 1, 500, 10, step=5, key=f"{key_prefix}-min")

    cb = "total" if color_by == "Total points" else "rate"
    if shot_type != "All shots":
        s = s[s.shot_type == shot_type]
        if s.empty:
            with left:
                st.info(f"No {shot_type.lower()} shots here.")
            return
    key = (f"court-{chart_id}-{scheme}-{width_ft}-{min_n}-{cb}-{sign}-{shot_type}-"
           f"{hash(tuple(sorted(kw.items())))}")
    if scheme == "hex":
        regions, shots_js, legend = chart.hex_payload(s, width_ft, color_by=cb, owner=owner, rate_lim=rate_lim,
                                                      sign=sign)
        mode = "hex"
    else:
        regions, shots_js, legend = chart.zone_payload(s, scheme, min_n=min_n, kw=kw, color_by=cb, owner=owner,
                                                       rate_lim=rate_lim, sign=sign)
        mode = "zones"
    with left:
        courtchart(regions=regions, court=chart.court_paths(), shots=shots_js, mode=mode, legend=legend,
                   owner=owner, key=key)
    with right:
        st.caption("Points = points scored minus what a league-average shooter would score on the same shots"
                   + (f" (expected from {adj_text}). " if adj_text else ". ")
                   + (f"Showing {len(s):,} {shot_type.lower()} shots. " if shot_type != "All shots" else "")
                   + ("Color shows total points. " if cb == "total" else "Color shows points per shot. ")
                   + ("Hexes are sized by shot volume; the busiest 5% are full size." if mode == "hex" else
                      f"Uncolored zones have fewer than {min_n} shots."))
