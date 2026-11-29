"""Custom shot-chart component: SVG court with hover anywhere, click-to-combine and freehand lasso.

Plain HTML/JS, no build step. Python sends regions (exact vector paths, colors, hover text) and the
player's shots; all selection math happens in the browser, so clicking and lassoing never wait on
Python.
"""
from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component("courtchart", path=str(Path(__file__).parent / "frontend"))


def courtchart(regions, court, shots, mode, legend, owner="his", key=None):
    return _component(regions=regions, court=court, shots=shots, mode=mode, lim=legend["lim"],
                      legend=legend["text"], rate_lim=legend["rate_lim"], tot_lim=legend["tot_lim"],
                      digits=legend.get("digits", 2), sign=legend.get("sign", 1), owner=owner,
                      key=key, default=None)
