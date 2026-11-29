"""Shared data loading, colors and formatting for the shot efficiency app."""
import json
import os
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent


def _default_tables():
    """../tables when you've built everything locally; otherwise the published copy in ../app_data
    (what the hosted demo reads)."""
    full = ROOT / "tables"
    return full if (full / "player_season.parquet").exists() else ROOT / "app_data"


TABLES = Path(os.environ.get("NBA_TABLES", _default_tables()))
ZONES = ["Rim", "Paint", "Mid-range", "Corner 3", "Above-break 3"]

# ---- palette: hot (red) = better than league/expected, cold (blue) = worse ---------------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
HOT, COLD, MID = "#e34948", "#2a78d6", "#f0efec"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
HOTCOLD = [[0.0, COLD], [0.25, "#86b6ef"], [0.5, MID], [0.75, "#ee8f8e"], [1.0, HOT]]


def _hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


_STOPS = [(p, _hex2rgb(c)) for p, c in HOTCOLD]


def hotcold(v):
    """Map v in [-1, 1] (cold..hot) to a hex color on the diverging scale."""
    t = (np.clip(v, -1, 1) + 1) / 2
    for (p0, c0), (p1, c1) in zip(_STOPS[:-1], _STOPS[1:]):
        if t <= p1:
            c = c0 + (c1 - c0) * (t - p0) / (p1 - p0)
            return "#%02x%02x%02x" % tuple(np.round(c).astype(int))
    return HOT


def tint(v, strength=0.55):
    """Light background tint for a card or table cell: v in [-1, 1]."""
    c = _hex2rgb(hotcold(v))
    a = strength * min(1.0, abs(float(v)))
    return f"rgba({int(c[0])},{int(c[1])},{int(c[2])},{a:.2f})"


# ---- data (cache_resource: loaded once, shared, never copied per rerun) ---------------------------
@st.cache_resource(show_spinner="Loading tables...")
def load_tables():
    if not (TABLES / "player_season.parquet").exists():
        st.error(f"Can't find the tables in {TABLES}. Run `python model/build_tables.py` from the data folder first.")
        st.stop()
    ps = pd.read_parquet(TABLES / "player_season.parquet")
    psz = pd.read_parquet(TABLES / "player_season_zone.parquet")
    lg = pd.read_parquet(TABLES / "league.parquet")
    meta = json.loads((TABLES / "meta.json").read_text())
    return ps, psz, lg, meta


@st.cache_resource(show_spinner=False)
def load_tracking():
    """Player-season-variable-bucket rows from model/tracking.py (None if not built yet)."""
    path = TABLES / "tracking.parquet"
    return pd.read_parquet(path) if path.exists() else None


@st.cache_resource(show_spinner="Loading shots (first time only)...")
def _all_shots():
    """Every shot with the chart columns. Uses the compact app_shots.feather (sorted by player and season, written
    by model/tracking_shots.py) when present; otherwise builds the same columns from shots.parquet."""
    fast = TABLES / "app_shots.feather"
    if fast.exists():
        s = pd.read_feather(fast)
    else:
        s = pd.read_parquet(TABLES / "shots.parquet", columns=["PLAYER_ID", "TEAM_NAME", "OPP_TEAM_NAME", "season",
                                                               "zone", "LOC_X", "LOC_Y", "made", "xfg", "value"])
        s = s.sort_values(["PLAYER_ID", "season"], kind="stable").reset_index(drop=True)
        s["x"] = (s.LOC_X / 10).astype("float32")
        s["y"] = (s.LOC_Y / 10).astype("float32")
        s["made"] = s.made.astype("int8")
        s["value"] = s.value.astype("int8")
        s["shot_type"] = pd.Categorical([None] * len(s))
        for col in ["TEAM_NAME", "OPP_TEAM_NAME", "season", "zone"]:
            s[col] = s[col].astype("category")
        s = s.drop(columns=["LOC_X", "LOC_Y"])
    s["row"] = np.arange(len(s), dtype=np.int32)  # position, used to look up per-shot tracking estimates
    return s


CHART_COLS = ["season", "x", "y", "made", "xfg", "shot_type", "value", "row"]
HAS_CONTEXT = (TABLES / "app_shots.feather").exists()


class _Slices(dict):
    """{key: shots} built on first access, so startup doesn't split every player up front."""

    def __init__(self, frame, bounds):
        super().__init__()
        self._f, self._b = frame, bounds

    def __missing__(self, key):
        idx = self._b.get(key)
        if idx is None:
            raise KeyError(key)
        out = self._f.iloc[idx][CHART_COLS].reset_index(drop=True)
        self[key] = out
        return out

    def __contains__(self, key):
        return key in self._b


@st.cache_resource(show_spinner=False)
def shots_by_player():
    """{PLAYER_ID: that player's shots} with only the columns the chart needs (rows are contiguous)."""
    s = _all_shots()
    pid = s.PLAYER_ID.to_numpy()
    u, start, n = np.unique(pid, return_index=True, return_counts=True)
    return _Slices(s, {int(p): slice(a, a + k) for p, a, k in zip(u, start, n)})


@st.cache_resource(show_spinner=False)
def shots_by_team(side):
    """{team: shots} for its own shots (Offense) or its opponents' shots against it (Defense)."""
    s = _all_shots()
    key = "TEAM_NAME" if side == "Offense" else "OPP_TEAM_NAME"
    return _Slices(s, {t: idx for t, idx in s.groupby(key, observed=True).indices.items()})


@st.cache_resource(show_spinner=False)
def load_teams():
    path = TABLES / "team_season.parquet"
    if not path.exists():
        st.error("No team table yet. Rebuild with `python model/build_tables.py --reuse` from the data folder.")
        st.stop()
    return pd.read_parquet(path)


def seasons(ps):
    real = sorted(s for s in ps.season.unique() if s != "All")
    return real[::-1] + ["All"]


@st.cache_resource
def player_options(_ps, min_fga=50):
    d = _ps[(_ps.season == "All") & (_ps.fga >= min_fga)].sort_values("PLAYER_NAME")
    return dict(zip(d.PLAYER_ID.astype(int), d.PLAYER_NAME))


def default_player(ps):
    latest = seasons(ps)[0]
    d = ps[ps.season == latest]
    return int(d.loc[d.fga.idxmax(), "PLAYER_ID"])


def qualifier(season):
    return 600 if season == "All" else 300


@st.cache_resource(max_entries=40)
def pools(_ps, key=()):
    """Qualified players per season (card color scales). key: the adjustments applied to _ps."""
    return {s: _ps[(_ps.season == s) & (_ps.fga >= qualifier(s))] for s in _ps.season.unique()}


def percentile(pool, col, value):
    v = pool[col].to_numpy()
    return 100 * ((v < value).mean() + 0.5 * (v == value).mean())


def ordinal(p):
    p = int(round(p))
    p = min(max(p, 1), 99)
    suf = "th" if 10 <= p % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(p % 10, "th")
    return f"{p}{suf}"


# ---- metric cards ---------------------------------------------------------------------------------
CARD_CSS = """
<style>
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:2px 0 4px}
.card{border:1px solid rgba(11,11,11,.08);border-radius:10px;padding:10px 14px 9px;background:#fcfcfb}
.card .lab{font-size:.82rem;color:#52514e;margin-bottom:2px;display:flex;justify-content:space-between;gap:6px}
.card .lab span{color:#898781;cursor:help}
.card .val{font-size:1.65rem;font-weight:600;color:#0b0b0b;line-height:1.15;font-variant-numeric:tabular-nums}
.card .sub{font-size:.78rem;color:#52514e;margin-top:3px}
</style>"""


def cards_html(items):
    """items: list of dicts(label, value, sub, heat in [-1,1] or None, tip)."""
    out = [CARD_CSS, '<div class="cards">']
    for it in items:
        bg = tint(it["heat"]) if it.get("heat") is not None else "#fcfcfb"
        tip = f'<span title="{escape(it["tip"])}">&#9432;</span>' if it.get("tip") else ""
        out.append(f'<div class="card" style="background:{bg}"><div class="lab">{escape(it["label"])}{tip}</div>'
                   f'<div class="val">{escape(it["value"])}</div><div class="sub">{escape(it["sub"])}</div></div>')
    out.append("</div>")
    return "".join(out)


def pct_heat(p):
    """Percentile 0-100 -> heat -1..1 (50th = neutral)."""
    return (p - 50) / 50


# ---- table coloring --------------------------------------------------------------------------------
def heat_styler(df, centers, fmt, invert=()):
    """Pandas Styler: background tint per column, centered on `centers[col]` and scaled by the
    column's 90th-percentile absolute deviation (positive = hot/red)."""
    def col_style(s):
        c = centers[s.name]
        dev = (s - c) * (-1 if s.name in invert else 1)
        scale = np.nanpercentile(np.abs(dev), 90) or 1
        return [f"background-color: {tint(v / scale)}" if pd.notna(v) else "" for v in dev]

    return df.style.apply(col_style, subset=list(centers)).format(fmt, na_rep="")


# ---- court ----------------------------------------------------------------------------------------
def _arc(cx, cy, r, a0, a1, n=60):
    t = np.linspace(np.radians(a0), np.radians(a1), n)
    return cx + r * np.cos(t), cy + r * np.sin(t)


def _path(xs, ys):
    return "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))


@st.cache_resource
def court_shapes(color="#b5b3ab", width=1.2):
    """Court lines in feet (hoop at 0,0)."""
    line = dict(color=color, width=width)
    shapes = [
        dict(type="rect", x0=-25, y0=-4.75, x1=25, y1=42.25, line=line),
        dict(type="rect", x0=-8, y0=-4.75, x1=8, y1=14.25, line=line),
        dict(type="line", x0=-3, y0=-0.75, x1=3, y1=-0.75, line=line),
        dict(type="circle", x0=-0.75, y0=-0.75, x1=0.75, y1=0.75, line=line),
        dict(type="line", x0=-22, y0=-4.75, x1=-22, y1=9.25, line=line),
        dict(type="line", x0=22, y0=-4.75, x1=22, y1=9.25, line=line),
    ]
    a = np.degrees(np.arcsin(9.25 / 23.75))
    for xs, ys in [_arc(0, 0, 23.75, a, 180 - a), _arc(0, 0, 4, 0, 180), _arc(0, 14.25, 6, 0, 180)]:
        shapes.append(dict(type="path", path=_path(xs, ys), line=line))
    return shapes


def base_figure(height=560):
    fig = go.Figure()
    fig.update_layout(
        height=height, margin=dict(l=4, r=4, t=4, b=4), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK2, size=12), showlegend=False, dragmode="select",
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(family=FONT, color=INK)),
    )
    fig.update_xaxes(range=[-25.3, 25.3], visible=False, fixedrange=True)
    fig.update_yaxes(range=[-5, 33], visible=False, scaleanchor="x", scaleratio=1, fixedrange=True)
    return fig


def colorbar_trace(lim, title):
    return go.Scatter(x=[None], y=[None], mode="markers", hoverinfo="skip",
                      marker=dict(colorscale=HOTCOLD, cmin=-lim, cmax=lim, color=[0], showscale=True,
                                  colorbar=dict(title=dict(text=title, font=dict(size=11, color=MUTED)),
                                                thickness=10, len=0.55, y=0.5, tickfont=dict(color=MUTED),
                                                ticksuffix="", outlinewidth=0)))


# ---- shared help text --------------------------------------------------------------------------------
MAKING_HELP = ("Points per 100 shots above what a league-average shooter would score on the same shots, "
               "after shrinking small samples toward the player's career level.")
QUALITY_HELP = ("Expected points per 100 shots minus the league average. Positive means easier shots "
                "(rim attempts, transition); negative means a harder shot diet.")
TOTAL_HELP = ("All points per 100 shot attempts, counting free throws from shooting fouls and treating fouled "
              "misses as attempts (the box score doesn't).")


# ---- legacy chart helpers (Compare page) ---------------------------------------------------------------
def style(fig, height=360, legend=True):
    fig.update_layout(height=height, margin=dict(l=8, r=12, t=8, b=8, pad=4), paper_bgcolor=SURFACE,
                      plot_bgcolor=SURFACE, font=dict(family=FONT, color=INK2, size=13), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(family=FONT, color=INK)))
    for ax in (fig.update_xaxes, fig.update_yaxes):
        ax(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS, tickfont=dict(color=MUTED), automargin=True,
           title_standoff=8)
    return fig


def show(fig, **kw):
    return st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False}, **kw)


def interval_chart(rows, cat_col, series, height=300, xtitle="Points per 100 shots vs expected"):
    fig = go.Figure()
    cats = list(rows)
    offsets = np.linspace(-0.18, 0.18, len(series)) if len(series) > 1 else [0.0]
    for (label, df, color), off in zip(series, offsets):
        d = df.set_index(cat_col).reindex(cats)
        fig.add_trace(go.Scatter(
            x=100 * d.making, y=np.arange(len(cats)) + off, mode="markers", name=label,
            marker=dict(size=10, color=color, line=dict(color=SURFACE, width=2)),
            error_x=dict(type="data", symmetric=False, array=100 * (d.making_hi - d.making),
                         arrayminus=100 * (d.making - d.making_lo), color=color, thickness=2, width=0),
            customdata=np.stack([100 * d.making_lo, 100 * d.making_hi, d.fga], axis=1), text=cats,
            hovertemplate=(f"<b>{label}</b> · %{{text}}<br>%{{x:+.1f}} (80%: %{{customdata[0]:+.1f}} to "
                           "%{customdata[1]:+.1f}) on %{customdata[2]:,.0f} shots<extra></extra>")))
    fig.add_vline(x=0, line=dict(color=AXIS, width=1.5))
    fig.update_yaxes(tickvals=list(range(len(cats))), ticktext=cats, autorange="reversed", showgrid=False,
                     zeroline=False)
    fig.update_xaxes(title=dict(text=xtitle, font=dict(color=MUTED, size=12)))
    return style(fig, height=height)
