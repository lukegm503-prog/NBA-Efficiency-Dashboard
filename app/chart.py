"""Builds the shot-chart payload for the courtchart component.

Numbers: points per shot and total points, each actual vs expected (expected = what a
league-average shooter would score on the same shots). Color = the difference, per shot or total.

Coordinates: shots are in feet with the hoop at (0, 0); the component draws in SVG space
(viewBox 0 0 50.6 38) where X = x + 25.3 and Y = 33 - y.
"""
import numpy as np
import pandas as pd
import streamlit as st

import zones
from common import hotcold

LIM = 0.25               # color scale limit, points per shot vs expected
X0, Y0 = 25.3, 33.0


def to_svg(x, y):
    return np.asarray(x) + X0, Y0 - np.asarray(y)


def ring_path(coords):
    X, Y = to_svg(*np.asarray(coords).T)
    return "M" + "L".join(f"{a:.3f},{b:.3f}" for a, b in zip(X, Y)) + "Z"


def geom_path(g):
    parts = list(g.geoms) if hasattr(g, "geoms") else [g]
    out = []
    for p in parts:
        if p.geom_type != "Polygon":
            continue
        out.append(ring_path(p.exterior.coords))
        out += [ring_path(i.coords) for i in p.interiors]
    return " ".join(out)


# ---- court lines (exact arcs) ---------------------------------------------------------------------
@st.cache_resource
def court_paths():
    def line(xs, ys):
        X, Y = to_svg(xs, ys)
        return "M" + "L".join(f"{a:.3f},{b:.3f}" for a, b in zip(X, Y))

    def arc(cx, cy, r, a0, a1, n=400):
        t = np.radians(np.linspace(a0, a1, n))
        return line(cx + r * np.cos(t), cy + r * np.sin(t))
    a = np.degrees(np.arcsin(9.25 / 23.75))
    return [
        line([-25, 25], [-4.75, -4.75]), line([-25, -25], [-4.75, 33]), line([25, 25], [-4.75, 33]),
        line([-8, -8, 8, 8], [-4.75, 14.25, 14.25, -4.75]),
        line([-3, 3], [-0.75, -0.75]), arc(0, 0, 0.75, 0, 360, 120),
        line([-22, -22], [-4.75, 9.25]), line([22, 22], [-4.75, 9.25]),
        arc(0, 0, 23.75, a, 180 - a), arc(0, 0, 4, 0, 180), arc(0, 14.25, 6, 0, 180),
    ]


# ---- metric -------------------------------------------------------------------------------------
def summarize(df):
    """n, FG%, expected FG%, points/100 vs expected and its standard error."""
    n = len(df)
    if not n:
        return None
    p, v = df.xfg.to_numpy(float), df.value.to_numpy(float)
    pts, xpts = (df.made * df.value).sum(), (p * v).sum()
    return dict(n=n, fg=df.made.mean(), xfg=p.mean(), pts=float(pts), xpts=float(xpts),
                pps=pts / n, xpps=xpts / n, diff=(pts - xpts) / n, tot=float(pts - xpts))


def nice_limit(values, floor=10):
    """Symmetric color limit for totals: the largest |value| rounded up to 5, at least `floor`."""
    m = max([abs(v) for v in values] + [floor])
    return float(5 * np.ceil(m / 5))


def fmt_signed(v, digits=2):
    return f"{v:+.{digits}f}" if round(v, digits) != 0 else f"{0:.{digits}f}"


def chip(v, lim=LIM, digits=2, sign=1):
    c = hotcold(sign * v / lim)
    fg = "#fff" if abs(v) / lim > 0.7 else "#0b0b0b"
    txt = f"{v:+.{digits}f}" if round(v, digits) != 0 else f"{0:.{digits}f}"
    return f'<span class="chip" style="background:{c};color:{fg}">{txt}</span>'


def hover_html(title, m, total, tot_lim, owner="his", rate_lim=LIM, sign=1):
    return (f"<b>{title}</b><br>{m['n']:,} of {owner} {total:,} shots ({100 * m['n'] / max(total, 1):.0f}%)"
            f"<br>{100 * m['fg']:.1f}% FG · {100 * m['xfg']:.1f}% expected"
            f"<br>{chip(m['diff'], rate_lim, sign=sign)} points per shot"
            f"<br>{chip(m['tot'], tot_lim, sign=sign)} total points")


def shots_payload(s, region_idx):
    X, Y = to_svg(s.x.to_numpy(), s.y.to_numpy())
    return {"x": np.round(X, 2).tolist(), "y": np.round(Y, 2).tolist(), "m": s.made.astype(int).tolist(),
            "e": np.round(s.xfg.to_numpy(), 3).tolist(), "v": s.value.astype(int).tolist(),
            "r": np.asarray(region_idx).astype(int).tolist()}


# ---- hex grid --------------------------------------------------------------------------------------
def hex_payload(s, width_ft=3.0, color_by="rate", owner="his", rate_lim=LIM, sign=1):
    r = width_ft / np.sqrt(3)
    hx, hy = zones.hex_centers(s.x.to_numpy(), s.y.to_numpy(), r)
    keys = np.array([f"{a:.2f},{b:.2f}" for a, b in zip(hx, hy)], dtype=object)
    s = s.assign(hk=keys, hx=hx, hy=hy)
    vis = s[s.hy < 32.5]
    counts = vis.hk.value_counts()
    # area ∝ shots, full size at the 95th percentile of hex counts (so the rim doesn't shrink everything else);
    # never below 60 shots, so small samples stay small
    cap = max(60.0, float(np.percentile(counts.to_numpy(), 95))) if len(counts) else 60.0
    ang = np.radians(np.arange(6) * 60 + 30)
    groups = [(k, g, summarize(g)) for k, g in vis.groupby("hk", sort=False)]
    tot_lim = nice_limit([m["tot"] for _, _, m in groups])
    key, lim = ("tot", tot_lim) if color_by == "total" else ("diff", rate_lim)
    regions, idx = [], {}
    for k, g, m in groups:
        cx, cy = g.hx.iloc[0], g.hy.iloc[0]
        scale = np.sqrt(min(m["n"] / cap, 1.0)) * 0.96
        idx[k] = len(regions)
        regions.append({
            "id": k,
            "path": ring_path(np.c_[cx + r * scale * np.cos(ang), cy + r * scale * np.sin(ang)]),
            "hit": ring_path(np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)]),
            "fill": hotcold(sign * m[key] / lim),
            "hover": hover_html(f"{width_ft:g}-ft hex", m, len(s), tot_lim, owner, rate_lim, sign),
        })
    legend = dict(lim=lim, text="total points" if color_by == "total" else "points per shot", rate_lim=rate_lim,
                  tot_lim=tot_lim, digits=0 if color_by == "total" else 2, sign=sign)
    return regions, shots_payload(s, [idx.get(k, -1) for k in keys]), legend


# ---- zones ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def zone_geometry(scheme, kw_items):
    sh = zones.shapes(scheme, **dict(kw_items))
    paths = {nm: geom_path(g.simplify(0.004)) for nm, g in sh.items()}
    anchors = {}
    for nm, g in sh.items():
        pts = []
        for ax, ay in zones.label_points(g.intersection(zones.box(-25, -4.75, 25, 32.5))):
            if np.hypot(ax, ay) < 1.8:          # keep the rim label off the hoop
                ay += 2.3
            pts.append(tuple(float(v) for v in to_svg(ax, ay)))
        anchors[nm] = pts
    return list(sh), paths, anchors


def zone_payload(s, scheme, min_n=10, kw=None, color_by="rate", owner="his", rate_lim=LIM, sign=1):
    kw_items = tuple(sorted((kw or {}).items()))
    lab = zones.assign(s.x.to_numpy(), s.y.to_numpy(), scheme, **dict(kw_items))
    s = s.assign(zone=lab)
    names, paths, anchors = zone_geometry(scheme, kw_items)
    stats = {nm: summarize(g) for nm, g in s.groupby("zone", sort=False) if nm}
    tot_lim = nice_limit([m["tot"] for m in stats.values() if m["n"] >= min_n])
    key, lim = ("tot", tot_lim) if color_by == "total" else ("diff", rate_lim)
    regions, idx = [], {}
    for nm in names:
        m = stats.get(nm)
        colored = m is not None and m["n"] >= min_n
        idx[nm] = len(regions)
        reg = {"id": nm, "path": paths[nm], "fill": hotcold(sign * m[key] / lim) if colored else "#fcfcfb",
               "hover": hover_html(nm, m, len(s), tot_lim, owner, rate_lim, sign) if m else f"<b>{nm}</b><br>No shots"}
        regions.append(reg)
        for i, (ax, ay) in enumerate(anchors.get(nm, [])):
            target = reg if i == 0 else {"id": nm, "path": "", "fill": "none", "hover": reg["hover"]}
            if m:
                target["label"] = [round(ax, 3), round(ay, 3)]
                target["label_sub"] = f"{m['n']}"
                if colored:
                    target["label_main"] = fmt_signed(m[key])
                else:
                    target["label_faint"] = True
            if i > 0:
                regions.append(target)
    text = "total points" if color_by == "total" else "points per shot"
    legend = dict(lim=lim, text=text, rate_lim=rate_lim, tot_lim=tot_lim, digits=0 if color_by == "total" else 2,
                  sign=sign)
    return regions, shots_payload(s, [idx.get(z, -1) for z in lab]), legend
