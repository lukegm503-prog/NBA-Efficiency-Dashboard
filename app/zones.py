"""Court zones as exact vector shapes (feet, hoop at 0,0; negative x = left side).

Every zone is built from circles, arcs, rectangles and rays with shapely, and shots are assigned
with the same shapes, so what you see drawn is exactly what gets counted. Curves use 1,024
segments per full circle, far below a pixel at any screen size.
"""
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import Point, Polygon, box
from shapely.ops import polylabel, unary_union

THREE_R, CORNER_X, CORNER_Y = 23.75, 22.0, 9.25
RIM_R, PAINT_X, PAINT_Y = 4.0, 8.0, 14.25
DEEP_R = 28.0
COURT = box(-25, -5, 25, 47.25)          # assignment area (half court plus a little behind the baseline)
QS = 256                                  # quarter-circle segments


def disk(r):
    return Point(0, 0).buffer(r, quad_segs=QS)


def wedge(a0, a1, R=80):
    """Angular sector from the hoop, angles in degrees from straight ahead (negative = left)."""
    a = np.radians(np.linspace(a0, a1, max(8, int(abs(a1 - a0) * 4))))
    return Polygon([(0, 0)] + list(zip(R * np.sin(a), R * np.cos(a))))


def side(sign):
    return box(-80, -80, 0, 80) if sign < 0 else box(0, -80, 80, 80)


LANE = box(-PAINT_X, -80, PAINT_X, 80)
BELOW_CORNER = box(-80, -80, 80, CORNER_Y)

DIRECTIONS = {
    1: [("", -180, 180)],
    3: [("Left", -180, -30), ("Center", -30, 30), ("Right", 30, 180)],
    5: [("Left baseline", -180, -67.5), ("Left wing", -67.5, -22.5), ("Center", -22.5, 22.5),
        ("Right wing", 22.5, 67.5), ("Right baseline", 67.5, 180)],
}


@lru_cache(maxsize=None)
def _base():
    rim = disk(RIM_R).intersection(COURT)
    paint = box(-PAINT_X, -5, PAINT_X, PAINT_Y).difference(rim)
    corner_l = box(-25, -5, -CORNER_X, CORNER_Y)
    corner_r = box(CORNER_X, -5, 25, CORNER_Y)
    arc = COURT.difference(disk(THREE_R)).difference(BELOW_CORNER)     # above the break
    three = unary_union([corner_l, corner_r, arc])
    two = COURT.difference(three)
    mid = two.difference(rim).difference(paint)
    return dict(rim=rim, paint=paint, corner_l=corner_l, corner_r=corner_r, arc=arc, two=two, mid=mid)


def _named(d):
    return {k: v for k, v in d.items() if not v.is_empty and v.area > 1e-6}


@lru_cache(maxsize=None)
def shapes(scheme, breaks=(), n_dirs=3, split_threes=True):
    b = _base()
    if scheme == "basic":
        return _named({"Rim": b["rim"], "Paint": b["paint"], "Mid-range": b["mid"],
                       "Left corner 3": b["corner_l"], "Right corner 3": b["corner_r"], "Above-break 3": b["arc"]})
    if scheme == "detailed":
        deep = b["arc"].difference(disk(DEEP_R))
        ab = b["arc"].intersection(disk(DEEP_R))
        base_mid = b["mid"].intersection(BELOW_CORNER)
        top_mid = b["mid"].intersection(LANE).difference(BELOW_CORNER)
        wing_mid = b["mid"].difference(BELOW_CORNER).difference(LANE)
        return _named({
            "Rim": b["rim"], "Paint": b["paint"],
            "Left baseline mid": base_mid.intersection(side(-1)), "Right baseline mid": base_mid.intersection(side(1)),
            "Left wing mid": wing_mid.intersection(side(-1)), "Right wing mid": wing_mid.intersection(side(1)),
            "Top of key mid": top_mid,
            "Left corner 3": b["corner_l"], "Right corner 3": b["corner_r"],
            "Left wing 3": ab.difference(LANE).intersection(side(-1)), "Right wing 3": ab.difference(LANE).intersection(side(1)),
            "Top 3": ab.intersection(LANE), "Deep 3": deep,
        })
    # custom: distance bands inside the arc x directions; threes as corners + above-break directions
    edges = sorted(x for x in breaks if 0 < x < THREE_R)
    out, lo = {}, 0
    for i, e in enumerate(edges + [None]):
        ring = b["two"] if e is None else b["two"].intersection(disk(e))
        if lo:
            ring = ring.difference(disk(lo))
        name = f"{lo:g}-{e:g} ft" if e is not None else f"{lo:g} ft-3PT"
        if i == 0 or n_dirs == 1:
            out[name] = ring
        else:
            for lab, a0, a1 in DIRECTIONS[n_dirs]:
                out[f"{name} · {lab}"] = ring.intersection(wedge(a0, a1))
        lo = e if e is not None else lo
    if split_threes:
        out["Left corner 3"], out["Right corner 3"] = b["corner_l"], b["corner_r"]
        for lab, a0, a1 in DIRECTIONS[n_dirs]:
            out[f"Above-break 3 · {lab}" if lab else "Above-break 3"] = b["arc"].intersection(wedge(a0, a1))
    else:
        out["3PT"] = unary_union([b["corner_l"], b["corner_r"], b["arc"]])
    return _named(out)


def assign(x, y, scheme, **kw):
    """Zone name for each point, using the exact shapes (boundary points go to the first zone listed)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sh = shapes(scheme, **{k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in kw.items()})
    out = np.full(len(x), "", dtype=object)
    for name, g in sh.items():
        shapely.prepare(g)
        hit = (out == "") & shapely.intersects_xy(g, x, y)
        out[hit] = name
    return out


def label_points(geom, min_share=0.15):
    """A well-inside point for each sizeable piece of a zone (pole of inaccessibility)."""
    parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    total = sum(p.area for p in parts)
    pts = []
    for p in parts:
        if p.geom_type != "Polygon" or p.area < min_share * total:
            continue
        q = polylabel(p, tolerance=0.05)
        pts.append((q.x, q.y))
    return pts


# ---- hexagonal bins ------------------------------------------------------------------------------
def hex_centers(x, y, r):
    """Nearest pointy-top hex center (circumradius r) for each point."""
    w = np.sqrt(3) * r
    q = (x * np.sqrt(3) / 3 - y / 3) / r
    rr = (y * 2 / 3) / r
    cx, cz = q, rr
    cy = -cx - cz
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fx = (dx > dy) & (dx > dz)
    fz = ~fx & ~(dy > dz)
    rx = np.where(fx, -ry - rz, rx)
    rz = np.where(fz, -rx - ry, rz)
    hx = w * (rx + rz / 2)
    hy = 1.5 * r * rz
    return np.round(hx, 2) + 0.0, np.round(hy, 2) + 0.0     # + 0.0 turns -0.0 into 0.0
