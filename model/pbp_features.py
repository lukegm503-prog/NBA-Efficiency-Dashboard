"""Pre-shot context from play-by-play, one row per field goal attempt.

Walks each game's events in order and tracks who has the ball, when the possession
started, how it started, and whether there was an offensive rebound. Everything here is
known BEFORE the shot goes up. Outcome-dependent fields (assists, and-ones) are never used.

Output columns (keyed by GAME_ID + GAME_EVENT_ID, which match ShotChartDetail):
    poss_start      how the possession began: after_make, after_ft, def_reb, steal,
                    turnover, period_start, jump_ball, other
    poss_secs       seconds since the possession began
    oreb_secs       seconds since the team's most recent offensive rebound in this
                    possession (NaN if none)
    shot_num        1 for the first shot of the possession, 2+ for second chances
    clock_proxy     approximate shot clock: starts at 24 when the possession begins (a
                    short calibrated delay after made FGs, when the game clock keeps
                    running during the inbound), resets to 14 after offensive rebounds,
                    defensive non-shooting fouls and kicked balls (when under 14)
    margin          shooter's team score minus opponent's, before the shot
    ato             1 if a timeout was called earlier in this possession
    transition      1 if the possession began on a defensive rebound/steal/turnover
                    and the shot came within 7 seconds
    putback         1 if within 3 seconds of an offensive rebound
"""
import re

import numpy as np
import pandas as pd

_CLOCK = re.compile(r"PT(\d+)M([\d.]+)S")


def _secs_left(clock: str) -> float:
    m = _CLOCK.match(str(clock))
    return int(m.group(1)) * 60 + float(m.group(2)) if m else np.nan


def _elapsed(period: int, left: float) -> float:
    if period <= 4:
        return (period - 1) * 720 + (720 - left)
    return 4 * 720 + (period - 5) * 300 + (300 - left)


MAKE_LAG = 5.0  # seconds of game clock between a made FG and the shot clock starting (calibrated to 2023-24 tracking bins)


def game_features(g: pd.DataFrame, make_lag: float = None) -> list:
    make_lag = MAKE_LAG if make_lag is None else make_lag
    g = g.sort_values("actionNumber", kind="stable")
    other = {"h": "v", "v": "h"}
    home = away = 0.0
    poss_side, poss_t, poss_type = None, 0.0, "period_start"
    oreb_t, shots_in_poss, timeout_in_poss = None, 0, False
    ref_t, ref_base = 0.0, 24.0  # shot clock = ref_base - (t - ref_t)
    last_miss_side = None
    rows = []
    steal_at = set(g.loc[g.description.astype(str).str.contains("STEAL", na=False), "actionNumber"])

    def new_poss(side, t, kind, period=1):
        nonlocal poss_side, poss_t, poss_type, oreb_t, shots_in_poss, timeout_in_poss, ref_t, ref_base
        poss_side, poss_t, poss_type = side, t, kind
        oreb_t, shots_in_poss, timeout_in_poss = None, 0, False
        # game clock keeps running after a made FG except the last 2 min of Q4/OT
        late = (period >= 4) and ((period == 4 and t >= 4 * 720 - 120) or
                                  (period > 4 and (t - 4 * 720) % 300 >= 180))
        ref_t, ref_base = t + (make_lag if kind == "after_make" and not late else 0.0), 24.0

    for r in g.itertuples(index=False):
        at, side = r.actionType, r.location if r.location in ("h", "v") else None
        t = _elapsed(int(r.period), _secs_left(r.clock))

        if at == "period":
            if r.subType == "start":
                new_poss(None, t, "period_start")
            continue
        if at == "Jump Ball":
            new_poss(side, t, "jump_ball")
            continue
        if at == "Timeout":
            timeout_in_poss = True
            continue

        if at in ("Made Shot", "Missed Shot") and side:
            if poss_side is None:
                poss_side = side
            if side != poss_side:  # lost track (rare); restart from here
                new_poss(side, t, "other")
            shots_in_poss += 1
            ps = t - poss_t
            os_ = (t - oreb_t) if oreb_t is not None else np.nan
            margin = (home - away) if side == "h" else (away - home)
            clock = ref_base - (t - ref_t) if poss_type != "other" else np.nan
            rows.append((r.actionNumber, poss_type, ps, os_, shots_in_poss,
                         clock, margin, int(timeout_in_poss)))
            if at == "Made Shot":
                new_poss(other[side], t, "after_make", int(r.period))
            else:
                last_miss_side = side

        elif at == "Rebound" and side:
            if last_miss_side is not None and side == last_miss_side:
                oreb_t = t  # offensive rebound: same possession, clock resets to 14
                poss_side = side
                ref_t, ref_base = t, 14.0
            elif side != poss_side:
                new_poss(side, t, "def_reb", int(r.period))
            last_miss_side = None

        elif at in ("Foul", "Violation") and side and poss_side and side != poss_side:
            sub = str(r.subType)
            if (at == "Foul" and sub not in ("Shooting", "Technical", "Offensive", "Double Technical")) or \
               (at == "Violation" and sub == "Kicked Ball"):
                if ref_base - (t - ref_t) < 14:
                    ref_t, ref_base = t, 14.0

        elif at == "Turnover" and side:
            new_poss(other[side], t, "steal" if r.actionNumber in steal_at else "turnover", int(r.period))

        elif at == "Free Throw" and side:
            m = re.search(r"(\d) of (\d)", str(r.subType))
            final = m and m.group(1) == m.group(2) and "Technical" not in str(r.subType)
            missed = "MISS" in str(r.description)
            if final:
                if missed:
                    last_miss_side = side
                else:
                    new_poss(other[side], t, "after_ft", int(r.period))

        # running score (set on scoring rows only)
        if pd.notna(r.scoreHome):
            home, away = float(r.scoreHome), float(r.scoreAway)

    return rows


def build(pbp: pd.DataFrame, make_lag: float = None) -> pd.DataFrame:
    out = []
    for gid, g in pbp.groupby("gameId", sort=False):
        for row in game_features(g, make_lag):
            out.append((gid,) + row)
    df = pd.DataFrame(out, columns=["GAME_ID", "GAME_EVENT_ID", "poss_start", "poss_secs", "oreb_secs",
                                    "shot_num", "clock_proxy", "margin", "ato"])
    df["transition"] = (df.poss_start.isin(["def_reb", "steal", "turnover"]) & (df.poss_secs <= 7)).astype(int)
    df["putback"] = (df.oreb_secs <= 3).fillna(False).astype(int)
    df["poss_secs"] = df.poss_secs.clip(0, 60)
    df["clock_proxy"] = df.clock_proxy.clip(-10, 24)
    return df
