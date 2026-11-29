"""Free throws from play-by-play, split by how they were earned.

Each free throw is matched to the most recent foul at the same game clock:
    shooting   - from a shooting foul: a fouled miss (2 or 3 FTs) or an and-one (1 FT
                 after the same player's made shot)
    bonus      - from a non-shooting foul in the penalty
    other      - technical, flagrant, clear path (not credited to shot creation)

Per player-season output:
    sft_trips        shooting-foul trips (fouled misses + and-ones)
    fouled_misses    trips from fouled missed shots (shots that never count as FGA)
    fouled_miss_3    of those, fouled 3-point attempts
    and_ones         and-one trips
    sfta, sftm       free throws attempted / made on shooting fouls
    bonus_fta, bonus_ftm
"""
import re

import pandas as pd

_NOFN = re.compile(r"(\d) of (\d)")


def trips(pbp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gid, g in pbp.groupby("gameId", sort=False):
        g = g.sort_values("actionNumber", kind="stable")
        last_foul = (None, None, None)   # (period, clock, subType)
        last_make = (None, None, None)   # (period, clock, personId)
        for r in g.itertuples(index=False):
            key = (r.period, r.clock)
            if r.actionType == "Foul":
                last_foul = (r.period, r.clock, str(r.subType))
            elif r.actionType == "Made Shot":
                last_make = (r.period, r.clock, r.personId)
            elif r.actionType == "Free Throw":
                sub = str(r.subType)
                m = _NOFN.search(sub)
                k, n = (int(m.group(1)), int(m.group(2))) if m else (1, 1)
                if any(w in sub for w in ("Technical", "Flagrant", "Clear Path")):
                    kind = "other"
                elif last_foul[:2] == key and last_foul[2] == "Shooting":
                    kind = "shooting"
                else:
                    kind = "bonus"
                and1 = kind == "shooting" and n == 1 and last_make == (r.period, r.clock, r.personId)
                rows.append((gid, r.personId, r.teamId, kind, k, n, int("MISS" not in str(r.description)), int(and1)))
    return pd.DataFrame(rows, columns=["GAME_ID", "PLAYER_ID", "TEAM_ID", "kind", "k", "n", "made", "and1"])


def player_season(ft: pd.DataFrame) -> pd.DataFrame:
    sh = ft[ft.kind == "shooting"]
    first = sh[sh.k == 1]
    out = pd.DataFrame({
        "sft_trips": first.groupby(["season", "PLAYER_ID"]).size(),
        "fouled_misses": first[first.n >= 2].groupby(["season", "PLAYER_ID"]).size(),
        "fouled_miss_3": first[first.n == 3].groupby(["season", "PLAYER_ID"]).size(),
        "and_ones": first[first.and1 == 1].groupby(["season", "PLAYER_ID"]).size(),
        "sfta": sh.groupby(["season", "PLAYER_ID"]).size(),
        "sftm": sh.groupby(["season", "PLAYER_ID"]).made.sum(),
        "bonus_fta": ft[ft.kind == "bonus"].groupby(["season", "PLAYER_ID"]).size(),
        "bonus_ftm": ft[ft.kind == "bonus"].groupby(["season", "PLAYER_ID"]).made.sum(),
    }).fillna(0).astype(int).reset_index()
    return out
