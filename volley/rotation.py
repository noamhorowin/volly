"""Rotation tracking: who stands where on every rally, from the score sequence.

Why: from the far side of the net a player is small and his number unreadable, but the
rules of volleyball tell us where he MUST be. Given the starting line-up of a set
(lineup.json), every time our team wins the serve back (a sideout) everyone rotates one
position clockwise. So from points.csv (who served each rally) we know, for each rally:
  - each player's position 1..6 (2,3,4 = front row, 1,6,5 = back row),
  - whether a middle blocker is on court at all (in the back row the libero replaces him,
    except when it is his turn to serve from position 1),
  - who the 'קבלן' (receiving outside) and the 'אופסטר' (opposite, diagonal to the setter) are
    and whether they are front or back row.
vstats.py uses this as a prior: an event assigned to #5 while #5 is off court is rejected,
'block' is only possible in the front row, and far-side tracks standing in the zone where
#5 must be get a bonus in identification.

lineup.json example (positions 1..6 at the first serve of the set, our libero, roles):
{
  "roles": {"5": "middle", "12": "middle", "8": "setter", "16": "opposite",
            "11": "outside", "34": "outside"},
  "libero": "4",
  "sets": {"1": ["8", "11", "5", "16", "34", "12"],
           "2": ["16", "34", "12", "8", "11", "5"]}
}
(list order = player in position 1, 2, 3, 4, 5, 6)
"""
import json

FRONT = {2, 3, 4}


def rotate(order):
    """clockwise: player in 2 -> 1, 1 -> 6, 6 -> 5, 5 -> 4, 4 -> 3, 3 -> 2."""
    return order[1:] + order[:1]


def rally_positions(points, lineup):
    """points: DataFrame from points.csv. Returns list of dicts, one per rally."""
    roles = lineup.get("roles", {})
    lib = lineup.get("libero")
    rows = []
    for sn, S in points.groupby("set"):
        order = list(lineup["sets"].get(str(sn), []))
        if len(order) != 6:
            continue
        prev_server = None
        for _, r in S.iterrows():
            if prev_server == "THEM" and r.server_team == "US":
                order = rotate(order)                      # sideout -> we rotate
            pos = {num: i + 1 for i, num in enumerate(order)}
            on = {}
            for num, p in pos.items():
                if roles.get(num) == "middle" and p not in FRONT:
                    serving_now = p == 1 and r.server_team == "US"
                    on[num] = serving_now                  # libero in for him otherwise
                else:
                    on[num] = True
            rows.append(dict(set=sn, start=r.start, end=r.end, server=r.server_team,
                             pos=pos, on_court=on, libero=lib,
                             front=[n for n, p in pos.items() if p in FRONT]))
            prev_server = r.server_team
    return rows


def lookup(rows, t):
    for r in rows:
        if r["start"] - 3 <= t <= r["end"] + 3:
            return r
    return None


def player_state(rows, num, t):
    """('front'|'back'|'off'|None, position) for player `num` at time t."""
    r = lookup(rows, t)
    if r is None or num not in r["pos"]:
        return None, None
    if not r["on_court"][num]:
        return "off", r["pos"][num]
    return ("front" if r["pos"][num] in FRONT else "back"), r["pos"][num]


def load(path):
    return json.load(open(path, encoding="utf-8"))
