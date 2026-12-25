"""auto_stats.py - from the players around every action to a player's statistics. No person in the loop.

    python auto_stats.py --player 5 --roster 3,4,5,7,8,10,11,13,16,28,34

What it decides, in this order (the reasons are in docs/ARCHITECTURE.md, "Statistics without a person"):
  serving order   learned from the shirt numbers seen at our serves; it gives the front row of every rally
  who jumped      three front-row players compete for the jumps at the net: number, place along the net, elimination
  attack / block  what the action model saw on the near side, checked with both arms; far side: mirrored
  decoy           another hitter of ours hits right after him, somewhere else along the net
  result          somebody at the net again later in the rally = "play", otherwise the winner of the rally
Output: data/stats_auto.csv (all our players) and data/stats_auto.html (Hebrew report of the whole team), stats_auto_<player>.html (one player).
"""
import argparse, csv, glob, json, os, pickle, subprocess
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROSTER = [3, 4, 5, 7, 8, 10, 11, 13, 16, 28, 34]
TAPE_Y = 411                       # top of the net in the 1080p picture; "net_tape_y" in calib.json overrides it


# ---------------------------------------------------------------- people through the window
def tracks(people, max_step=.75, roster=None):
    """follow people from frame to frame (nearest body, similar size, no conflict between clearly read numbers).
    -> list of lists of people."""
    from scipy.optimize import linear_sum_assignment
    ro = roster or ROSTER

    def read(p):
        if "rd" not in p:
            q = None if p["num"] is None else np.asarray(p["num"], float)
            r = None if q is None else q[ro] / (q[ro].sum() + .25 * max(0, 1 - q[0] - q[ro].sum()) + q[0] + 1e-6)
            p["rd"] = (ro[int(r.argmax())], float(r.max())) if r is not None and r.max() > .75 else None
        return p["rd"]
    out = []; votes = []
    for k in sorted({p["k"] for p in people}):
        cur = one_each([p for p in people if p["k"] == k]); live = [i for i, t in enumerate(out) if k - t[-1]["k"] <= 3]; used = set()
        if live and cur:
            C = np.full((len(live), len(cur)), 9.)
            for a, i in enumerate(live):
                t = out[i][-1]; ab = t["box"]; ha = ab[3] - ab[1]; dt = k - t["k"]
                top = max(votes[i], key=votes[i].get) if votes[i] else None
                for j, p in enumerate(cur):
                    b = p["box"]; hb = b[3] - b[1]; d = np.hypot((ab[0] + ab[2] - b[0] - b[2]) / 2, body_y(t) - body_y(p)) / max(ha, hb)
                    if d >= max_step * (.55 + .45 * dt) or abs(t["col"][0] - p["col"][0]) >= .6:
                        continue
                    c = d + .3 * abs(np.log(ha / hb)); r = read(p)
                    if r and top is not None:
                        if r[0] != top and votes[i][top] > .9:
                            continue                                  # another shirt number: not the same person
                        c -= .25 * (r[0] == top)
                    C[a, j] = c
            for a, j in zip(*linear_sum_assignment(C)):
                if C[a, j] < 9:
                    i = live[a]; out[i].append(cur[j]); used.add(j); r = read(cur[j])
                    if r:
                        votes[i][r[0]] = votes[i].get(r[0], 0) + r[1]
        for j, p in enumerate(cur):
            if j not in used:
                r = read(p); out.append([p]); votes.append({r[0]: r[1]} if r else {})
    return out


def one_each(cur):
    """the pose model often finds a player twice: the whole body and only the part between the two net tapes. The
    skeleton with more visible points stays and takes over a number that only the other one could read."""
    out = []
    for p in sorted(cur, key=lambda p: -float((p["kp"][:, 2] > .3).sum() + p["conf"])):
        for q in out:
            a, b = p["kp"], q["kp"]; j = [i for i in (0, 5, 6, 7, 8, 9, 10, 11, 12) if a[i, 2] > .3 and b[i, 2] > .3]
            size = max(8., np.linalg.norm(b[[5, 6], :2].mean(0) - b[[11, 12], :2].mean(0)))
            if len(j) >= 4 and np.median(np.linalg.norm(a[j, :2] - b[j, :2], axis=1)) < .3 * size:
                for f in ("num", "look"):
                    if q.get(f) is None and p.get(f) is not None:
                        q[f] = p[f]
                break
        else:
            out.append(p)
    return out


def body_y(p):
    k = p["kp"]; return float(k[[5, 6, 11, 12], 1].mean())


def pooled_number(tr, roster, floor=.04):
    """pool the readings of one person: each frame multiplies in, frames without a readable number count little."""
    s = np.zeros(len(roster)); best = 0.
    for p in tr:
        if p["num"] is None:
            continue
        q = np.asarray(p["num"], float); r = q[roster]; none = q[0]
        r = r / (r.sum() + .25 * max(0, 1 - none - r.sum()) + none + 1e-6)          # what is left goes to "not readable"
        s += np.log(r + floor); best = max(best, float(r.max()))
    s -= s.max(); q = np.exp(s); return q / q.sum(), best


# ---------------------------------------------------------------- the jump
def arms(tr, t0, t1):
    """highest hand between t0 and t1 and how both arms look at that moment."""
    best = None
    for p in tr:
        if not t0 <= p["t"] <= t1:
            continue
        k = p["kp"]; w = k[[9, 10]]; ok = w[:, 2] > .25
        if not ok.any():
            continue
        y = np.where(ok, w[:, 1], 9e3); hi = y.min(); sh = k[[5, 6], 1].mean(); tors = max(k[[11, 12], 1].mean() - sh, 8)
        a = dict(hi=hi, sh=sh, t=p["t"], both=w[:, 1].max() if ok.all() else 9e3, gap=abs(w[0, 1] - w[1, 1]) / tors if ok.all() else 3.,
                 dx=abs(w[0, 0] - w[1, 0]) / tors if ok.all() else 2., rise=(sh - hi) / tors, feet=p["box"][3], p=p,
                 hand=w[int(np.argmin(y)), :2], tors=tors)
        if best is None or hi < best["hi"]:
            best = a
    return best


def both_up(tr, a):
    """how level the two hands are around the top of the jump (torso lengths): a block keeps both up, a hit does not."""
    g = [abs(p["kp"][9, 1] - p["kp"][10, 1]) / a["tors"] for p in tr if abs(p["t"] - a["t"]) < .35 and (p["kp"][[9, 10], 2] > .25).all() and p["kp"][[9, 10], 1].min() < p["kp"][[5, 6], 1].mean()]
    return float(np.median(g)) if g else 9.


def ball_at_hand(ev, tr, tj, tors, span=.35):
    """smallest distance (in torso lengths) between the ball and a hand of this player around the jump."""
    d = []
    for p in tr:
        if abs(p["t"] - tj) > span:
            continue
        for b in ev["balls"]:
            if b[0] != p["k"] or b[2] < .1:
                continue
            c = np.array([(b[3] + b[5]) / 2, (b[4] + b[6]) / 2])
            for w in p["kp"][[9, 10]]:
                if w[2] > .2:
                    d.append(np.linalg.norm(w[:2] - c) / tors)
    return min(d) if d else 9.


# ---------------------------------------------------------------- decisions
def arm_row(a, ev, far):
    """votes: what the action detector saw. Far side: it saw the opponents, so their block means our attack."""
    s, b = ev["spike"], ev["block"]; v = (b - s) / (b + s + 1e-6)
    return [min(a["gap"], 3), min(a["both"], 520) - TAPE_Y, min(a["dx"], 3), a["rise"], -v if far else v]


def jumped(a, far):
    """hands over the top of the net and shoulders close to it: a jump at the net, not somebody standing with raised arms or
    a player whose arms were mixed up with those of the opponent in front of him."""
    return a is not None and a["hi"] < TAPE_Y + (24 if far else 20) and a["rise"] > .1 and a["sh"] < TAPE_Y + 48


def load(folders, view=None):
    """event files; the closer second look (<id>c.pkl) is merged into its event as extra frames. view: a match filmed from
    another place; court metres come from its own picture, everything at the net is moved into the reference picture."""
    out = []
    for folder in folders.split(","):
        F = {os.path.basename(f)[:-4]: pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(folder, "*.pkl"))}
        for k, d in F.items():
            if k.endswith("c"):
                continue
            c = F.get(k + "c")
            if c:
                t0 = d["times"][0] if d["times"] else d["event"]["t"]; step = 1 / 6
                for x in (d, c):
                    for p in x["people"]:
                        p["k"] = round((p["t"] - t0) / step, 2)
                    x["balls"] = [(round((q[1] - t0) / step, 2), *q[1:]) for q in x["balls"]]
                lo, hi = c["times"][0] - .01, c["times"][-1] + .01                      # inside the jump only the closer frames
                d["people"] = [p for p in d["people"] if not lo <= p["t"] <= hi] + c["people"]
                d["balls"] = [q for q in d["balls"] if not lo <= q[1] <= hi] + c["balls"]
            if view is not None and view.custom:
                for p, m in zip(d["people"], view.uv([p["box"] for p in d["people"]])):
                    p["uv"] = tuple(m)
                    if d["event"]["kind"] == "action":
                        p["kp"] = p["kp"].astype(float); p["kp"][:, :2] = view.at_net(p["kp"][:, :2]); p["box"] = view.box_at_net(p["box"])
                if d["event"]["kind"] == "action":
                    e = d["event"]; e["box"] = list(view.box_at_net(e["box"])); e["cx"] = (e["box"][0] + e["box"][2]) / 2
                    d["balls"] = [(*q[:3], *view.box_at_net(q[3:7])) for q in d["balls"]]
            out.append(d)
    return out


def our_people(d, roster, min_len=3):
    """our players in one event: [(number, probability, track)], every number once."""
    e = d["event"]; L = []
    for tr in tracks(d["people"]):
        if len(tr) < min_len or np.median([p["col"][0] for p in tr]) < .22:
            continue
        q, b = pooled_number(tr, roster); i = int(q.argmax()); L.append((roster[i], float(q[i]), b, tr))
    L.sort(key=lambda r: -(r[1] * min(1, r[2] * 1.3) * min(len(r[3]), 8))); out, seen = [], set()
    for n, p, b, tr in L:
        if n in seen and p * b > .3:
            n, p = 0, 0.                                       # a second body with the same number: unknown
        seen.add(n); out.append((n, p if b > .35 else p * .5, tr))
    return out


# ---------------------------------------------------------------- rotation: who serves, who is front row
def order_index(order):
    """'10,7,8/34,5,16/13,11/28' -> {10: 0, 7: 1, 8: 2, 34: 2, ...}: the serving order, substitutes after a slash."""
    return {int(n): i for i, s in enumerate(order.split(",")) for n in s.split("/")}


def court_uv(H, b):
    p = H @ np.array([(b[0] + b[2]) / 2, b[3], 1.]); return p[0] / p[2], p[1] / p[2]


def seen_at_serve(serves, events, roster, H):
    """who stood where when we served: [(serve row, number, weight, log-likelihood for p = 0..5)], p = places after the
    server in the serving order (0 serves, 1-3 are front row, 4-5 are back row), and the share of front-row sightings."""
    ev, out, front = {}, [], {}
    for d in events:
        if d["event"].get("kind") == "serve":
            ev.setdefault(round(d["event"]["t"], 1), []).append(d)
    for i, d in ((i, d) for i, r in enumerate(serves) if r["server"] == "us" for d in ev.get(round(float(r["t"]), 1), [])):              # two of them when there are two cameras
        far = d["event"]["far"]
        for tr in tracks(d["people"]):
            if len(tr) < 2 or np.median([p["col"][0] for p in tr]) < .22:
                continue
            q, b = pooled_number(tr, roster); n = roster[int(q.argmax())]
            if b < .5 or q.max() < .8:
                continue
            uv = np.array([p.get("uv") or court_uv(H, p["box"]) for p in tr]); v = uv[:, 1] if not far else 18 - uv[:, 1]        # metres from the other end line: 9 = net, 18 = own end line
            v0 = np.median(v[:max(2, len(v) // 2)]); w = min(1., b) * min(1., len(tr) / 4)
            if v.max() > 17.8 and -1.5 < np.median(uv[:, 0]) < 10.5:
                ll = [.8] + [.06] * 5
            elif v0 < 11.6:
                ll = [.15, .85, .85, .85, .15, .15]; front.setdefault(n, []).append(1)
            elif v0 > 12.6:
                ll = [.75, .25, .25, .25, .75, .75]; front.setdefault(n, []).append(0)
            else:
                continue
            out.append((i, n, w, np.log(ll)))
    return out, {n: float(np.mean(f)) for n, f in front.items() if len(f) >= 5}


def fill_places(S, cnt):
    """every place of the order belongs to somebody: of all ways to give the six places to six different players the likeliest one,
    where a player who is hardly ever seen is an unlikely regular and a place may stay empty when nobody fits at all. The others share
    the place that suits them best. S: {number: log-likelihood per place}, cnt: {number: how often seen} -> {number: place}"""
    from scipy.optimize import linear_sum_assignment
    N = [n for n in S if cnt[n] >= 2]; own = {n: int(S[n].argmax()) for n in N}
    if len(N) < 6:
        return own
    usual = np.median(sorted((cnt[n] for n in N), reverse=True)[:6]); cost = np.array([S[n].max() - S[n] + 2 * max(0., np.log(usual / cnt[n])) for n in N]); i, j = linear_sum_assignment(np.r_[cost, np.full((6, 6), 6.)])
    return {**own, **{N[a]: int(b) for a, b in zip(i, j) if a < len(N)}}


def learn_order(serves, seen, front, rounds=4):
    """the serving order of our team from the video alone: {number: place 0..5}; players who share a place replaced each
    other. Each time we win the serve back the order moves by one; every set may start at another place. All offsets
    between the sets are tried, then the places are refined with the decoded rotations. The libero never serves and
    never plays in the front row, so he is left out.
    -> ({number: place}, log-likelihood of each pair of opposite places to be the middle blockers, {number: (sightings, margin over the next best place)},
    {number: log-likelihood per place})"""
    from itertools import product
    sets = sorted({r["set"] for r in serves}); step = {}; c = {}; prev = None
    for i, r in enumerate(serves):
        if r["server"] == "us":
            s = r["set"]; c[s] = c.get(s, -1) + (not (prev == i - 1 and s in c)); step[i] = c[s]; prev = i
    libero = {n for n, f in front.items() if f < .12}; N = sorted({n for _, n, _, _ in seen} - libero)
    T = np.zeros((len(sets), len(N), 6)); cnt = {n: 0. for n in N}
    for i, n, w, ll in seen:
        if n in cnt:
            cnt[n] += w
            for d in range(6):
                T[sets.index(serves[i]["set"]), N.index(n), d] += w * ll[(d - step[i]) % 6]
    best = None
    for o in product(range(6), repeat=len(sets) - 1):
        S = sum(np.roll(T[k], x, axis=1) for k, x in enumerate((0, *o))); v = S.max(1).sum()
        if best is None or v > best[0]:
            best = (v, S)
    idx = fill_places({n: best[1][j] for j, n in enumerate(N)}, cnt)
    for _ in range(rounds):
        rot = rotations(serves, seen, idx); S = {n: np.zeros(6) for n in N}
        for i, n, w, ll in seen:
            if n in S:
                S[n] += [w * ll[(p - rot[i]) % 6] for p in range(6)]
        new = fill_places(S, cnt)
        if new == idx:
            break
        idx = new
    # the middle blockers: the two opposite places that the libero replaces in the back row, so mostly seen in front (85% against 55%)
    row = np.zeros(3)
    for n in idx:
        if n in front:
            row[idx[n] % 3] += min(cnt[n], 15) * (front[n] * np.log(.85 / .55) + (1 - front[n]) * np.log(.15 / .45))
    info = {n: (round(cnt[n], 1), round(float(np.sort(S[n])[-1] - np.sort(S[n])[-2]), 1)) for n in idx}
    return idx, row, info, S


def rally_of(serves, t):
    """index of the rally a moment belongs to."""
    return int(np.searchsorted(np.array([float(r["t"]) for r in serves]) - 5, t)) - 1


def on_floor(tr, H, near):
    """False for our substitutes and coaches: they stand in the same shirts behind the side line or the end line. Only our
    own half counts, with a metre of tolerance. True when the feet are never visible."""
    uv = [p.get("uv") or court_uv(H, p["box"]) for p in tr if (p["kp"][[15, 16], 2] > .4).any() and p["box"][3] > p["kp"][[15, 16], 1].max() - 5]
    if not uv:
        return True
    u, v = np.median(uv, 0); return -1 < u < 10 and (8 < v < 21 if near else -3 < v < 10)


def read_together(events, H):
    """per event the set of our shirt numbers that were clearly read on the floor."""
    return [{n for n in (sure_number(tr) for tr in tracks(d["people"]) if np.median([p["col"][0] for p in tr]) >= .22 and on_floor(tr, H, not d["event"]["far"])) if n} for d in events]


def place_substitutes(events, serves, idx, weak, sight, H):
    """a substitute who is seen too little at the serves: in his set he shares the place of the player who is never on
    court together with him. sight: what the serves say, {number: log-likelihood per place}. -> {set: {number: place}}"""
    from scipy.optimize import linear_sum_assignment
    R = read_together(events, H); sets = [serves[max(0, rally_of(serves, d["event"]["t"]))]["set"] for d in events]; out = {}
    for s in sorted(set(sets)):
        r = [x for x, q in zip(R, sets) if q == s]; base = [np.mean([any(idx[n] == p for n in x if n in idx) for x in r]) for p in range(6)]; found = {}
        for w in weak:
            m = [x for x in r if w in x]; v = np.zeros(6)
            for p in range(6):
                c = sum(any(idx[n] == p for n in x if n in idx) for x in m); b = min(max(base[p], .05), .95); a = .04               # .04: a misread number
                v[p] = c * np.log(a / b) + (len(m) - c) * np.log((1 - a) / (1 - b))
            if len(m) >= 4 and v.max() > 2:                                 # somebody really is missing whenever he plays
                found[w] = v + sight.get(w, np.zeros(6))
        if found:                                                           # two substitutes rarely replace the same player: best joint choice
            W = list(found); i, j = linear_sum_assignment(-np.array([found[w] for w in W])); out[s] = {W[a]: int(b) for a, b in zip(i, j)}
    return out


def on_court(events, serves, places, H, switch=3.):
    """two players who share a place are never on court together: which of them plays in each rally? Numbers read anywhere
    in the rally, and a change is rare. places: {set: {number: place}} -> per rally the set of numbers on court."""
    S = [dict() for _ in serves]
    for d in events:
        k = rally_of(serves, d["event"]["t"] + (3 if d["event"]["kind"] == "serve" else 0))
        if k < 0:
            continue
        for tr in tracks(d["people"]):
            if np.median([p["col"][0] for p in tr]) >= .22 and on_floor(tr, H, not d["event"]["far"]):
                s, c = evidence(tr, ROSTER, looks=False)
                for n in ROSTER:
                    S[k][n] = max(S[k].get(n, 0.), min(s[n], 4.))
    out = [set() for _ in serves]
    for s, idx in places.items():
        K = [k for k, r in enumerate(serves) if r["set"] == s]
        for p in range(6):
            N = [n for n in idx if idx[n] == p]
            if not N:
                continue
            L = np.array([[S[k].get(n, 0.) for n in N] for k in K]); V = L.copy(); B = np.zeros(L.shape, int)
            for i in range(1, len(K)):
                for j in range(len(N)):
                    c = V[i - 1] - switch * (np.arange(len(N)) != j); B[i, j] = int(c.argmax()); V[i, j] = L[i, j] + c.max()
            j = int(V[-1].argmax())
            for i in range(len(K) - 1, -1, -1):
                out[K[i]].add(N[j]); j = B[i, j]
    return out


def middle_places(events, idx, row):
    """the two opposite places of the middle blockers. Two clues are added up, because in a single set each one alone can point to
    the wrong pair: they are mostly seen in the front row (row, from learn_order), and two out of three times they jump in the
    middle of the net, the others one time in four."""
    v = row.copy()
    for d in events:
        e = d["event"]
        for tr in tracks(d["people"]) if e["kind"] == "action" else []:
            k = sure_number(tr); a = arms(tr, e["t"] - .55, e["t"] + .55)
            if k in idx and np.median([p["col"][0] for p in tr]) >= .22 and jumped(a, e["far"]):
                v[idx[k] % 3] += np.log(.66 / .25) if abs(a["hand"][0] - MIDDLE_X) < 150 else np.log(.34 / .75)
    k = int(v.argmax()); return k, k + 3


def order_text(idx):
    """{16: 0, 11: 1, 8: 4, 34: 4} -> '16,11,...,8/34': the form --order takes."""
    return ",".join("/".join(str(n) for n in sorted(idx) if idx[n] == p) or "?" for p in range(6))


def rotations(serves, seen, idx):
    """for every serve of ours the index of the server in the serving order. Three things are combined: a number seen
    behind the line, who stands at the net and who in the back when we serve, and the rule that the order moves by one
    exactly when we win the ball back. Returns {row number in serves: index}."""
    K = [i for i, r in enumerate(serves) if r["server"] == "us"]; L = np.zeros((len(K), 6)); at = {i: a for a, i in enumerate(K)}
    for i, n, w, ll in seen:
        if n in idx:
            L[at[i]] += [w * ll[(idx[n] - r) % 6] for r in range(6)]
    stay, move, slip = np.log(.93), np.log(.9), np.log(.02); V = np.zeros_like(L); B = np.zeros(L.shape, int)
    for a, i in enumerate(K):
        if a == 0 or serves[i]["set"] != serves[K[a - 1]]["set"]:
            V[a] = L[a] + (V[a - 1].max() if a else 0); B[a] = V[a - 1].argmax() if a else 0; continue
        run = K[a - 1] == i - 1
        for r in range(6):
            c = [V[a - 1][q] + ((stay if q == r else slip) if run else (move if (q + 1) % 6 == r else slip)) for q in range(6)]
            B[a, r] = int(np.argmax(c)); V[a, r] = L[a, r] + max(c)
    if not K:
        return {}
    r = int(V[-1].argmax()); out = {}
    for a in range(len(K) - 1, -1, -1):
        out[K[a]] = r; r = B[a, r]
    return out


def front_row(serves, rot, idx, n):
    """per rally: is player n front row? None when unknown. Between our serves the order stands still."""
    out = []; last = None; cur_set = None
    for i, r in enumerate(serves):
        if r["set"] != cur_set:
            cur_set = r["set"]; nxt = next((j for j in range(i, len(serves)) if j in rot and serves[j]["set"] == cur_set), None)
            last = None if nxt is None else rot[nxt] if nxt == i else (rot[nxt] - 1) % 6
        if i in rot:
            last = rot[i]
        out.append(None if last is None or n not in idx else (idx[n] - last) % 6 in (1, 2, 3))
    return out


# ---------------------------------------------------------------- who jumped
MIDDLE_X = 925                      # middle of the net in the picture


def evidence(tr, numbers, floor=.04, looks=True, at=None):
    """log evidence per number, not normalised across the roster: 0 = nothing known. Clear readings of the shirt add up
    frame by frame; the look (shoes, socks, build: learn_looks) counts once per jump, because its frames are alike.
    at: the moment of a jump. Bodies cross just before a block and a track may change its owner there, so readings count
    less the farther they are from the jump, and the look is taken from the jump itself."""
    s = {n: 0. for n in numbers}; c = 0
    for p in tr:
        if p["num"] is None:
            continue
        q = np.asarray(p["num"], float); r = q[ROSTER] / (q[ROSTER].sum() + .25 * max(0, 1 - q[0] - q[ROSTER].sum()) + q[0] + 1e-6); m = r.max()
        if m < .35:
            continue
        c += 1; f = 1. if at is None else np.exp(-max(0, abs(p["t"] - at) - .3) / JUMP_MEMORY)
        for n in numbers:
            s[n] += f * (np.log((q[n] / max(q[ROSTER].sum(), 1e-6)) * m + floor) - np.log(floor + .2))
    L = [p["seen"] for p in tr if p.get("seen") is not None and (at is None or abs(p["t"] - at) < .45)] if looks else []
    if L:
        m = np.mean(L, 0); w = LOOK_WEIGHT * min(1., len(L) / 4); c += len(L) >= 3
        for n in numbers:
            s[n] += w * (m[ROSTER.index(n)] - LOOK_ZERO)
    return s, c


JUMP_MEMORY = .5                               # seconds after which a reading counts about a third
LOOK_WEIGHT, LOOK_ZERO = 2.5, -1.6             # how much a look counts against a readable number; log-probability that says nothing


def learn_looks(events, folds=5):
    """teaches a classifier what every player looks like in this match from the moments his number is readable, and
    writes its opinion (log-probability per number) into every person as p["seen"]. A moment is always judged by a
    classifier that did not learn from the same event, so a wrong reading cannot confirm itself."""
    from looks import Looks
    X, y, w, g, who = [], [], [], [], []
    for e, d in enumerate(events):
        for tr in tracks(d["people"]):
            if np.median([p["col"][0] for p in tr]) < .22:
                continue
            n = sure_number(tr); f = [p for p in tr if p.get("look") is not None]
            for p in f:
                X.append(p["look"]); y.append(n or 0); w.append(len(f) ** -.5); g.append(e % folds); who.append(p)
    if not X or sum(v > 0 for v in y) < 200:
        return False
    X, y, w, g = np.array(X), np.array(y), np.array(w), np.array(g)
    few = [n for n in set(y) if n and (y == n).sum() < 40]
    for k in range(folds):
        a = np.where((g != k) & (y > 0) & ~np.isin(y, few))[0]; b = np.where(g == k)[0]; M = Looks(ROSTER).fit(X[a], y[a], w[a]); P = np.full((len(b), len(ROSTER)), .1 if few else 0.)
        for j, q in zip(M.numbers, M.proba(X[b]).T):
            P[:, ROSTER.index(int(j))] = q
        for i, q in zip(b, P):
            who[i]["seen"] = np.log(q + .01).astype(np.float32)
    return True


def sure_number(tr):
    """the number of a track when it was read clearly in most readable frames, else None."""
    s, c = evidence(tr, ROSTER, looks=False)
    if c < 2:
        return None
    o = sorted(s, key=s.get, reverse=True)
    return o[0] if s[o[0]] - s[o[1]] > 2 and s[o[0]] > 1.5 else None


def front_numbers(idx, r):
    return [n for n, i in idx.items() if (i - r) % 6 in (1, 2, 3)]


BACK_ROW, PLACE = .05, 1.                      # how often a back-row player jumps at the net (a setter's jump set); weight of the place along the net


def same_body(a, b):
    """two tracks: one body cut in two (or found twice), or two people side by side?"""
    B = {p["k"]: p["box"] for p in b}; v = []
    for p in a:
        q = B.get(p["k"])
        if q is not None:
            x = p["box"]; i = max(0, min(x[2], q[2]) - max(x[0], q[0])) * max(0, min(x[3], q[3]) - max(x[1], q[1]))
            v.append(i / ((x[2] - x[0]) * (x[3] - x[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i))
    return not v or np.mean(v) > .55


def jumpers(d, idx, r, middles, t=None, attack=False, setter=None):
    """our players in the air at the net in one event, each with a front-row number.
    Back-row players may not block, so only the three front positions compete; what the shirts don't tell is
    settled by elimination and by place (the middle blocker is the inner one). When we attack, the setter is rarely the one who
    hits, and his opposite also hits from the back row. -> [(number, score, arms, track)]"""
    from itertools import permutations
    e = d["event"]; far = e["far"]; t = t or e["t"]; J = []
    for tr in tracks(d["people"]):
        if np.median([p["col"][0] for p in tr]) < .22:
            continue
        a = arms(tr, t - .55, t + .55)
        if jumped(a, far):
            J.append((tr, a))
    # two pieces of one jump count once: the same place and time, and never two bodies in one frame
    J.sort(key=lambda x: (-len(x[0]), x[1]["hi"])); K = []
    for tr, a in J:
        x = a["hand"][0]
        if not any(abs(x - b["hand"][0]) < .8 * a["tors"] and abs(a["t"] - b["t"]) < .45 and same_body(tr, o) for o, b in K):
            K.append((tr, a))
    K = sorted(K, key=lambda x: x[1]["hi"])[:4]
    if not K:
        return []
    pos = [1, 2, 3] if r is not None else list(range(6)); num = {p: [n for n, i in idx.items() if r is None and i == p or r is not None and (i - r) % 6 == p] for p in pos}
    prior = {n: 0. if any(n in q for q in num.values()) else np.log(BACK_ROW) for n in idx}
    if attack and setter is not None:
        opp = (setter + 3) % 6; prior.update({n: prior[n] + np.log(SETTER_HITS) for n in idx if idx[n] == setter})
        if r is not None and (opp - r) % 6 not in pos:
            p = (opp - r) % 6; pos.append(p); num[p] = [n for n in idx if idx[n] == opp]; prior.update({n: np.log(BACK_HIT) for n in num[p]})
    S = np.zeros((len(K), len(pos))); N = {}
    for a, (tr, arm) in enumerate(K):
        s, c = evidence(tr, idx, at=arm["t"]); inner = abs(arm["hand"][0] - MIDDLE_X) / 160
        q = {n: s[n] + prior[n] - PLACE * (inner if idx[n] in middles else max(0, 1.2 - inner)) for n in idx}      # log posterior: number, look, row, place
        if attack and setter is not None:                                  # wing hitters have a side: the opposite hits on the right (from the back row always), the outsides on the left
            side = side_of(arm["hand"][0], not far)
            for n in q:
                if idx[n] == opp and side == "left":
                    q[n] -= 4 if r is not None and (opp - r) % 6 not in (1, 2, 3) else WRONG_SIDE
                elif idx[n] not in (*middles, setter, opp) and side == "right":
                    q[n] -= WRONG_SIDE
        z = np.logaddexp.reduce(list(q.values()))
        for b, p in enumerate(pos):
            n = max(num[p], key=lambda m: q[m]) if num[p] else None; N[a, b] = n; S[a, b] = max(-9., q[n] - z) if n is not None else -9.
    best = None
    for perm in permutations(range(len(pos)), min(len(K), len(pos))):
        for rows in ([list(range(len(perm)))] if len(K) <= len(pos) else [list(c) for c in __import__("itertools").combinations(range(len(K)), len(pos))]):
            v = sum(S[a, b] for a, b in zip(rows, perm))
            if best is None or v > best[0]:
                best = (v, list(zip(rows, perm)))
    return [(N[a, b], float(S[a, b]), K[a][1], K[a][0]) for a, b in best[1]]


# ---------------------------------------------------------------- the whole match
def side_of(x, near):
    """where along the net, from our own point of view."""
    v = (x - MIDDLE_X) / 330.
    v = v if near else -v
    return "right" if v > .33 else "left" if v < -.33 else "middle"


WEAK = .85                                      # far side: a single hesitant frame is more often a celebration than a block
WRONG_SIDE = 2.                                # log odds against a wing hitter on the other wing (first ball after a rotation, combinations)
SETTER_HITS, BACK_HIT = .1, .3                  # when we attack: how often the setter himself hits; the opposite from the back row
SURE = -.7                                     # a jump counts for a player when it is more likely his than not (log .5)


def find_setter(helped, hits, middles):
    """place of the setter in the order, from three clues that hold in every 5-1 team: he is in the air just before a team mate hits
    (helped: how often, per place), he rarely hits himself, and the man opposite him hits on the right while the other two hit on
    the left. hits: {(place, "left" / "middle" / "right"): number of attacks}. None when the clues are too few to tell."""
    HIT = dict(setter=dict(left=.012, middle=.018, right=.03), opposite=dict(left=.057, middle=.076, right=.25), outside=dict(left=.224, middle=.034, right=.022)); v = {}
    for s in range(6):
        if s in middles or (s + 3) % 6 in middles:
            continue
        role = lambda p: "setter" if p == s else "opposite" if p == (s + 3) % 6 else "outside"
        v[s] = sum(n * np.log(HIT[role(p)][side]) for (p, side), n in hits.items() if p not in middles) + sum(helped[p] * np.log(.4 if p == s else .2) for p in range(6) if p not in middles)
    o = sorted(v, key=v.get, reverse=True); return o[0] if o and (len(o) == 1 or v[o[0]] - v[o[1]] > 3) else None


def analyse(events, serves, idx, sightings, middles, H, subs=None, setter=None):
    """-> (DataFrame with every attack, decoy, block and serve of our players, place of the setter)."""
    rot = rotations(serves, sightings, idx); cur, last, cs = [], None, None
    places = {s: {**idx, **(subs or {}).get(s, {})} for s in {r["set"] for r in serves}}; court = on_court(events, serves, places, H); idx = {n: p for q in places.values() for n, p in q.items()}
    for i, r in enumerate(serves):
        if r["set"] != cs:
            cs = r["set"]; nx = next((j for j in range(i, len(serves)) if j in rot and serves[j]["set"] == cs), None)
            last = None if nx is None else rot[nx] if nx == i else (rot[nx] - 1) % 6
        last = rot.get(i, last); cur.append(last)
    E = sorted((d for d in events if d["event"]["kind"] == "action"), key=lambda d: d["event"]["t"])
    T = [d["event"] for d in E]; rows = []; helped = np.zeros(6)

    def goes_on(t, k):
        """somebody at the net again later in the same rally."""
        end = float(serves[k]["next_t"]) - 5
        return any(e["t1"] > t + 1.2 and e["t"] > t + 1.2 and e["t"] < end and e["conf"] > .4 for e in T)
    for d in E:
        e = d["event"]; k = rally_of(serves, e["t"]); far = e["far"]
        if k < 0 or far and e["n"] == 1 and e["conf"] < WEAK:
            continue
        r = cur[k]; here = {n: p for n, p in places[serves[k]["set"]].items() if n in court[k]}; ours = (e["block"] > e["spike"]) == far; J = jumpers(d, here, r, middles, attack=ours, setter=setter); new = []
        # near side: a clearly read number that is up counts even if the net rule was just missed
        for tr in tracks(d["people"]) if not far else []:
            if np.median([p["col"][0] for p in tr]) < .22:                    # their number 5 is not our number 5
                continue
            n = sure_number(tr); a = arms(tr, e["t"] - .55, e["t"] + .55)
            if n and n in here and (r is None or (idx[n] - r) % 6 in (1, 2, 3)) and not any(j[0] == n for j in J) and a and a["hi"] < TAPE_Y + 34 and a["rise"] > 0:
                J.append((n, -.1, a, tr))
        for n, s, a, tr in J:
            if n is None:
                continue
            v = arm_row(a, e, far)[4]
            if far:
                block = e["spike"] >= e["block"]
            else:
                block = v > .3 or v > 0 and a["gap"] < .9 or v > -.3 and both_up(tr, a) < .25
            new.append(dict(rally=k, t=round(a["t"], 1), number=n, kind="block" if block else "attack", x=round(float(a["hand"][0])), far=far, score=round(s, 1), hi=round(a["hi"]), gap=round(a["gap"], 2),
                            off=abs(a["p"]["box"][[0, 2]].mean() - e["cx"]) + 60 * abs(a["t"] - e["t"]),
                            sure=int(s > np.log(.8) and abs(v) > .5 and e["n"] >= 2 and evidence(tr, here, at=a["t"])[0][n] > .5)))
        # far side: the middle hitter disappears behind their block. Front row, ball in the middle, nowhere to be seen = he is the one
        if far and e["block"] > e["spike"] and 740 <= e["cx"] <= 985 and r is not None:
            for mid in middles:
                num = [n for n, i in here.items() if i == mid]; visible = False
                if (mid - r) % 6 not in (1, 2, 3) or not num:
                    continue
                for tr in tracks(d["people"]):
                    if np.median([p["col"][0] for p in tr]) < .22:
                        continue
                    s, c = evidence(tr, ROSTER); top = max(s, key=s.get)
                    if top in num and s[top] > 1 and any(-.45 < p["t"] - e["t"] < .35 for p in tr):
                        visible = True
                if not visible and not any(q["number"] in num and q["score"] >= SURE for q in new):
                    new = [q for q in new if q["number"] not in num]
                    new.append(dict(rally=k, t=round(e["t"], 1), number=num[0], kind="attack", x=round(e["cx"]), far=True, score=0., hi=0, gap=0., off=0., sure=0))
        # one ball, one hitter: the one the detection is on. A middle in the air beside him was a decoy, anybody else set the ball
        hitters = sorted((q for q in new if q["kind"] == "attack"), key=lambda q: q["off"])
        for q in hitters[1:]:
            if idx[q["number"]] in middles:
                q["kind"] = "decoy"
            else:
                helped[idx[q["number"]]] += 1; new.remove(q)
        rows += [q for q in new if q["score"] >= SURE]
    # the same player twice within a second = one jump
    rows.sort(key=lambda q: q["t"]); keep = []
    for q in rows:
        p = next((p for p in reversed(keep) if p["number"] == q["number"] and q["t"] - p["t"] < 1.1), None)
        if p is None:
            keep.append(q)
        elif q["score"] > p["score"] and (q["kind"] == p["kind"] or q["score"] > p["score"] + 1):
            keep[keep.index(p)] = q
    def followed(q):
        """another of our hitters is in the air somewhere else right after this jump."""
        sign = -1 if q["far"] else 1                                     # far side: their block tells where our next hitter is
        return any(.3 <= e["t0"] - q["t"] + .15 <= 1.45 and abs(e["cx"] - q["x"]) > 90 and sign * (e["spike"] - e["block"]) > 0 and e["far"] == q["far"] for e in T)
    if setter is None:
        hits = {}
        for q in keep:
            if q["kind"] == "attack" and followed(q):
                helped[idx[q["number"]]] += 1
            elif q["kind"] == "attack":
                p = idx[q["number"]], side_of(q["x"], not q["far"]); hits[p] = hits.get(p, 0) + 1
        found = find_setter(helped, hits, middles)
        if found is not None:
            return analyse(events, serves, idx, sightings, middles, H, subs, found)             # once more, now that the setter is known: his jump sets are not attacks
    # a middle in the air just before somebody else hits was the decoy; wing hitters do not jump without a ball
    for q in keep:
        if q["kind"] == "attack" and idx[q["number"]] in (*middles, setter) and followed(q):
            q["kind"] = "decoy"
    keep = [q for q in keep if not (q["kind"] == "decoy" and idx[q["number"]] == setter)]
    for q in keep:
        k = q["rally"]; q["won"] = serves[k]["won"]; q["result"] = "" if q["kind"] == "decoy" else "play" if goes_on(q["t"], k) else serves[k]["won"] or "?"
        q["where"] = side_of(q["x"], not q["far"]); q["with"] = ",".join(str(p["number"]) for p in keep if p is not q and p["kind"] == q["kind"] == "block" and abs(p["t"] - q["t"]) < .5)
    for i, k in rot.items():
        n = server_number(events, serves[i], [m for m, j in places[serves[i]["set"]].items() if j == k and m in court[i]]); lost = serves[i]["won"] == "them"
        t = float(serves[i]["t"]); quick = not any(e["t"] > t - 5 and e["t"] < float(serves[i]["next_t"]) - 5 and e["conf"] > .4 for e in T)
        keep.append(dict(rally=i, t=t, number=n, kind="serve", x=0, far=serves[i]["side"] == "far", sure=int(float(serves[i]["p"]) > .8), score=1., hi=0, gap=0., won=serves[i]["won"],
                         result="error?" if lost and quick else "ace?" if quick and not lost else "in", where="", **{"with": ""}))
    out = pd.DataFrame(keep).sort_values("t").reset_index(drop=True); out["set"] = [serves[k]["set"] for k in out.rally]
    out["score_us"] = [serves[k]["us"] for k in out.rally]; out["score_them"] = [serves[k]["them"] for k in out.rally]
    return out.drop(columns="off"), setter


def server_number(events, serve, candidates):
    """which of the players sharing one place in the order (8 or his substitute 34) served; 0 = nobody known there."""
    if not candidates:
        return 0
    if len(candidates) == 1:
        return candidates[0]
    s = {n: 0. for n in candidates}
    for tr in (tr for d in events if d["event"].get("kind") == "serve" and abs(d["event"]["t"] - float(serve["t"])) < .06 for tr in tracks(d["people"])):
        if np.median([p["col"][0] for p in tr]) >= .22:
            v, c = evidence(tr, candidates)
            for n in candidates:
                s[n] = max(s[n], v[n])
    return max(s, key=s.get)


def compare(A, gt_files, player):
    """automatic list against a hand-checked list: found / extra / kind / result."""
    G = []
    for f in gt_files:
        G += [dict(g, far="far" in os.path.basename(f)) for g in json.load(open(f))["events"]]
    P = A[A.number == player].to_dict("records"); used = set(); tab = []
    for g in sorted(G, key=lambda g: g["t"]):
        c = [(abs(p["t"] - g["t"]) + 2 * (p["kind"] != g["kind"]), j) for j, p in enumerate(P) if j not in used and abs(p["t"] - g["t"]) < (8 if g["kind"] == "serve" else 1.3) and (p["kind"] == "serve") == (g["kind"] == "serve")]
        j = min(c)[1] if c else None; used.add(j)
        res = {"kill": "us", "blocked": "them", "us": "us", "them": "them", "out": "error?", "net": "error?", "in": "in"}.get(g.get("result"), "play")
        tab.append(dict(t=g["t"], far=g["far"], kind=g["kind"], result=res if g["kind"] != "decoy" else "", auto_kind=P[j]["kind"] if j is not None else "-", auto_result=P[j]["result"] if j is not None else "-"))
    return pd.DataFrame(tab), [p for j, p in enumerate(P) if j not in used]


# ---------------------------------------------------------------- report
KIND = {"attack": "התקפה", "decoy": "הטעיה (קפץ, הכדור הלך לאחר)", "block": "חסימה", "serve": "הגשה"}
RESULT = {"us": "נקודה לנו", "them": "נקודה להם", "play": "הראלי נמשך", "in": "בפנים", "error?": "כנראה טעות", "ace?": "כנראה אייס", "": "", "?": "לא ידוע"}
WHERE = {"right": "ימין", "left": "שמאל", "middle": "אמצע", "": ""}


def clock(t):
    return f"{int(t) // 3600}:{int(t) // 60 % 60:02d}:{int(t) % 60:02d}"


COLS = ["התקפות", "נקודה לנו", "נקודה להם", "הטעיות", "חסימות", "חסימה - לנו", "חסימה - להם", "חסימה - נמשך", "הגשות", "כנראה טעות הגשה", "לבדוק"]


def counts(q):
    a, b, v = (q[q.kind == k] for k in ("attack", "block", "serve"))
    return [len(a), (a.result == "us").sum(), (a.result == "them").sum(), (q.kind == "decoy").sum(), len(b), (b.result == "us").sum(), (b.result == "them").sum(), (b.result == "play").sum(),
            len(v), (v.result == "error?").sum(), (q.sure == 0).sum()]


def table(A, by="set", name="מערכה"):
    """one row per set (or player) and a total."""
    return pd.DataFrame([[s, *counts(q)] for s, q in [*A.groupby(by), ("הכל", A)]], columns=[name, *COLS])


def html(A, serves, player, clips, order, notes, check=None):
    """Hebrew report: score of every set, a table, and the list of actions with a clip for each. player None = the whole team.
    check: official score and the program's own count (auto.py --game), so that the reader sees how far to trust the rest."""
    P = A if player is None else A[A.number == player]; sets = {}; title = "כל השחקנים" if player is None else f"שחקן {player}"
    for r in serves:
        sets[r["set"]] = (int(r["us"]) + (r["won"] == "us"), int(r["them"]) + (r["won"] == "them"))

    def rows(P):
        out = []
        for i, r in P.reset_index(drop=True).iterrows():
            c = f'<a href="{clips}/{i:03d}.mp4">קליפ</a>' if clips else ""
            out.append(f"<tr{'' if r.sure else ' class=u'}><td>{r.set}</td><td>{r.score_us}:{r.score_them}</td><td>{clock(r.t)}</td><td>{KIND[r.kind]}</td><td>{WHERE[r['where']]}</td><td>{r['with']}</td><td>{RESULT.get(r.result, r.result)}</td><td>{'' if r.sure else 'לבדוק'}</td><td>{c}</td></tr>")
        return '<div class="w"><table><tr><th>מערכה</th><th>תוצאה</th><th>זמן בסרטון</th><th>פעולה</th><th>איפה ברשת</th><th>יחד עם</th><th>מה קרה</th><th></th><th></th></tr>' + "".join(out) + "</table></div>"

    def who(n):
        return f"שחקן {n}" if n else "שחקן לא מזוהה"
    line = lambda S: " · ".join(f"{i + 1}: <bdi>{a}:{b}</bdi>" for i, (a, b) in enumerate(S)); head, tail = "תוצאות המערכות כפי שהתוכנה ספרה (אנחנו:הם)", ""
    if check and check["official"]:
        if len(check["official"]) != len(check["alone"]):
            tail = f"<br>באתר האיגוד: {line(check['official'])}. מספר המערכות שונה, ולכן צריך לבדוק את הדוח הזה בזהירות."
        else:
            head = "תוצאות המערכות לפי אתר האיגוד (אנחנו:הם)"; tail = "<br>מהסרטון בלבד, בלי לראות את התוצאה הרשמית, התוכנה ספרה " + ("בדיוק אותו דבר." if check["official"] == check["alone"] else f"{line(check['alone'])}. הראליים תוקנו לפי התוצאה הרשמית.")
    if player is None:
        body = f'<div class="w">{table(P, "number", "שחקן").to_html(index=False, border=0)}</div>' + "".join(f'<details><summary>{who(n)}</summary><div class="w">{table(q).to_html(index=False, border=0)}</div>{rows(q)}</details>' for n, q in P.groupby("number"))
    else:
        body = f'<div class="w">{table(P).to_html(index=False, border=0)}</div><h2>כל הפעולות</h2>' + rows(P)
    return f"""<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{title}</title>
<style>body{{font:16px/1.5 system-ui,Arial;margin:24px auto;max-width:1100px;padding:0 16px;color:#1b1f24;background:#fff}}table{{border-collapse:collapse;width:100%;margin:12px 0 28px}}
th,td{{padding:6px 8px;border-bottom:1px solid #dde;text-align:right;vertical-align:top}}th{{background:#eef2f8}}td{{font-variant-numeric:tabular-nums}}.w{{overflow-x:auto}}small{{color:#556}}.u td{{background:#fff6dd}}
summary{{cursor:pointer;font-weight:600;padding:10px 0;border-top:1px solid #dde}}</style>
<h1>{title}</h1><p>{head}: {" · ".join(f"{s}: <bdi>{a}:{b}</bdi>" for s, (a, b) in sets.items())}{tail}</p>
<p><small>סדר ההגשה שהתוכנה למדה: <bdi dir="ltr">{order}</bdi>. {notes} שורות צהובות: התוכנה לא בטוחה, כדאי לבדוק בסרטון. קבלות, חפירות ומסירות לא נספרות.</small></p>{body}</html>"""


def discover_roster(events, least=5):
    """our shirt numbers, read from the match: a number counts when it is clear over several frames in enough events."""
    n = {}
    for d in events:
        for tr in tracks(d["people"]):
            if np.median([p["col"][0] for p in tr]) < .22:
                continue
            Q = [np.asarray(p["num"], float) for p in tr if p["num"] is not None and p["num"][0] < .3]
            if len(Q) >= 3:
                m = np.mean(Q, 0); k = int(m[1:].argmax()) + 1
                if m[k] > .75:
                    n.setdefault(k, set()).add(id(d))
    return {k: len(v) for k, v in sorted(n.items()) if len(v) >= max(least, .01 * len(events))}


# ---------------------------------------------------------------- two cameras
def clocks(serves, other):
    """seconds between the clocks of two videos of one match (other minus this one): the difference that most serves of the same team agree on."""
    d = np.sort([float(b["t"]) - float(a["t"]) for a in serves for b in other if a["server"] == b["server"]]); n = np.searchsorted(d, d + 2) - np.arange(len(d)); k = int(n.argmax())
    return float(np.median(d[k:k + n[k]])), int(n[k])


def two_cameras(events, serves, second, other):
    """the same match filmed from both end lines. Every rally is taken from the camera on our side of the net, where our players are big and
    show their numbers; the serves count in both. serves, events: first video, whose clock and score are kept. second, other: the second one."""
    shift, agree = clocks(serves, other); t = np.array([float(r["t"]) for r in other]) - shift; end = np.array([float(r["next_t"]) for r in other]) - shift
    print(f"second camera: its clock is {shift:.1f} s ahead, {agree} of {len(serves)} serves agree")
    if agree < .6 * min(len(serves), len(other)):
        print("the two videos don't show the same match, or one of them was read badly: only the first one is used"); return events
    ours = [r["near"] == "us" for r in serves]; seen = [bool(((t < float(r["t"]) + 4) & (end > float(r["t"]) + 4)).any()) for r in serves]; away = [i for i in range(len(serves)) if not ours[i] and seen[i]]; T = np.array([float(r["t"]) for r in serves]); out = []
    for d in events:
        if d["event"]["kind"] == "serve" or not d["event"]["far"] or rally_of(serves, d["event"]["t"]) not in away:
            out.append(d)
    for d in second:
        e = d["event"]; move = shift
        if e["kind"] == "serve":                                            # the same serve has exactly the same time in both
            i = int(np.abs(T - (e["t"] - shift)).argmin())
            if abs(T[i] - (e["t"] - shift)) > 4:
                continue
            move = e["t"] - T[i]
        elif e["far"] or rally_of(serves, e["t"] - shift) not in away:
            continue
        for k in ("t", "t0", "t1"):
            e[k] -= move
        for p in d["people"]:
            p["t"] -= move
        d["balls"] = [(q[0], q[1] - move, *q[2:]) for q in d["balls"]]; out.append(d)
    n = sum(d["event"]["kind"] == "action" for d in out); m = sum(d["event"]["kind"] == "action" and d["event"]["far"] for d in out); print(f"{len(away)} rallies are taken from the second camera; {n} moments at the net, {m} of them still only from across the net"); return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--who", default="data/who", help="folder(s) written by auto_who.py, comma separated"); ap.add_argument("--serves", default="data/serves_auto.csv")
    ap.add_argument("--player", type=int, default=5); ap.add_argument("--roster", default=",".join(map(str, ROSTER)), help="our shirt numbers; auto = the ones read in the match")
    ap.add_argument("--order", default="", help="optional: the serving order, e.g. 10,7/3,8/34,5,16/13,11/28; learned from the video when left out")
    ap.add_argument("--middles", default="", help="optional: places of the two middle blockers in --order (0-5), e.g. 0,3")
    ap.add_argument("--calib", default="calib.json"); ap.add_argument("--out", default="data/stats_auto.csv")
    ap.add_argument("--clips", default="", help="video to cut a short clip of every action of --player from")
    ap.add_argument("--second", default="", help="the same match filmed from the other end line: its --data folder and calibration, e.g. data/netanya_their_side,calib_netanya_their_side.json"); a = ap.parse_args()
    from view import View; import vstats as V
    global TAPE_Y, MIDDLE_X
    calib = json.load(open(a.calib)); TAPE_Y = calib.get("net_tape_y", TAPE_Y); MIDDLE_X = calib.get("net_middle_x", MIDDLE_X); events = load(a.who, View(calib)); serves = list(csv.DictReader(open(a.serves)))
    if a.second:
        d, c = a.second.split(","); events = two_cameras(events, serves, load(os.path.join(d, "who"), View(c)), list(csv.DictReader(open(os.path.join(d, "serves_auto.csv")))))
    if a.roster == "auto":
        found = discover_roster(events); print("shirt numbers read in the match (events):", found)
    ROSTER[:] = list(found) if a.roster == "auto" else [int(n) for n in a.roster.split(",")]; learned = learn_looks(events); print("looks learned from readable numbers:", learned)
    H = View(calib).court; seen, front = seen_at_serve(serves, events, ROSTER, H); idx, mid, info, sight = learn_order(serves, seen, front); mid = middle_places(events, idx, mid); weak, subs = [], {}
    if a.order:
        idx = order_index(a.order); mid = tuple(int(x) for x in a.middles.split(",")) if a.middles else (0, 3)
    else:
        weak = [n for n, (c, m) in info.items() if c < 6 or m < 3]; weak += [n for n in ROSTER if n not in idx]
        for p in range(6):                                                 # a short video: a place nobody holds firmly goes to the best guess, not to nobody
            w = [n for n in idx if idx[n] == p]
            if w and all(n in weak for n in w):
                weak.remove(max(w, key=lambda n: info[n][0]))
        idx = {n: p for n, p in idx.items() if n not in weak}
        subs = place_substitutes(events, serves, idx, weak, sight, H); weak = [n for n in weak if not any(n in q for q in subs.values())]
    A, setter = analyse(events, serves, idx, seen, mid, H, subs); A.to_csv(a.out, index=False); P = A[A.number == a.player]; order = order_text(idx)
    print("serving order:", order, "| middles:", [n for n in idx if idx[n] in mid], "| setter:", [n for n in idx if idx[n] == setter], "| substitutes:", {s: {n: [m for m in idx if idx[m] == p] for n, p in q.items()} for s, q in subs.items()}, "| seen too little to place:", weak)
    print(A.groupby(["number", "kind"]).size().unstack(fill_value=0), "\n")
    pd.set_option("display.width", 200); print(P.groupby(["set", "kind"]).size().unstack(fill_value=0)); base = os.path.splitext(a.out)[0] + f"_{a.player}"; folder = ""
    if a.clips:
        folder = base + "_clips"; os.makedirs(folder, exist_ok=True)
        for i, r in P.reset_index(drop=True).iterrows():
            subprocess.run([V.ffmpeg_exe(), "-v", "error", "-y", "-ss", str(max(0, r.t - 3)), "-i", a.clips, "-t", "6", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-an", os.path.join(folder, f"{i:03d}.mp4")])
    notes = f"לא נראו מספיק כדי לשבץ: {', '.join(map(str, weak))}." if weak else ""; f = os.path.join(os.path.dirname(a.serves), "score_check.json"); check = json.load(open(f)) if os.path.exists(f) else None
    team = os.path.splitext(a.out)[0] + ".html"; open(base + ".html", "w", encoding="utf-8").write(html(A, serves, a.player, os.path.basename(folder), order, notes, check))
    open(team, "w", encoding="utf-8").write(html(A, serves, None, "", order, notes, check)); print("written:", a.out, team, base + ".html", folder)


if __name__ == "__main__":
    main()
