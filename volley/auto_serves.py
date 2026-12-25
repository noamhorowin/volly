"""auto_serves.py - who served every rally, and from that the score, without a scoreboard and without a person.

    python auto_serves.py --people data/people2fps.csv --out data/serves_auto.csv

How it works
------------
1. formation : every half second the players' feet are put on the court plan, in metres. A small classifier says which
               side stands in serving formation (server behind the line, nobody else deep) or whether nobody does. It
               learns from eval/serve_train.npz each time it runs: hand-checked moments of one match, as filmed and as
               seven simulated cameras in other places would have filmed them (tools/serve_train.py).
2. candidates: a serve is a stretch of seconds in which one side keeps the serving formation.
3. rules     : whoever serves the next rally won this one. For each set the chain of serves is chosen that has the
               strongest evidence AND ends in a legal score (25 or 15, two points ahead). Huddles, time-outs and
               rallies cut in two don't fit a legal chain, so they drop out; short rallies (a serve in the net) stay.
Sides are "near" / "far" from the camera; the shirt colour of the near side says which team that is.
"""
import argparse, csv, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); TRAIN = os.path.join(HERE, "eval", "serve_train.npz")
ONE_SIDE = ["on", "net3", "mid", "deep", "d0", "d1", "d2", "d3", "d4", "beh", "beh_d", "beh_h", "spread", "deep_spread"]    # n_... near side, f_... far side
NOW = [a + "_" + k for a in "nf" for k in ONE_SIDE]
SLOW = [a + "_" + k for a in "nf" for k in ("on", "net3", "deep", "d0", "d1", "d2", "beh", "spread")]
FEATS = NOW + [f + "_m" for f in SLOW] + [a + "_" + k for a in "nf" for k in ("beh5", "behmax5", "still", "gap", "gap2", "tot")]
MOTION_LEVEL = 7.52                              # median motion at the net in the reference match


def on_court(people, view, chunk=600):
    """everybody in court metres: u across (0..9), v along (0 far end line .. 9 net .. 18 near end line), h = height in metres.
    Line judges, ball boys, coaches and substitutes stand on one spot for minutes and players do not: spots outside the
    playing area that are taken more than 30% of a ten minute stretch are left out."""
    import cv2
    m = view.uv(people[["x1", "y1", "x2", "y2"]].values); s = np.abs(view.px_per_m(np.clip(m[:, 0], -12, 21), np.clip(m[:, 1], -9, 21)))
    d = pd.DataFrame(dict(t=people.t.values, u=m[:, 0], v=m[:, 1], h=(people.y2 - people.y1).values / np.maximum(s, 1), blue=people.blue.values))
    d = d[(d.u > -4) & (d.u < 13) & (d.v > -9) & (d.v < 26) & (d.h > .9) & (d.h < 2.9)].reset_index(drop=True)
    outside = ((d.u < .2) | (d.u > 8.8) | (d.v > 17.4) | (d.v < .6)).values; k = (d.t // chunk).astype(int).values; still = np.zeros(len(d), bool)
    a, b = np.floor(d.u / .5).astype(int).values + 20, np.floor(d.v / .75).astype(int).values + 20
    for c in np.unique(k):
        i = np.flatnonzero((k == c) & outside); share = np.zeros((70, 70))
        for (x, y), n in pd.DataFrame(dict(a=a[i], b=b[i], t=d.t.values[i])).drop_duplicates().groupby(["a", "b"]).size().items():
            share[x, y] = n / d.t[k == c].nunique()
        still[i] = (cv2.blur(share, (3, 3), borderType=cv2.BORDER_CONSTANT) * 9)[a[i], b[i]] > .3
    return d[~still]


def formation(u, d, h):
    """one side of the net in one frame; d = metres from the net. A serving side has nobody deep but one man behind the line."""
    wide = (u > -.8) & (u < 9.8); on = wide & (d > .2) & (d < 8.8); back = wide & (d >= 8.8) & (d < 16); q = d[on]; deep = u[on & (d > 3.8)]
    return [on.sum(), (q <= 3).sum(), ((q > 3) & (q <= 4.5)).sum(), (q > 4.5).sum(), *np.r_[np.sort(q)[::-1], np.zeros(5)][:5], back.sum(), d[back].min() - 9 if back.any() else 6,
            h[back].max() if back.any() else 0, np.std(u[on]) if on.sum() > 1 else 0, np.ptp(deep) if len(deep) > 1 else 0]


def series(people, calib):
    """the measurements of both sides every half second."""
    from view import View
    people = pd.read_csv(people) if isinstance(people, str) else people; d = on_court(people, View(calib)); frames = dict(tuple(d.groupby("t"))); none = d.iloc[:0]; R = []
    for t in np.sort(people.t.unique()):
        q = frames.get(t, none); u, v, h = q.u.values, q.v.values, q.h.values; near = (v > 9.5) & (v < 17.8) & (u > -.8) & (u < 9.8)
        R.append([t, *formation(u, v - 9, h), *formation(u, 9 - v, h), (q.blue.values[near] > .3).sum(), near.sum()])
    return slow_features(pd.DataFrame(R, columns=["t", *NOW, "near_blue", "near_all"]))


def slow_features(D):
    """the serving formation is held for seconds, a rally is not: add 2.5 s means and the last 5 s behind the line."""
    D = pd.concat([D, D[SLOW].rolling(5, center=True, min_periods=1).mean().add_suffix("_m")], axis=1)
    for a in "nf":
        D[a + "_beh5"] = D[a + "_beh"].rolling(10, min_periods=1).mean(); D[a + "_behmax5"] = D[a + "_beh_h"].rolling(10, min_periods=1).max()
        D[a + "_still"] = D[[a + "_d0", a + "_d1", a + "_d2", a + "_spread"]].rolling(5, center=True, min_periods=2).std().sum(axis=1)
        D[a + "_gap"] = D[a + "_d0"] - D[a + "_d1"]; D[a + "_gap2"] = D[a + "_d1"] - D[a + "_d2"]; D[a + "_tot"] = D[a + "_on"] + D[a + "_beh"]
    return D


def two_models(X, y, balanced, C, trees, leaf):
    """a forest of trees and a linear model; what they agree on carries over to other matches better than either alone."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    w = "balanced" if balanced else None
    M = [ExtraTreesClassifier(trees, min_samples_leaf=leaf, class_weight=w, random_state=0, n_jobs=-1).fit(X, y), make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=w, max_iter=3000)).fit(X, y)]
    return lambda Q: sum(m.predict_proba(Q) for m in M) / 2


def classify(D, train=TRAIN):
    """probability of a near / far serving formation per half second. train: file, or (X, y) with y = f, n or x (neither)."""
    if isinstance(train, str):
        z = np.load(train); train = z["frames"].astype(np.float32), z["frame_y"]
    P = two_models(*train, True, .03, 300, 5)(D[FEATS].values.astype(np.float32)); D = D.copy()
    for i, n in ((0, "far"), (1, "near")):         # classes in alphabetical order: f, n, x
        D[n] = np.convolve(P[:, i], [.25, .5, .25], "same")
    return D


def sides(D, win=60):
    """+1 where our shirts are on the near side, -1 where the opponents are. The border lies between the two levels seen in this match."""
    s = (D.near_blue / D.near_all.clip(lower=3)).rolling(int(win * 2), center=True, min_periods=20).mean(); lo, hi = np.nanpercentile(s, [10, 90])
    return np.where(s > ((lo + hi) / 2 if hi - lo > .25 else .3), 1, -1)


def net_motion(video, path, calib=None):
    """how much moves around the net, 4 values a second (cached in `path`); a serve is followed by motion."""
    from view import View
    w = View(calib) if calib else None; x1, y1, x2, y2 = 45, 38, 140, 64
    if w and w.custom:
        q = w.quad; a, b, s = q[:, 0].min(), q[:, 0].max(), (q[1, 0] - q[0, 0]) / 666; t = q[:2, 1].min()
        x1, x2, y1, y2 = [int(np.clip(v / 10, 0, m)) for v, m in ((a - 142 * s, 190), (b + 142 * s, 192), (t - 31 * s, 106), (t + 229 * s, 108))]

    def level(m):                                  # another distance and light: the same typical level as in the reference match
        return m * MOTION_LEVEL / max(np.median(m), 1e-3) if w and w.custom else m
    if os.path.exists(path):
        return level(np.load(path))
    import subprocess
    import vstats as V
    p = subprocess.Popen([V.ffmpeg_exe(), "-v", "error", "-i", video, "-vf", "fps=4,scale=192:108", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    prev, m = None, []
    while True:
        b = p.stdout.read(192 * 108)
        if len(b) < 192 * 108:
            break
        g = np.frombuffer(b, np.uint8).reshape(108, 192).astype(np.int16)[y1:y2, x1:x2]
        m.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
    np.save(path, np.array(m)); return level(np.array(m))


def candidates(A, motion, hi=.42, minlen=1.5, gap=2.5):
    """stretches in which one side keeps the serving formation, with the measurements the calibration uses (key f)."""
    C = []; ts = A.t.values; prob = dict(near=A.near.values, far=A.far.values)
    for side, other in (("near", prob["far"]), ("far", prob["near"])):
        cur = None
        for i, (t, p) in enumerate(zip(ts, prob[side])):
            if p < hi:
                continue
            if cur and t - cur["t1"] <= gap and not (other[cur["i"] + 1:i] > .6).any():
                cur["s"] += .5 * p; cur["n"] += 1; cur["t1"] = t; cur["i"] = i
            else:
                cur = dict(side=side, t0=t, t1=t, s=.5 * p, n=1, i=i); C.append(cur)
    C = sorted([c for c in C if c["n"] >= minlen * 2], key=lambda c: c["t1"]); mean = lambda x: float(np.mean(x)) if len(x) else 0.0
    for c in C:
        k = int(c["t1"] * 4); g = A[(ts >= c["t0"]) & (ts <= c["t1"])]; after = A[(ts > c["t1"]) & (ts <= c["t1"] + 4)]; p = g[c["side"]].values; a, o = ("n", "f") if c["side"] == "near" else ("f", "n")
        c["f"] = [min(c["s"], 12), np.log1p(c["n"]), c["s"] / c["n"] * 2, p.max(), p[-6:].mean(), float(a == "n"), mean(motion[k + 2:k + 18]), mean(motion[max(0, k - 12):k + 1]), mean(motion[k + 18:k + 36]),
                  min(c["n"], 4), g[o + "_on"].mean(), g[a + "_on"].mean(), g[a + "_net3"].mean(), g[o + "_deep"].mean(), g[a + "_beh"].values[-6:].mean(), g[o + "_beh"].values[-6:].mean(),
                  *((after[a + "_on"].mean() - g[a + "_on"].mean(), after[o + "_deep"].mean() - g[o + "_deep"].mean(), after[a + "_beh"].mean()) if len(after) else (0, 0, 0))]
        c["f"] = [0.0 if x != x else float(x) for x in c["f"]]
    return C


def calibrate(C, train=TRAIN):
    """adds w = log-odds that a candidate is a real serve, learned from hand-checked candidates. train: file, or (X, y)."""
    if isinstance(train, str):
        z = np.load(train); train = z["cands"], z["cand_y"]
    for c, q in zip(C, two_models(*train, False, .2, 400, 4)(np.array([c["f"] for c in C]))[:, 1] if C else []):
        q = float(np.clip(q, .02, .98)); c["w"] = float(np.log(q / (1 - q)))
    return C


def legal_end(a, b, target):
    return (a >= target or b >= target) and abs(a - b) >= 2


def decode(C, target, closed=True, winner=None, min_gap=13, score=None):
    """best chain of serves of one set. C needs w (log-odds) and us (our team would be the server).
    State = (who serves, our points, their points) before the rally: the side that serves rally k+1 won rally k.
    closed: the set is on video from 0:0 to a legal end. winner: "us" / "them" when a person knows who won the set.
    score: the official (our points, their points) of the set, when known: only chains that can end there count.
    Returns [(value, (our points, their points), [candidate indices]), ...], best first."""
    n = len(C); best = [{} for _ in range(n)]; pre = np.r_[0, np.cumsum([max(0, c["w"]) for c in C])]; most = score or (99, 99)
    for j in range(n):
        s = C[j]["us"]; best[j][(s, 0, 0)] = (C[j]["w"] - pre[j], None)
        for i in range(j - 1, -1, -1):
            dt = C[j]["t1"] - C[i]["t1"]
            if dt < min_gap or C[j]["t0"] < C[i]["t1"] + 1:
                continue
            if dt > 260:
                break
            step = C[j]["w"] - (pre[j] - pre[i + 1]) - .03 * max(0, dt - 60)       # skipping good evidence or time costs
            for (ps, a, b), (v, _) in best[i].items():
                na, nb = a + s, b + (not s)
                if na > most[0] or nb > most[1] or closed and (legal_end(na, nb, target) or max(na, nb) > target + 9):
                    continue
                q = (s, na, nb)
                if q not in best[j] or v + step > best[j][q][0]:
                    best[j][q] = (v + step, (i, (ps, a, b)))
    ends = []
    for j in range(n):
        for k, (v, _) in best[j].items():
            v = v - (pre[n] - pre[j + 1])
            for won in ((score[0] > score[1],) if score else (True, False) if closed else (None,)):
                fa, fb = k[1] + (won is True), k[2] + (won is False)
                if closed and (not legal_end(fa, fb, target) or (winner and (fa > fb) != (winner == "us"))) or closed and score and (fa, fb) != tuple(score):
                    continue
                gap = .5 * (score[0] - fa + score[1] - fb) if score else 0          # points played before the video starts
                if gap >= 0:
                    ends.append((v - gap, (fa, fb), j, k))
    ends.sort(key=lambda e: -e[0]); out, seen = [], set()
    for v, f, j, k in ends:
        if f in seen:
            continue
        seen.add(f); chain, q = [], (j, k)
        while q:
            chain.append(q[0]); q = best[q[0]][q[1]][1]
        out.append((round(float(v), 1), f, chain[::-1]))
        if len(out) == 5:
            break
    return out


def find_sets(A, C, min_break=75):
    """sets = blocks of serves between two changes of ends. In the deciding set, the last one, the teams also change ends after
    8 points: two short blocks at the end without a long break between them are one set."""
    s = sides(A); t = A.t.values
    at = lambda x: s[min(np.searchsorted(t, x), len(s) - 1)]
    good = [c for c in C if c["w"] > 0]; blocks = [[good[0]]] if good else []
    for a, b in zip(good, good[1:]):
        if at(a["t1"]) != at(b["t1"]):
            blocks.append([b])
        else:
            blocks[-1].append(b)
    blocks = [b for b in blocks if len(b) >= 5]; S = [dict(t0=b[0]["t0"] - 1, t1=b[-1]["t1"] + 1, near_us=[(b[0]["t0"] - 1, at(b[0]["t1"]) > 0)]) for b in blocks]
    if len(S) > 1 and S[-1]["t0"] - S[-2]["t1"] < min_break and len(blocks[-2]) <= 18 and len(blocks[-1]) <= 22:
        x = S.pop(); S[-1]["t1"] = x["t1"]; S[-1]["near_us"] += x["near_us"]
    return S


def sets_by_breaks(C, n):
    """n sets when the shirts don't show the changes of ends clearly enough: the longest breaks lie between the sets, and the teams
    change ends after every set. Both answers to "who starts near the camera" are returned."""
    good = [c for c in C if c["w"] > 0]
    if len(good) < 10 * n:
        return []
    cut = sorted(sorted(range(1, len(good)), key=lambda i: good[i - 1]["t1"] - good[i]["t0"])[:n - 1]); blocks = [good[i:j] for i, j in zip([0, *cut], [*cut, len(good)])]
    return [[dict(t0=b[0]["t0"] - 1, t1=b[-1]["t1"] + 1, near_us=[(b[0]["t0"] - 1, (i + first) % 2 == 0)]) for i, b in enumerate(blocks)] for first in (0, 1)]


def of_set(C, s):
    """the candidates of one set, with who would be serving."""
    q = [c for c in C if s["t0"] <= c["t1"] <= s["t1"] + 20]
    for c in q:
        near = [n for t, n in s["near_us"] if t <= c["t1"]][-1:] or [s["near_us"][0][1]]; c["near_us"] = near[0]; c["us"] = (c["side"] == "near") == near[0]
    return q


def match_sets(C, S, scores, mid_set=False):
    """the stretches of the video that are the sets of the official score. A warm-up before the match is left out, and when the
    stretches cannot give that score the sets are cut at the longest breaks instead. The evidence of the serves decides."""
    from itertools import combinations
    n = len(scores)

    def fit(s, k):
        q = of_set(C, s); o = decode(q, 15 if max(scores[k]) < 25 else 25, not (k == 0 and mid_set), score=scores[k]); return o[0][0] if o else -1000.
    skipped = lambda s: sum(max(0, c["w"]) for c in of_set(C, s)); V = {(i, k): fit(s, k) for i, s in enumerate(S) for k in range(n) if 0 <= i - k <= len(S) - n}; found = []
    if len(S) >= n:
        I = max(combinations(range(len(S)), n), key=lambda I: sum(V[i, k] for k, i in enumerate(I)) - sum(skipped(s) for i, s in enumerate(S) if i not in I)); found.append((sum(V[i, k] for k, i in enumerate(I)), [S[i] for i in I]))
    if n <= 4 and (not found or found[0][0] < -500):
        found += [(sum(fit(s, k) for k, s in enumerate(B)), B) for B in sets_by_breaks(C, n)]
    if not found:
        return S
    v, best = max(found, key=lambda x: x[0])
    if best is not S:
        print("sets of the official score:", ", ".join(f"{max(0, s['t0']) / 60:.0f}-{s['t1'] / 60:.0f} min" for s in best))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", default="data/people2fps.csv"); ap.add_argument("--calib", default="calib.json")
    ap.add_argument("--video", default="data/game.f614.mp4"); ap.add_argument("--motion", default="data/motion4fps.npy")
    ap.add_argument("--train", default=TRAIN, help="checked examples to learn from (tools/serve_train.py)")
    ap.add_argument("--winners", default="", help="optional, when you know them: us,them,us,... one per set")
    ap.add_argument("--scores", default="", help="optional: the official score of every set, us:them, e.g. 25:15,25:18,25:22")
    ap.add_argument("--starts-mid-set", action="store_true", help="the video starts in the middle of the first set")
    ap.add_argument("--out", default="data/serves_auto.csv")
    a = ap.parse_args()
    A = classify(series(a.people, json.load(open(a.calib))), a.train)
    C = calibrate(candidates(A, net_motion(a.video, a.motion, a.calib)), a.train)
    S = find_sets(A, C); win = [w.strip() for w in a.winners.split(",")] if a.winners else []
    scores = [tuple(int(v) for v in x.split(":")) for x in a.scores.split(",")] if a.scores else []; rows = []; summary = []
    if scores:
        found = len(S); S = match_sets(C, S, scores, a.starts_mid_set)
        if len(S) != len(scores):
            print(f"{len(scores)} official set scores, but {found} sets were found in the video: the official scores are not used"); scores = []
    for k, s in enumerate(S):
        q = of_set(C, s); closed = not (k == 0 and a.starts_mid_set); w = win[k] if k < len(win) and win[k] in ("us", "them") else None; sc = scores[k] if scores else None
        # the deciding set goes to 15 and is the only one in which the teams change ends inside the set
        for last in ((15 if max(sc) < 25 else 25,) if sc else (15, 25) if len(s["near_us"]) > 1 or k == 4 else (25,)):
            o = decode(q, last, closed, w, score=sc)
            if o:
                break
        if not o and closed:
            closed = False; o = decode(q, 25, closed, score=sc)
            print(f"set {k+1}: no legal final score fits, probably a part of the set is not in the video" + ("" if sc else "; the score is counted from the first rally seen"))
        if not o:
            print(f"set {k+1}: no serves found"); continue
        v, f, ch = o[0]; alt = [tuple(map(int, x[1])) for x in o[1:3]]
        margin = round(v - o[1][0], 1) if len(o) > 1 else 9
        summary.append(dict(set=k + 1, us=f[0], them=f[1], closed=closed, margin=margin, other=str(alt)))
        print(f"set {k+1}: {f[0]}:{f[1]} (us:them)" + ("" if closed else ", counted from the start of the video") + (f"; official {sc[0]}:{sc[1]}" if sc else f"; next best {alt}, margin {margin}"))
        u, t = (sc[0] - f[0], sc[1] - f[1]) if sc else (0, 0)                    # the official score also tells the points before the video starts
        for n, j in enumerate(ch):
            c = q[j]; nxt = q[ch[n + 1]] if n + 1 < len(ch) else None
            won = nxt["us"] if nxt else sc[0] > sc[1] if sc else f[0] > f[1] if closed else None
            rows.append(dict(set=k + 1, rally=n + 1, t=c["t1"], next_t=nxt["t1"] if nxt else c["t1"] + 25, server="us" if c["us"] else "them",
                             side=c["side"], near="us" if c["near_us"] else "them", us=u, them=t,
                             won="" if won is None else "us" if won else "them", p=round(1 / (1 + np.exp(-c["w"])), 2)))
            u += won is True or won == 1; t += won is not None and not won
    if not rows:
        raise SystemExit("no serves found: check the court calibration (vstats.py calibrate) and that the video shows a match")
    pd.DataFrame(rows).to_csv(a.out, index=False); pd.DataFrame(summary).to_csv(a.out.replace(".csv", "_sets.csv"), index=False)
    print(len(rows), "serves ->", a.out)


if __name__ == "__main__":
    main()
