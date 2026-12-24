"""auto_serves.py - who served every rally, and from that the score, without a scoreboard and without a person.

    python auto_serves.py --people data/people2fps.csv --out data/serves_auto.csv

How it works
------------
1. formation : every half second the players' feet are put on the court plan. A small classifier says which side
               stands in serving formation (server behind the line, the rest at the net) or whether nobody does.
               It learns from eval/serve_frames.csv (hand-labelled moments) each time it runs: about 2 s.
2. candidates: a serve is a stretch of seconds in which one side keeps the serving formation.
3. rules     : whoever serves the next rally won this one. For each set the chain of serves is chosen that has the
               strongest evidence AND ends in a legal score (25 or 15, two points ahead). Huddles, time-outs and
               rallies cut in two don't fit a legal chain, so they drop out; short rallies (a serve in the net) stay.
Sides are "near" / "far" from the camera; the shirt colour of the near side says which team that is.
"""
import argparse, csv, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = ["n_near", "d0", "d1", "d2", "d3", "d4", "deep13", "mid", "net", "behind", "beh_h", "beh_shirt", "left_people",
         "spread_u", "deep_spread", "n_far", "far_v", "far_vmin", "far_spread", "far_net", "far_behind", "far_beh_right"]


BASE = list(FEATS)
SLOW = ["n_near", "d0", "d1", "d2", "deep13", "net", "behind", "spread_u", "deep_spread", "n_far", "far_net", "far_behind"]
FEATS = FEATS + [f + "_m" for f in SLOW] + ["behind_5s", "beh_h_5s", "still", "gap", "gap2", "deepcount", "deep_in", "tot"]
U_MIN = -0.2


def court_matrix(calib):
    import cv2
    return cv2.getPerspectiveTransform(np.float32(calib["court_corners"]), np.float32([[0, 18], [9, 18], [9, 0], [0, 0]]))


def frame_features(g, H):
    """g: people of one frame (x1 y1 x2 y2 blue black). u: metres across, v: metres from the far end line (0..18)."""
    x = ((g.x1 + g.x2) / 2).values; y = g.y2.values; h = (g.y2 - g.y1).values
    p = np.c_[x, y, np.ones(len(x))] @ H.T; u, v = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    half = (y > 600) & (h > 70)
    N = half & (v > 9.3) & (v < 17.6) & (u > U_MIN) & (u < 10.8)                   # near team on court (coaches stand at u < 0)
    B = half & (v >= 17.6) & (u > -6) & (u < 14)                                   # behind the near end line
    F = (~half) & (y > 495) & (y < 610) & (h > 45) & (u > -1.5) & (u < 10.5)        # far team on court
    W = (~half) & (y > 430) & (y <= 512) & (h > 45) & (x > 640) & (x < 1200)        # behind the far end line
    d = np.r_[np.sort(v[N])[::-1], np.zeros(5)][:5]; deep = (v > 12) & N; shirt = g.blue.values + g.black.values
    f = dict(n_near=N.sum(), deep13=((v > 12.5) & N).sum(), mid=((v > 11) & (v <= 12.5) & N).sum(), net=((v <= 11) & N).sum(),
             behind=B.sum(), beh_h=h[B].max() if B.any() else 0, beh_shirt=max(np.r_[shirt[B], 0]),
             left_people=((x < 470) & (y > 560)).sum(), spread_u=np.std(u[N]) if N.sum() > 1 else 0,
             deep_spread=np.ptp(u[deep]) if deep.sum() > 1 else 0, n_far=F.sum(), far_v=np.mean(v[F]) if F.any() else 5,
             far_vmin=np.min(v[F]) if F.any() else 5, far_spread=np.std(u[F]) if F.sum() > 1 else 0, far_net=((v > 6.5) & F).sum(),
             far_behind=W.sum(), far_beh_right=(W & (x > 980)).sum())
    f.update({f"d{k}": d[k] for k in range(5)})
    f["nb"] = int((g.blue.values[N] > .3).sum()); f["nk"] = int((g.black.values[N] > .5).sum())
    return f


def series(people, calib):
    H = court_matrix(calib); d = pd.read_csv(people) if isinstance(people, str) else people
    D = pd.DataFrame([dict(frame_features(g, H), t=t) for t, g in d.groupby("t")]).sort_values("t").reset_index(drop=True)
    return slow_features(D)


def slow_features(D):
    """the serving formation is held for seconds, a rally is not: add 2.5 s means and the server's last 5 s."""
    r = D[SLOW].rolling(5, center=True, min_periods=1)
    D = pd.concat([D, r.mean().add_suffix("_m")], axis=1)
    D["behind_5s"] = D.behind.rolling(10, min_periods=1).mean(); D["beh_h_5s"] = D.beh_h.rolling(10, min_periods=1).max()
    D["still"] = D[["d0", "d1", "d2", "spread_u"]].rolling(5, center=True, min_periods=2).std().sum(axis=1)
    V = D[["d0", "d1", "d2", "d3", "d4"]]
    D["gap"] = D.d0 - D.d1; D["gap2"] = D.d1 - D.d2; D["tot"] = D.n_near + D.behind
    D["deepcount"] = (V > 12).sum(axis=1); D["deep_in"] = ((V > 12) & (V < 16.3)).sum(axis=1)
    return D


def classify(D, train):
    """probability of a near / far serving formation per half second (mean of a tree and a linear model)."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    T = pd.read_csv(train) if isinstance(train, str) else train
    P = 0
    for m in (ExtraTreesClassifier(400, min_samples_leaf=5, class_weight="balanced", random_state=0),
              make_pipeline(StandardScaler(), LogisticRegression(C=.03, class_weight="balanced", max_iter=3000))):
        m.fit(T[FEATS], T.y); P = P + m.predict_proba(D[FEATS]) / 2
    k = [.25, .5, .25]; cls = sorted(T.y.unique())
    for c, n in (("f", "far"), ("n", "near")):
        D[n] = np.convolve(P[:, cls.index(c)], k, "same")
    return D


def sides(D, win=60):
    """+1 where our shirts are on the near side, -1 where the opponents are."""
    s = (D.nb - D.nk).rolling(int(win * 2), center=True, min_periods=20).mean()
    return np.where(s > 0, 1, -1)


def net_motion(video, path):
    """how much moves around the net, 4 values a second (cached in `path`); a serve is followed by motion."""
    if os.path.exists(path):
        return np.load(path)
    import subprocess
    import vstats as V
    p = subprocess.Popen([V.ffmpeg_exe(), "-v", "error", "-i", video, "-vf", "fps=4,scale=192:108", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    prev, m = None, []
    while True:
        b = p.stdout.read(192 * 108)
        if len(b) < 192 * 108:
            break
        g = np.frombuffer(b, np.uint8).reshape(108, 192).astype(np.int16)[38:64, 45:140]
        m.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
    np.save(path, np.array(m)); return np.array(m)


def candidates(A, motion, hi=.42, minlen=1.5, gap=2.5):
    """stretches in which one side keeps the serving formation, with the measurements the calibration uses (key f)."""
    C = []
    for side in ("near", "far"):
        cur = None; other = A["far" if side == "near" else "near"].values
        for i, (t, p) in enumerate(zip(A.t, A[side])):
            if p < hi:
                continue
            if cur and t - cur["t1"] <= gap and not (other[cur["i"] + 1:i] > .6).any():
                cur["s"] += .5 * p; cur["n"] += 1; cur["t1"] = t; cur["i"] = i
            else:
                cur = dict(side=side, t0=t, t1=t, s=.5 * p, n=1, i=i); C.append(cur)
    C = sorted([c for c in C if c["n"] >= minlen * 2], key=lambda c: c["t1"])
    mean = lambda x: float(np.mean(x)) if len(x) else 0.0
    for c in C:
        k = int(c["t1"] * 4); g = A[(A.t >= c["t0"]) & (A.t <= c["t1"])]; p = g[c["side"]].values
        after = A[(A.t > c["t1"]) & (A.t <= c["t1"] + 4)]
        c["f"] = [min(c["s"], 12), np.log1p(c["n"]), c["s"] / c["n"] * 2, p.max(), p[-6:].mean(), float(c["side"] == "near"),
                  mean(motion[k + 2:k + 18]), mean(motion[max(0, k - 12):k + 1]), mean(motion[k + 18:k + 36]), min(c["n"], 4),
                  g.n_far.mean(), g.n_near.mean(), g.far_net.mean(), g.net.mean(), g.n_far.min(), g.n_near.values[-4:].mean(),
                  g.n_far.values[-4:].mean(), mean(after.n_near), mean(after.n_far), g.beh_shirt.max()]
        c["f"] = [0.0 if x != x else float(x) for x in c["f"]]
    return C


def calibrate(C, train):
    """adds w = log-odds that a candidate is a real serve, learned from hand-checked candidates."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    T = pd.read_csv(train) if isinstance(train, str) else train
    X, y = T[[c for c in T if c.startswith("f")]].values, T.y.values; Q = np.array([c["f"] for c in C]); p = 0
    for m in (make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=3000)), ExtraTreesClassifier(500, min_samples_leaf=4, random_state=0)):
        p = p + m.fit(X, y).predict_proba(Q)[:, 1] / 2
    for c, q in zip(C, p):
        q = float(np.clip(q, .02, .98)); c["w"] = float(np.log(q / (1 - q)))
    return C


def legal_end(a, b, target):
    return (a >= target or b >= target) and abs(a - b) >= 2


def decode(C, target, closed=True, winner=None, min_gap=13):
    """best chain of serves of one set. C needs w (log-odds) and us (our team would be the server).
    State = (who serves, our points, their points) before the rally: the side that serves rally k+1 won rally k.
    closed: the set is on video from 0:0 to a legal end. winner: "us" / "them" when a person knows who won the set.
    Returns [(value, (our points, their points), [candidate indices]), ...], best first."""
    n = len(C); best = [{} for _ in range(n)]; pre = np.r_[0, np.cumsum([max(0, c["w"]) for c in C])]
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
                if closed and (legal_end(na, nb, target) or max(na, nb) > target + 9):
                    continue
                q = (s, na, nb)
                if q not in best[j] or v + step > best[j][q][0]:
                    best[j][q] = (v + step, (i, (ps, a, b)))
    ends = []
    for j in range(n):
        for k, (v, _) in best[j].items():
            v = v - (pre[n] - pre[j + 1])
            for won in ((True, False) if closed else (None,)):
                fa, fb = k[1] + (won is True), k[2] + (won is False)
                if closed and (not legal_end(fa, fb, target) or (winner and (fa > fb) != (winner == "us"))):
                    continue
                ends.append((v, (fa, fb), j, k))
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
    """sets = blocks of serves between two changes of ends; a change without a long break is the switch inside set 5."""
    s = sides(A); t = A.t.values
    at = lambda x: s[min(np.searchsorted(t, x), len(s) - 1)]
    good = [c for c in C if c["w"] > 0]; blocks = [[good[0]]]
    for a, b in zip(good, good[1:]):
        if at(a["t1"]) != at(b["t1"]):
            blocks.append([b])
        else:
            blocks[-1].append(b)
    blocks = [b for b in blocks if len(b) >= 5]; S = []
    for b in blocks:
        x = dict(t0=b[0]["t0"] - 1, t1=b[-1]["t1"] + 1, near_us=[(b[0]["t0"] - 1, at(b[0]["t1"]) > 0)])
        if S and x["t0"] - S[-1]["t1"] < min_break:
            S[-1]["t1"] = x["t1"]; S[-1]["near_us"] += x["near_us"]
        else:
            S.append(x)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", default="data/people2fps.csv"); ap.add_argument("--calib", default="calib.json")
    ap.add_argument("--video", default="data/game.f614.mp4"); ap.add_argument("--motion", default="data/motion4fps.npy")
    ap.add_argument("--frames", default=os.path.join(HERE, "eval", "serve_frames.csv")); ap.add_argument("--cands", default=os.path.join(HERE, "eval", "serve_cands.csv"))
    ap.add_argument("--winners", default="", help="optional, when you know them: us,them,us,... one per set")
    ap.add_argument("--starts-mid-set", action="store_true", help="the video starts in the middle of the first set")
    ap.add_argument("--out", default="data/serves_auto.csv")
    a = ap.parse_args()
    A = classify(series(a.people, json.load(open(a.calib))), a.frames)
    C = calibrate(candidates(A, net_motion(a.video, a.motion)), a.cands)
    S = find_sets(A, C); win = [w.strip() for w in a.winners.split(",")] if a.winners else []
    rows = []; summary = []
    for k, s in enumerate(S):
        q = [c for c in C if s["t0"] <= c["t1"] <= s["t1"] + 20]
        for c in q:
            near = [n for t, n in s["near_us"] if t <= c["t1"]][-1:] or [s["near_us"][0][1]]
            c["near_us"] = near[0]; c["us"] = (c["side"] == "near") == near[0]
        closed = not (k == 0 and a.starts_mid_set); w = win[k] if k < len(win) and win[k] in ("us", "them") else None
        # the deciding set goes to 15 and is the only one in which the teams change ends inside the set
        for last in ((15, 25) if len(s["near_us"]) > 1 or k == 4 else (25,)):
            o = decode(q, last, closed, w)
            if o:
                break
        if not o and closed:
            closed = False; o = decode(q, 25, closed)
            print(f"set {k+1}: no legal final score fits, probably a part of the set is not in the video; the score is counted from the first rally seen")
        if not o:
            print(f"set {k+1}: no serves found"); continue
        v, f, ch = o[0]; alt = [x[1] for x in o[1:3]]
        margin = round(v - o[1][0], 1) if len(o) > 1 else 9
        summary.append(dict(set=k + 1, us=f[0], them=f[1], closed=closed, margin=margin, other=str(alt)))
        print(f"set {k+1}: {f[0]}:{f[1]} (us:them)" + ("" if closed else ", counted from the start of the video") + f"; next best {alt}, margin {margin}")
        u = t = 0
        for n, j in enumerate(ch):
            c = q[j]; nxt = q[ch[n + 1]] if n + 1 < len(ch) else None
            won = nxt["us"] if nxt else (f[0] > f[1] if closed else None)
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
