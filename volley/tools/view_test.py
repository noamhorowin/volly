"""view_test.py - does view.py really make the camera position irrelevant? Without a second video: everything that was
detected in a finished match is moved into the picture of another camera (its calib file) and the chain runs on that.
The serves, the score and the statistics must come out as before.

    python tools/view_test.py --data data/netanya --calib calib.json --other calib_bnei_shimon.json
"""
import argparse, csv, glob, json, os, pickle, sys, tempfile

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
import numpy as np
import pandas as pd
from view import View, _map


def move(a, b, boxes):
    """people in the picture of view a -> the same people in the picture of view b (feet by the floor, size by the distance), and which of them can be moved."""
    B = np.asarray(boxes, float); m = a.uv(B); u, v = m[:, 0], m[:, 1]; ok = (u > -11) & (u < 20) & (v > -7.5) & (v < 21.4); m[~ok] = 4.5; u, v = m[:, 0], m[:, 1]
    s = b.px_per_m(u, v) / a.px_per_m(u, v); f = _map(b.floor, m); W, H = (B[:, 2] - B[:, 0]) * s, (B[:, 3] - B[:, 1]) * s; return np.c_[f[:, 0] - W / 2, f[:, 1] - H, f[:, 0] + W / 2, f[:, 1]], ok


def box_from_net(M, b):
    """inverse of View.box_at_net, good near the net."""
    x1, y1, x2, y2 = [float(v) for v in b]; m, h = (x1 + x2) / 2, (y1 + y2) / 2; q = _map(M, [[x1, h], [x2, h], [m, y1], [m, y2]]); return np.array([q[0, 0], q[2, 1], q[1, 0], q[3, 1]])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--who", default=""); ap.add_argument("--serves", default="")
    ap.add_argument("--calib", default="calib.json"); ap.add_argument("--other", default="calib_bnei_shimon.json"); a = ap.parse_args(); w = View(a.other); d = a.data
    from auto_serves import calibrate, candidates, classify, net_motion, series
    p = pd.read_csv(f"{d}/people2fps.csv"); home = View(a.calib); q, ok = move(home, w, p[["x1", "y1", "x2", "y2"]].values); o = p.copy(); o[["x1", "y1", "x2", "y2"]] = q; o = o[ok]; back, _ = move(w, home, o[["x1", "y1", "x2", "y2"]].values)
    print("people: largest error after the round trip %.2f px" % np.abs(back - p[["x1", "y1", "x2", "y2"]].values[ok]).max(), "| outside the measurable area:", int((~ok).sum()), "of", len(p))
    m = f"{d}/motion4fps.npy"; A = classify(series(p[ok], json.load(open(a.calib)))); B = classify(series(o, json.load(open(a.other))))
    print("serving formation, largest difference in probability: near %.3f far %.3f" % tuple(np.abs(A[k] - B[k]).max() for k in ("near", "far")))
    CA, CB = calibrate(candidates(A, net_motion("", m))), calibrate(candidates(B, net_motion("", m, a.other)))
    print("serve candidates:", len(CA), "in the original,", len(CB), "in the other camera")
    import auto_stats as S
    H = View(a.calib).court; M = np.linalg.inv(w.net); t = tempfile.mkdtemp(); who = a.who or f"{d}/who"
    for f in glob.glob(f"{who}/*.pkl"):
        x = pickle.load(open(f, "rb")); e = x["event"]
        for r in x["people"]:
            u, v = S.court_uv(H, r["box"])
            if e["kind"] == "action":
                r["kp"] = r["kp"].astype(float); r["kp"][:, :2] = _map(M, r["kp"][:, :2]); r["box"] = box_from_net(M, r["box"])
            r["uv0"] = (u, v)
        if e["kind"] == "action":
            e["box"] = list(box_from_net(M, e["box"])); x["balls"] = [(*b[:3], *box_from_net(M, b[3:7])) for b in x["balls"]]
        pickle.dump(x, open(os.path.join(t, os.path.basename(f)), "wb"))
    ref = S.load(who); new = S.load(t, w); serves = list(csv.DictReader(open(a.serves or f"{d}/serves_auto.csv")))
    for x in new:                                                              # the floor position belongs to the original picture here
        for r in x["people"]:
            r["uv"] = r.pop("uv0")
    out = []
    for D in (ref, new):
        S.learn_looks(D); seen, front = S.seen_at_serve(serves, D, S.ROSTER, H); idx, mid, info, sight = S.learn_order(serves, seen, front); mid = S.middle_places(D, idx, mid); K, setter = S.analyse(D, serves, idx, seen, mid, H); out.append(K); print("order", S.order_text(idx), "middles", mid, "setter", setter)
    A, B = out; same = sum(((B.t - r.t).abs() < .35)[(B.number == r.number) & (B.kind == r.kind)].any() for r in A.itertuples()); print(f"actions: {len(A)} in the original, {len(B)} in the other camera, {same} the same (player, kind, moment)")


if __name__ == "__main__":
    main()
