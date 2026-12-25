"""serve_train.py - makes eval/serve_train.npz, the checked examples that auto_serves.py learns from.

    python tools/serve_train.py --people data/people2fps.csv --motion data/motion4fps.npy             writes the file (3 min)
    python tools/serve_train.py --people data/people2fps.csv --motion data/motion4fps.npy --check     only measures (8 min)

One match has been checked by hand (Netanya, 17/12/2026: eval/serves_gt.json and eval/rallies_gt.csv). A reader that learns from
one camera only does not survive another hall: moving everybody by 0.3 m was enough to lose a third of the serves. So the same
match is filmed again from cameras that do not exist: everybody is put on the court plan, looked at from a random place behind
the near half, players who stand behind others are taken away, and the errors of a detector and of a calibration by hand are added.

--check: every set is read by a model that never saw that set, as it was filmed and from simulated cameras that are not in the
training either. That is the number to expect in a new match, not the one you get when a match is read after learning from it.
"""
import argparse, json, os, sys

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
import numpy as np
import pandas as pd
import auto_serves as Z
from view import View

E = os.path.join(P, "eval"); ENDS = [1330, 3050, 4830, 6480, 7640]          # last second of every set of the reference match
OFFICIAL = [(17, 25), (25, 22), (23, 25), (25, 21), (13, 15)]               # us:them, iva.org.il
OURS_NEAR = lambda t: t < 1330 or 3050 <= t < 4830 or 6480 <= t < 6946


def label_frames(D, G, rallies):
    """f / n = that side is in serving formation (the 2 s before a serve), x = play or huddle, ? = not used."""
    t = D.t.values; gt = np.array([g["t"] for g in G]); near = np.abs(t[:, None] - gt[None]).min(1); y = np.full(len(D), "?", object)
    for g in G:
        y[(t >= g["t"] - 2.2) & (t <= g["t"] + .1)] = g["side"][0]
    for r in rallies.itertuples():
        if r.end - r.start >= 7:
            y[(t >= r.start + 3.5) & (t <= r.end - 2) & (near > 3)] = "x"
    since = np.array([a - gt[gt < a].max() if (gt < a).any() else 99 for a in t]); y[(since > 14) & (since < 18) & (near > 9)] = "x"
    return y


def label_candidates(C, G):
    """y = 1 for the strongest candidate of every real serve, 0 for the rest, -1 for a second candidate of the same serve (not used)."""
    for c in C:
        d = [(abs(g["t"] - c["t1"]), k) for k, g in enumerate(G) if c["t0"] - 1.5 <= g["t"] <= c["t1"] + 5 and g["side"] == c["side"]]; c["g"] = min(d)[1] if d else -1; c["y"] = 0
    for k in {c["g"] for c in C} - {-1}:
        q = [c for c in C if c["g"] == k]; b = max(q, key=lambda c: c["s"])
        for c in q:
            c["y"] = 1 if c is b else -1
    return C


class Camera:
    """a pinhole camera, position in metres: x across the court, back = behind the near end line, z = height. Looks at the court."""
    def __init__(self, x, back, z, rng):
        self.p = np.array([x, -(18 + back), z]); f = np.array([4.5 + rng.uniform(-1, 1), -(8.5 + rng.uniform(-1, 1.5)), .9]) - self.p; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); self.R = np.stack([r, np.cross(f, r), f]); self.f = 1.0
        q = self.look([(u, -v, 0) for u in (-.7, 9.7) for v in (0, 18.8)] + [(0, -9, 3.3), (9, -9, 3.3)])[0]; self.f = min(950 / np.abs(q[:, 0]).max(), 530 / np.abs(q[:, 1]).max()) * rng.uniform(.92, 1.12)

    def look(self, X):
        c = (np.asarray(X, float) - self.p) @ self.R.T; return self.f * c[:, :2] / c[:, 2:], c[:, 2]

    def picture(self, u, v, z):
        """court metres -> pixels of a 1920x1080 picture, distance."""
        q, d = self.look(np.c_[u, -np.asarray(v, float), np.broadcast_to(z, np.shape(u))]); return q + [960, 540], d

    def calib(self):
        side = np.array([0, 9, 9, 0]); return dict(court_corners=self.picture(side, np.array([18, 18, 0, 0]), 0.)[0], net_quad=self.picture(side, np.full(4, 9.), np.array([2.43, 2.43, 1.43, 1.43]))[0])


def film(world, seed, bias=True, hard=False):
    """the match as a person detector would report it from a camera that does not exist, and the hand-made calibration of that camera."""
    rng = np.random.default_rng(1000 + seed); U = rng.uniform; cam = Camera(U(-5, 14), U(4, 13), U(2.2, 8), rng); c = cam.calib(); W = world
    c = dict(court_corners=(c["court_corners"] + rng.normal(0, 3, (4, 2))).tolist(), net_quad=(c["net_quad"] + rng.normal(0, 2, (4, 2))).tolist())
    noise, hidden, missed, far_missed = (5, .5, .1, .25) if hard else (U(1.5, 4), U(.5, .75), U(.02, .12), U(.05, .25))
    if bias:                                                                    # people measured systematically off: shoes, lens, detector habits
        W = W.assign(u=W.u + U(-.3, .3), v=W.v + U(-.35, .35), h=W.h * U(.92, 1.08))
    a, d = cam.picture(W.u.values, W.v.values, 0.); b, _ = cam.picture(W.u.values, W.v.values, W.h.values); w = W.w.values * cam.f / np.maximum(d, .5)
    o = pd.DataFrame(dict(t=W.t.values, x1=a[:, 0] - w / 2, y1=b[:, 1], x2=a[:, 0] + w / 2, y2=a[:, 1], blue=W.blue.values, d=d, far=W.v.values < 9))
    o = o[(o.d > 1) & (o.x2 > 10) & (o.x1 < 1910) & (o.y2 < 1090) & (o.y1 > -60)].reset_index(drop=True); B, d = o[["x1", "y1", "x2", "y2"]].values, o.d.values; seen = rng.random(len(o)) >= np.where(o.far, far_missed, missed)
    for i in o.groupby("t").indices.values():
        q = B[i]; w = np.clip(np.minimum(q[:, None, 2], q[None, :, 2]) - np.maximum(q[:, None, 0], q[None, :, 0]), 0, None); h = np.clip(np.minimum(q[:, None, 3], q[None, :, 3]) - np.maximum(q[:, None, 1], q[None, :, 1]), 0, None)
        covered = (w * h * (d[i][None, :] < d[i][:, None])).max(1) / ((q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])); seen[i] &= ~((covered > hidden) & (rng.random(len(i)) < .85))
    o = o[seen].copy(); n = len(o); o[["x1", "x2"]] += rng.normal(0, noise, (n, 1)); o["y1"] += rng.normal(0, noise, n); o["y2"] += rng.normal(0, noise, n); return o, c


def on_plan(people, view):
    m = view.uv(people[["x1", "y1", "x2", "y2"]].values); s = np.abs(view.px_per_m(np.clip(m[:, 0], -12, 21), np.clip(m[:, 1], -9, 21)))
    W = pd.DataFrame(dict(t=people.t.values, u=m[:, 0], v=m[:, 1], h=(people.y2 - people.y1).values / s, w=(people.x2 - people.x1).values / s, blue=people.blue.values)); return W[W.u.between(-7, 16) & W.v.between(-8, 25) & W.h.between(.5, 3)].reset_index(drop=True)


def read_set(C, s, D, G, official):
    """decodes set s and compares with the hand list: serves right, serves wrong, rallies whose winner is right, score exact."""
    q = [g for g in G if np.searchsorted(ENDS, g["t"], "right") == s]; side = Z.sides(D); t = D.t.values; C = [c for c in C if q[0]["t"] - 12 < c["t1"] < q[-1]["t"] + 12]
    for c in C:
        c["us"] = (c["side"] == "near") == (side[min(np.searchsorted(t, c["t1"]), len(t) - 1)] > 0)
    o = Z.decode(C, 15 if s == 4 else 25, s > 0, score=OFFICIAL[s] if official else None); chain = [C[j] for j in o[0][2]] if o else []; end = o[0][1] if o else (0, 0); us = [(g["side"] == "near") == OURS_NEAR(g["t"]) for g in q]; pair = {}
    win = {g["t"]: us[i + 1] if i + 1 < len(us) else OFFICIAL[s][0] > OFFICIAL[s][1] for i, g in enumerate(q)}
    for i, c in enumerate(chain):
        d = [(abs(g["t"] - c["t1"]), g["t"]) for g in q if g["side"] == c["side"] and abs(g["t"] - c["t1"]) < 11 and g["t"] not in pair.values()]
        if d:
            pair[i] = min(d)[1]
    return np.array([len(pair), len(chain) - len(pair), sum((chain[i + 1]["us"] if i + 1 < len(chain) else end[0] > end[1]) == win[g] for i, g in pair.items()), s > 0 and tuple(end) == OFFICIAL[s]])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--people", default="data/people2fps.csv"); ap.add_argument("--motion", default="data/motion4fps.npy"); ap.add_argument("--calib", default=os.path.join(P, "calib.json"))
    ap.add_argument("--cameras", type=int, default=7, help="simulated cameras in the training"); ap.add_argument("--check", action="store_true"); ap.add_argument("--out", default=Z.TRAIN); a = ap.parse_args()
    G = json.load(open(os.path.join(E, "serves_gt.json"))); rallies = pd.read_csv(os.path.join(E, "rallies_gt.csv")); motion = np.load(a.motion); people = pd.read_csv(a.people); world = on_plan(people, View(a.calib))

    def table(people, calib):
        D = Z.series(people, calib); D = D[D.t < ENDS[-1]].reset_index(drop=True); D["set"] = np.searchsorted(ENDS, D.t.values, "right"); D["y"] = label_frames(D, G, rallies); return D

    def examples(D, every):
        return pd.concat([D[(D.y == "f") | (D.y == "n")], D[D.y == "x"].iloc[::every]])
    tables = [table(people, json.load(open(a.calib)))] + [table(*film(world, s)) for s in range(a.cameras)]; T = pd.concat([examples(D, 2 if i == 0 else 4) for i, D in enumerate(tables)]); print(len(tables), "cameras,", len(T), "examples", flush=True)
    X, y, k = T[Z.FEATS].values.astype(np.float32), np.array(T.y.tolist(), dtype="<U1"), T.set.values; rows = []; part = lambda D, s: D[D.set == s].reset_index(drop=True); hand = lambda s: [g for g in G if np.searchsorted(ENDS, g["t"], "right") == s]; tests = {}
    if a.check:
        tests = {"as it was filmed": tables[0], **{f"simulated camera {i + 1}": table(*film(world, 100 + i, bias=False)) for i in range(4)}, "simulated, poor detector": table(*film(world, 104, hard=True))}
    read = {}
    for s in range(5):                                                          # the candidates of a set always come from a model without that set
        todo = [*tables, *tests.values()]; A = Z.classify(pd.concat([part(D, s).assign(src=i) for i, D in enumerate(todo)]), (X[k != s], y[k != s]))
        for i in range(len(todo)):
            C = Z.candidates(A[A.src == i].reset_index(drop=True), motion)
            if i < len(tables):
                rows += [(s, c["y"], c["f"]) for c in label_candidates(C, hand(s)) if c["y"] >= 0]
            else:
                read[s, i - len(tables)] = C
    F, Y, K = np.array([r[2] for r in rows]), np.array([r[1] for r in rows]), np.array([r[0] for r in rows])
    if not a.check:
        np.savez_compressed(a.out, frames=X.astype(np.float16), frame_y=y, frame_set=k.astype(np.int8), cands=F.astype(np.float32), cand_y=Y.astype(np.int8), cand_set=K.astype(np.int8)); print("written", a.out, round(os.path.getsize(a.out) / 1e6, 1), "MB"); return
    print("every set read by a model that never saw it;", len(G), "serves")
    for i, (n, D) in enumerate(tests.items()):
        for official in (False, True):
            r = sum(read_set(Z.calibrate([dict(c) for c in read[s, i]], (F[K != s], Y[K != s])), s, D, G, official) for s in range(5))
            print(f"  {n:26s} {'official score known' if official else 'from the video alone':22s} serves right {r[0]:3d}, wrong {r[1]:2d}; point winner right in {r[2]:3d} rallies; score exact in {r[3]} of the 4 whole sets", flush=True)


if __name__ == "__main__":
    main()
