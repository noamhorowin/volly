"""Held-out evaluation of the vstats action rules on the Volleyball Dataset.

Protocol (to avoid overfitting):
  * splits are by MATCH VIDEO (official split): TUNE = train+val videos, TEST = test videos.
  * the only free parameters (jump threshold J, ball-to-hand radius R) are chosen on TUNE by grid search.
  * TEST is scored once with the frozen parameters; we report both, so the gap is visible.
  * baselines: majority class, and the same rules WITHOUT the ball (to see what the ball adds).
Ground truth: per-player action labels (spiking / blocking / setting / digging / other) and
human ball positions (Perez et al. 2022). Pose: YOLO11n-pose, untouched (no training on this data).
"""
import os, json, pickle, itertools
import numpy as np
from collections import Counter, defaultdict

TRACK = "/tmp/ds/b/volleyball_tracking_annotation"
BALL = "/tmp/ds/a/volleyball_ball_annotation"
VD = "/tmp/vd"
CLASSES = ["spiking", "blocking", "setting", "digging", "other"]


def gt_players(v, s):
    rows = defaultdict(dict)
    for l in open(f"{TRACK}/{v}/{s}/{s}.txt"):
        p = l.split()
        if len(p) < 10:
            continue
        pid, x1, y1, x2, y2, f, lost = int(p[0]), *map(float, p[1:5]), int(p[5]), int(p[6])
        if not lost:
            rows[pid][f] = (x1, y1, x2, y2)
        rows[pid]["label"] = p[9] if p[9] in CLASSES[:4] else "other"
    return rows


def gt_ball(v, s):
    p = f"{BALL}/{v}/{s}.txt"
    if not os.path.exists(p):
        return {}
    out = {}
    for i, l in enumerate(open(p)):
        x, y = map(float, l.split()[:2])
        if x or y:
            out[s - 20 + i] = (x, y)
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def run_pose(plan):
    cache = "/tmp/vd_pose.pkl"
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    from ultralytics import YOLO
    m = YOLO("/tmp/yolo11n-pose.pt")
    out = {}
    for split in plan:
        for v, s in plan[split]:
            for f in range(s - 5, s + 5):
                p = f"{VD}/{v}/{s}/{f}.jpg"
                if not os.path.exists(p):
                    continue
                r = m.predict(p, imgsz=1280, conf=0.2, verbose=False)[0]
                out[(v, s, f)] = (r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy())
    pickle.dump(out, open(cache, "wb"))
    return out


def features(v, s, pose, ball):
    """per GT player: the same signals vstats uses (jump, arms up/both/low, ball near hand)."""
    feats = []
    for pid, track in gt_players(v, s).items():
        lab = track.pop("label")
        seq = []
        for f in range(s - 5, s + 5):
            if f not in track or (v, s, f) not in pose:
                continue
            B, K = pose[(v, s, f)]
            if not len(B):
                continue
            j = int(np.argmax([iou(track[f], b) for b in B]))
            if iou(track[f], B[j]) < 0.3:
                continue
            seq.append((f, track[f], K[j]))
        if len(seq) < 3:
            feats.append(dict(label=lab, matched=False)); continue
        H = np.median([b[3] - b[1] for _, b, _ in seq])
        ank = [max(k[15][1], k[16][1]) if min(k[15][2], k[16][2]) > 0.3 else b[3] for _, b, k in seq]
        base = np.percentile(ank, 80)
        jump = max(0.0, (base - min(ank)) / H)
        up = both = low = 0
        near = {0.2: False, 0.3: False, 0.45: False, 0.6: False}
        for (f, b, k), a in zip(seq, ank):
            head = k[0][1] if k[0][2] > 0.3 else b[1] + 0.08 * H
            wr = [(k[9][0], k[9][1]), (k[10][0], k[10][1])]
            up |= min(k[9][1], k[10][1]) < head
            both |= (k[9][1] < head) and (k[10][1] < head)
            low |= max(k[9][1], k[10][1]) > min(k[11][1], k[12][1]) - 0.05 * H
            if f in ball:
                d = min(np.hypot(ball[f][0] - x, ball[f][1] - y) for x, y in wr)
                for r in near:
                    near[r] |= d < r * H
        feats.append(dict(label=lab, matched=True, jump=jump, up=up, both=both, low=low, near=near))
    return feats


def classify(ft, J, R, use_ball=True):
    if not ft["matched"]:
        return "other"
    nb = (lambda r: ft["near"][r]) if use_ball else (lambda r: True)
    if ft["jump"] > J and ft["both"] and not (use_ball and ft["near"][0.2]):
        return "blocking"
    if ft["jump"] > J and ft["up"] and nb(R):
        return "spiking"
    if ft["jump"] <= J and ft["both"] and nb(R):
        return "setting"
    if ft["jump"] <= J and ft["low"] and nb(R):
        return "digging"
    return "other"


def scores(F, J, R, use_ball=True):
    y = [f["label"] for f in F]; p = [classify(f, J, R, use_ball) for f in F]
    per = {}
    for c in CLASSES[:4]:
        tp = sum(a == c and b == c for a, b in zip(y, p)); fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        per[c] = dict(n=sum(a == c for a in y), precision=round(pr, 2), recall=round(rc, 2),
                      f1=round(2 * pr * rc / (pr + rc), 2) if pr + rc else 0)
    macro = np.mean([per[c]["f1"] for c in per])
    conf = Counter(zip(y, p))
    return macro, per, conf


def main():
    plan = json.load(open("/tmp/vd_plan_action.json"))
    pose = run_pose(plan)
    F = {sp: [x for v, s in plan[sp] for x in features(v, s, pose, gt_ball(v, s))] for sp in plan}
    for sp in F:
        F[sp] = [f for f in F[sp] if f["label"] != "other" or np.random.RandomState(len(f)).rand() < 1.0]
    grid = list(itertools.product([0.04, 0.06, 0.09, 0.12, 0.15, 0.2], [0.2, 0.3, 0.45, 0.6]))
    best = max(grid, key=lambda g: scores(F["tune"], *g)[0])
    res = {}
    for sp in ["tune", "test"]:
        m, per, conf = scores(F[sp], *best)
        mb, perb, _ = scores(F[sp], *best, use_ball=False)
        lab = Counter(f["label"] for f in F[sp])
        res[sp] = dict(players=len(F[sp]), matched=round(np.mean([f["matched"] for f in F[sp]]), 2),
                       labels=dict(lab), macro_f1=round(m, 3), macro_f1_no_ball=round(mb, 3), per_class=per,
                       confusion={f"{a}->{b}": n for (a, b), n in conf.most_common() if a != b and a != "other"}
                       )
    # majority baseline predicts 'other' for all -> macro F1 over 4 actions = 0
    res["chosen_params"] = dict(jump_threshold=best[0], ball_radius_body_heights=best[1])
    print(json.dumps(res, indent=1))
    json.dump(res, open("/home/claude/eval/action_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
