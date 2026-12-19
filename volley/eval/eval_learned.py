"""Learned variant: same pose + ball signals, but a small classifier learns the boundaries.
Trained ONLY on TUNE videos, scored once on TEST videos (different matches)."""
import json, numpy as np
from collections import Counter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import eval_actions as E

CL = E.CLASSES


def seq_feats(v, s, pose, ball):
    X, y = [], []
    for pid, track in E.gt_players(v, s).items():
        lab = track.pop("label")
        rows = []
        for f in range(s - 5, s + 5):
            if f not in track or (v, s, f) not in pose:
                rows.append(None); continue
            B, K = pose[(v, s, f)]
            if not len(B):
                rows.append(None); continue
            j = int(np.argmax([E.iou(track[f], b) for b in B]))
            rows.append((track[f], K[j]) if E.iou(track[f], B[j]) >= 0.3 else None)
        ok = [r for r in rows if r is not None]
        if len(ok) < 3:
            continue
        H = np.median([b[3] - b[1] for b, _ in ok])
        x0, y0 = np.median([(b[0] + b[2]) / 2 for b, _ in ok]), np.median([b[3] for b, _ in ok])
        per = []
        for i, r in enumerate(rows):
            if r is None:
                per.append([np.nan] * 12); continue
            b, k = r
            head = k[0][1] if k[0][2] > 0.3 else b[1] + 0.08 * H
            sh = (k[5][1] + k[6][1]) / 2; hip = (k[11][1] + k[12][1]) / 2
            ank = max(k[15][1], k[16][1])
            f = s - 5 + i
            if f in ball:
                bd = min(np.hypot(ball[f][0] - k[w][0], ball[f][1] - k[w][1]) for w in (9, 10)) / H
                by = (ball[f][1] - head) / H
            else:
                bd, by = np.nan, np.nan
            per.append([(y0 - ank) / H, (head - k[9][1]) / H, (head - k[10][1]) / H,
                        (sh - min(k[9][1], k[10][1])) / H, (max(k[9][1], k[10][1]) - hip) / H,
                        abs(k[9][0] - k[10][0]) / H, (b[2] - b[0]) / (b[3] - b[1]),
                        ((b[0] + b[2]) / 2 - x0) / H, bd, by, (hip - head) / H, b[3] / 720])
        P = np.array(per, dtype=float)
        feat = np.concatenate([np.nanmax(P, 0), np.nanmin(P, 0), np.nanmean(P, 0), P[5] if not np.isnan(P[5]).all() else np.nanmean(P, 0)])
        X.append(feat); y.append(lab)
    return X, y


def main():
    plan = json.load(open("/tmp/vd_plan_action.json"))
    pose = E.run_pose(plan)
    D = {}
    for sp in plan:
        X, y = [], []
        for v, s in plan[sp]:
            a, b = seq_feats(v, s, pose, E.gt_ball(v, s)); X += a; y += b
        D[sp] = (np.array(X), np.array(y))
    Xtr, ytr = D["tune"]; Xte, yte = D["test"]
    w = Counter(ytr); sw = np.array([len(ytr) / (len(w) * w[c]) for c in ytr])
    clf = HistGradientBoostingClassifier(max_depth=4, max_iter=200, learning_rate=0.05,
                                         l2_regularization=1.0, random_state=0)
    clf.fit(Xtr, ytr, sample_weight=sw)
    out = {}
    for name, (X, y) in [("tune(train)", (Xtr, ytr)), ("test(held-out)", (Xte, yte))]:
        p = clf.predict(X)
        out[name] = dict(macro_f1_4actions=round(f1_score(y, p, labels=CL[:4], average="macro"), 3),
                         report=classification_report(y, p, labels=CL, zero_division=0, output_dict=True))
    p = clf.predict(Xte)
    cm = confusion_matrix(yte, p, labels=CL)
    print("train macro-F1:", out["tune(train)"]["macro_f1_4actions"], " test macro-F1:", out["test(held-out)"]["macro_f1_4actions"])
    print(classification_report(yte, p, labels=CL, zero_division=0))
    print("confusion (rows=truth, cols=pred):", CL); print(cm)
    json.dump(dict(train=out["tune(train)"]["macro_f1_4actions"], test=out["test(held-out)"]["macro_f1_4actions"],
                   test_report=out["test(held-out)"]["report"], confusion=cm.tolist(), labels=CL),
              open("/home/claude/eval/learned_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
