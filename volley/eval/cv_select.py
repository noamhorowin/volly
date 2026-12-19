"""Pick model capacity by cross-validation INSIDE the tune videos (GroupKFold by video),
then score the chosen model once on the untouched test videos."""
import json, numpy as np
from collections import Counter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import eval_actions as E, eval_learned as L
plan = json.load(open("/tmp/vd_plan_action.json")); pose = E.run_pose(plan)
def build(sp):
    X, y, g = [], [], []
    for v, s in plan[sp]:
        a, b = L.seq_feats(v, s, pose, E.gt_ball(v, s)); X += a; y += b; g += [v] * len(a)
    return np.array(X), np.array(y), np.array(g)
Xtr, ytr, gtr = build("tune"); Xte, yte, _ = build("test")
def sw(y):
    w = Counter(y); return np.array([len(y) / (len(w) * w[c]) for c in y])
cands = {"big": dict(max_depth=4, max_iter=200, min_samples_leaf=20, l2_regularization=1.0),
         "medium": dict(max_depth=3, max_iter=100, min_samples_leaf=40, l2_regularization=3.0),
         "small": dict(max_depth=2, max_iter=60, min_samples_leaf=80, l2_regularization=10.0)}
cv = {}
for name, hp in cands.items():
    sc = []
    for tr, va in GroupKFold(5).split(Xtr, ytr, gtr):
        m = HistGradientBoostingClassifier(learning_rate=0.05, random_state=0, **hp).fit(Xtr[tr], ytr[tr], sample_weight=sw(ytr[tr]))
        sc.append(f1_score(ytr[va], m.predict(Xtr[va]), labels=E.CLASSES[:4], average="macro"))
    cv[name] = round(float(np.mean(sc)), 3)
best = max(cv, key=cv.get)
m = HistGradientBoostingClassifier(learning_rate=0.05, random_state=0, **cands[best]).fit(Xtr, ytr, sample_weight=sw(ytr))
p = m.predict(Xte)
print("CV macro-F1 on tune videos:", cv, "-> chosen:", best)
print("train macro-F1:", round(f1_score(ytr, m.predict(Xtr), labels=E.CLASSES[:4], average="macro"), 3),
      " TEST (held-out videos) macro-F1:", round(f1_score(yte, p, labels=E.CLASSES[:4], average="macro"), 3))
print(classification_report(yte, p, labels=E.CLASSES, zero_division=0))
print(confusion_matrix(yte, p, labels=E.CLASSES))
