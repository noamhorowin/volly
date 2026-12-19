"""ball.py with its DEFAULT parameters (nothing tuned on this data) scored on held-out test videos."""
import json, sys, os, time, numpy as np, cv2
sys.path.insert(0, "/home/claude/volley"); import ball as B
import eval_actions as E
plan = json.load(open("/tmp/vd_plan_ball.json"))
tp = fp = fn = 0; ncand = []
t0 = time.time()
for v, s in plan["test"]:
    fr = [cv2.imread(f"/tmp/vd/{v}/{s}/{f}.jpg", cv2.IMREAD_GRAYSCALE) for f in range(s - 20, s + 21)]
    gt = E.gt_ball(v, s); cands = []
    for i in range(2, len(fr)):
        if any(x is None for x in fr[i-2:i+1]): continue
        c = B.candidates(fr[i-2], fr[i-1], fr[i]); ncand.append(len(c))
        cands.append((s - 20 + i, c[:60]))
    pred = B.best_per_frame(B.link(cands))
    for f in range(s - 18, s + 21):
        g, p = gt.get(f), pred.get(f)
        if p and g and np.hypot(p[0]-g[0], p[1]-g[1]) <= 15: tp += 1
        else:
            fp += bool(p); fn += bool(g)
pr = tp/(tp+fp) if tp+fp else 0; rc = tp/(tp+fn) if tp+fn else 0
print(f"test sequences: {len(plan['test'])}, frames with ball: {tp+fn}")
print(f"precision {pr:.2f}  recall {rc:.2f}  F1 {2*pr*rc/(pr+rc+1e-9):.2f}   (candidates/frame median {int(np.median(ncand))}, {time.time()-t0:.0f}s)")
