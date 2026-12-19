"""Who served each rally? For every rally in data/rallies.csv, look at frames in the last seconds before
the ball reaches the net and find a person standing BEHIND an end line (the server). Their shirt colour
tells the team (blue = us). Output: data/rally_servers.csv with one row per rally.

Why this works without the ball: in volleyball only the server stands behind the end line when a rally
starts, and the team that serves rally k+1 won rally k. So the server sequence gives the whole score."""
import csv, glob, json, os, subprocess, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vstats  # noqa: E402  (path shims for Windows)
from ultralytics import YOLO

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
calib = json.load(open(os.path.join(P, "calib.json")))
video = os.path.join(P, "data", "game.f614.mp4")
rallies = list(csv.DictReader(open(os.path.join(P, "data", "rallies.csv"))))
model = YOLO(os.path.join(P, "yolo11s.pt"))
cap = cv2.VideoCapture(video)
near_y, far_y = calib["near_baseline_y"], calib["far_baseline_y"]
cc = calib["court_corners"]                 # near-left, near-right, far-right, far-left
blue_lo, blue_hi = np.array([95, 80, 40]), np.array([130, 255, 255])

def blue_frac(img, b):
    x1, y1, x2, y2 = map(int, b)
    h = y2 - y1
    t = img[max(0, y1 + int(0.2 * h)):y1 + int(0.5 * h), max(0, x1):x2]   # torso
    if t.size == 0:
        return 0.0
    hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV)
    return float(cv2.inRange(hsv, blue_lo, blue_hi).mean() / 255)

out = []
for r in rallies:
    s = float(r["start"])
    near, far = [], []
    for dt in (-11, -9, -7, -5, -4, -3, -2):   # the server stands behind the line 4-10 s before the ball reaches the net
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, s + dt) * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        res = model.predict(fr, classes=[0], conf=0.3, imgsz=1280, verbose=False)[0]
        for b in res.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = b
            cx, foot = (x1 + x2) / 2, y2
            if foot > near_y - 5:                     # anywhere across the frame: servers stand far out to the corners
                near.append(blue_frac(fr, b))
            elif foot < far_y - 4 and cc[3][0] - 60 < cx < cc[2][0] + 60 and 35 < (y2 - y1) < 120 and foot > far_y - 60:
                # far server: a full-size player just behind the far line (not the bench / crowd further back)
                far.append(blue_frac(fr, b))
    # near detection is reliable; far is the fallback (the far line is crowded with bench and staff)
    side = "near" if len(near) >= 2 else ("far" if far else "?")
    vals = near if side == "near" else far
    team = "?" if not vals else ("US" if np.median(vals) > 0.15 else "THEM")
    out.append(dict(i=r["i"], start=s, side=side, team=team, n_near=len(near), n_far=len(far),
                    blue=round(float(np.median(vals)), 2) if vals else ""))
    print(out[-1], flush=True)
with open(os.path.join(P, "data", "rally_servers.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("saved data/rally_servers.csv")
