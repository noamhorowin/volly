"""Print the per-frame features events uses, for one player's tracks in a time window.
python tools/debug_player.py tracks_set1.csv player_tracks_set1.csv 5 760 860"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vstats

tr, pt, num, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
calib = json.load(open("calib.json"))
d = pd.read_csv(tr, dtype={"ocr": str})
P = pd.read_csv(pt, dtype={"number": str})
tids = P[P.number == num].tid
fps = 1 / np.median(np.diff(d.drop_duplicates("frame").t))
p = vstats.player_features(d[d.tid.isin(tids)], calib, fps)
p = p[(p.t >= t0) & (p.t <= t1)]
h = (p.y2 - p.y1).median()
print("frames", len(p), "median box h", round(h, 1), "net_px", round(150 * h / 200, 1))
pd.set_option("display.width", 200)
print(p[["t", "tid", "y2", "floor_y", "jump", "arms_up", "both_up", "net_dist"]].round(2).to_string())
