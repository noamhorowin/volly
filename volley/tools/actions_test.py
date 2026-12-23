"""actions_test.py - try a volleyball action detector (classes block/defense/serve/set/spike) on
moments of the match that were checked by hand.

    python tools/actions_test.py eval/actions_gt_set1.json --model models/vv_actions_yv8m.pt

For every moment, frames are cut from the 4K file; the model looks at (a) the whole frame in 1080p
and (b) the net band cut out of the 4K frame. Prints, per view and confidence threshold, whether the
expected action was found on the right team at the right place, and what else was reported there.
"""
import argparse, collections, csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vstats as V                                  # noqa: E402
import zoom as Z                                    # noqa: E402
from tools.zoom_tune import load_frames             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt"); ap.add_argument("--model", default="models/vv_actions_yv8m.pt")
    ap.add_argument("--fps", type=float, default=10); ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--cache", default="data/act_cache"); ap.add_argument("--out", default="actions_test.csv")
    a = ap.parse_args()
    import cv2, time
    from ultralytics import YOLO
    G = json.load(open(a.gt)); calib = json.load(open(G["calib"])); prof = V.load_profile(None)
    X1, Y1, X2, Y2 = Z.band_from_calib(calib)
    m = YOLO(a.model); rows = []; t0 = time.time(); nf = 0
    for w in G["windows"]:
        for k, hi in enumerate(load_frames(G["video_hi"], w["t0"], w["t1"], a.fps, a.cache)):
            s = hi.shape[1] / 1920; t = w["t0"] + k / a.fps; nf += 1
            lo = cv2.resize(hi, (1920, 1080), interpolation=cv2.INTER_AREA)
            band = hi[int(Y1 * s):int(Y2 * s), int(X1 * s):int(X2 * s)]
            for view, img, sx, ox, oy in (("full", lo, 1.0, 0, 0), ("band", band, s, X1, Y1)):
                r = m.predict(img, conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
                for b, c, k_ in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.int().cpu().numpy()):
                    b = b / sx + [ox, oy, ox, oy]
                    h = b[3] - b[1]; w_ = b[2] - b[0]
                    tc = V.crop(hi, *[v * s for v in (b[0] + .2 * w_, b[1] + .25 * h, b[2] - .2 * w_, b[1] + .6 * h)])
                    rows.append(dict(what=w["what"], view=view, t=round(t, 2), cls=m.names[int(k_)], conf=round(float(c), 2),
                                     team="us" if V.hsv_frac(tc, *prof["shirt_hsv"]) > .25 else "them",
                                     x=round(float(b[0] + b[2]) / 2), y=round(float(b[3])), h=round(float(h))))
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["what"]); wr.writeheader(); wr.writerows(rows)
    print(f"{nf} frames, {(time.time()-t0)/max(1,nf):.2f} s/frame (both views)")
    for w in G["windows"]:
        print(f"\n{w['what']}  expect us={w['us']} them={w['them']}")
        for view in ("full", "band"):
            c = collections.defaultdict(list)
            for r in rows:
                if r["what"] == w["what"] and r["view"] == view:
                    c[(r["team"], r["cls"])].append(r["conf"])
            print("  ", view, {f"{k[0]}:{k[1]}": f"n{len(v)} max{max(v):.2f}" for k, v in sorted(c.items(), key=lambda x: -max(x[1]))})


if __name__ == "__main__":
    main()
