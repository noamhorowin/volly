"""auto_people.py - everyone on court, twice a second, over the whole match (input of auto_serves.py).

    python auto_people.py --out data/people2fps.csv --start 0 --end 7600

A person detector gives a box for everyone in the 1080p video; each box is stored with the share of our shirt
colour, of the opponents' black, of white and of yellow (liberos). Works in one-minute blocks and is resumable:
blocks already in <out>.done are skipped. About 0.15 s per frame on the integrated Intel GPU.
"""
import argparse, csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vstats as V                                   # noqa: E402
from tools.action_scan import frames                 # noqa: E402

COLS = ["t", "conf", "x1", "y1", "x2", "y2", "blue", "black", "white", "yellow"]


def ov_model(pt, w, h):
    """OpenVINO export of a .pt model for a fixed input size (built once)."""
    from ultralytics import YOLO
    d = pt[:-3] + f"_{w}x{h}_openvino_model"
    if not os.path.isdir(d):
        os.replace(YOLO(pt).export(format="openvino", imgsz=(h, w), half=True), d)
    return d


OURS = [100, 130, 90, 35]                       # our shirt: hue from, to, least saturation, least brightness; calib.json "ours_hsv"


def shirt_colors(img, b):
    import cv2
    x1, y1, x2, y2 = b; bw, bh = x2 - x1, y2 - y1
    c = V.crop(img, x1 + .25 * bw, y1 + .2 * bh, x2 - .25 * bw, y1 + .5 * bh)
    if c is None or c.size == 0:
        return 0., 0., 0., 0.
    q = cv2.cvtColor(c, cv2.COLOR_BGR2HSV); H, S, Vv = q[..., 0], q[..., 1], q[..., 2]
    return (float(((H > OURS[0]) & (H < OURS[1]) & (S > OURS[2]) & (Vv > OURS[3])).mean()), float((Vv < 60).mean()),
            float(((S < 70) & (Vv > 150)).mean()), float(((H > 20) & (H < 35) & (S > 130) & (Vv > 130)).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/game.f614.mp4")
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float, default=7620)
    ap.add_argument("--model", default="yolo11s.pt"); ap.add_argument("--device", default="intel:gpu")
    ap.add_argument("--fps", type=float, default=2); ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--calib", default="calib.json"); ap.add_argument("--out", default="data/people2fps.csv")
    a = ap.parse_args(); from view import View; OURS[:] = View(a.calib).ours
    import logging
    from ultralytics import YOLO
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    X, Y, CW, CH, w, h = 0, 120, 1920, 960, 1280, 640; s = w / CW
    m = YOLO(ov_model(a.model, w, h) if a.device.startswith("intel") else a.model, task="detect")
    log = a.out + ".done"; done = set(open(log).read().split()) if os.path.exists(log) else set()
    new = not os.path.exists(a.out); f = open(a.out, "a", newline=""); wr = csv.writer(f)
    if new:
        wr.writerow(COLS)
    T0 = time.time(); nf = 0; ff = V.ffmpeg_exe()
    for b0 in np.arange(a.start // 60 * 60, a.end, 60):
        if str(int(b0)) in done:
            continue
        rows = []
        for t, img in frames(ff, a.video, b0, min(60, a.end - b0), a.fps, (X, Y, CW, CH), w, h):
            nf += 1
            r = m.predict(img, conf=a.conf, classes=[0], imgsz=(h, w), iou=.8, device=a.device or None, verbose=False)[0]
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                rows.append([f"{t:.2f}", f"{c:.2f}", *[f"{v:.0f}" for v in (b[0]/s+X, b[1]/s+Y, b[2]/s+X, b[3]/s+Y)],
                             *[f"{v:.2f}" for v in shirt_colors(img, b)]])
        wr.writerows(rows); f.flush(); open(log, "a").write(f"{int(b0)}\n")
        print(f"minute {int(b0//60)}: {len(rows)} boxes, {(time.time()-T0)/max(nf,1):.2f} s/frame", flush=True)


if __name__ == "__main__":
    main()
