"""zoom_tune.py - find the best zoom settings (zoom.ZoomConfig) against hand-checked moments.

    python tools/zoom_tune.py eval/zoom_gt_set1.json --fps 15 --out zoom_tune.csv

For every window in the ground-truth file the 4K frames are decoded once (ffmpeg), then
each configuration is scored on:
  recall_blue  - of the Ramat Aviv players who jumped with arms up at the net (by hand), how many
                 the detector shows with arms up at the net in at least one frame of the window
  recall_opp   - same for the Netanya side
  people_net   - mean number of people detected in the net band per frame (more = fewer people lost
                 in overlaps; a real net scene has 5-8)
  ball         - fraction of frames with a ball, and the fraction of those that are consistent
                 with their neighbours (a smooth path) - a rough precision without ball labels
  sec_frame    - CPU seconds per frame
To keep it fast, raw detections are cached per GEOMETRY (tile, overlap, model iou) at the lowest
confidence, and the cheap knobs (conf, dup_kp) are re-applied on the cache.
"""
import argparse, csv, glob, itertools, json, os, subprocess, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vstats as V   # noqa: E402  (also installs the pathlib shims)
import zoom as Z     # noqa: E402


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def load_frames(video, t0, t1, fps, cache):
    import cv2
    os.makedirs(cache, exist_ok=True)
    pat = os.path.join(cache, f"{t0:.2f}_%04d.jpg")
    if not glob.glob(os.path.join(cache, f"{t0:.2f}_*.jpg")):
        subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-ss", str(t0), "-t", str(t1 - t0), "-i", video,
                        "-vf", f"fps={fps}", "-q:v", "2", pat], check=True)
    files = sorted(glob.glob(os.path.join(cache, f"{t0:.2f}_*.jpg")))
    return [cv2.imread(f) for f in files]


def blue_arms_up_at_net(dets, hi, band, prof, s):
    """count Ramat Aviv / opponent people in the band with a wrist above the head."""
    blue = opp = 0; in_band = 0
    x1, y1, x2, y2 = band
    for b, c, k, _ in dets:
        cx = (b[0] + b[2]) / 2
        if not (x1 <= cx <= x2 and y1 <= b[3] <= y2 + 40):
            continue
        in_band += 1
        wr = [k[i] for i in (V.LWR, V.RWR) if k[i][2] > 0.3]
        head = k[V.NOSE][1] if k[V.NOSE][2] > 0.3 else b[1] + 0.1 * (b[3] - b[1])
        up = bool(wr) and min(w[1] for w in wr) < head
        if not up:
            continue
        torso, _, _ = V.body_regions(k * [s, s, 1], b * s)
        is_blue = V.hsv_frac(V.crop(hi, *torso), *prof["shirt_hsv"]) > 0.25
        blue += is_blue; opp += not is_blue
    return blue, opp, in_band


def ball_consistency(pts):
    """pts: list of (x, y) or None per frame. Fraction of detections within 40 px of the line
    through their nearest detected neighbours (1.0 when too few points to judge)."""
    idx = [i for i, p in enumerate(pts) if p is not None]
    ok = tot = 0
    for a, b, c in zip(idx, idx[1:], idx[2:]):
        if c - a > 6:
            continue
        pa, pb, pc = np.array(pts[a]), np.array(pts[b]), np.array(pts[c])
        pred = pa + (pc - pa) * (b - a) / (c - a)
        tot += 1; ok += np.hypot(*(pb - pred)) < 40
    return ok / tot if tot else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt"); ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--pose-model", default="yolo11s-pose.pt"); ap.add_argument("--ball-model", default="yolo11s.pt")
    ap.add_argument("--tiles", default="0,640,960,1280", help="tile sizes in 4K px; 0 = full frame only")
    ap.add_argument("--overlaps", default="0.2,0.35"); ap.add_argument("--ious", default="0.7,0.85")
    ap.add_argument("--confs", default="0.1,0.15,0.25"); ap.add_argument("--dup-kps", default="0.08,0.12,0.2")
    ap.add_argument("--ball-wins", default="0,120,160,240", help="ball window in 1080p px; 0 = full frame each frame")
    ap.add_argument("--cache", default="data/zoom_cache"); ap.add_argument("--out", default="zoom_tune.csv")
    a = ap.parse_args()
    from ultralytics import YOLO
    import cv2
    G = json.load(open(a.gt)); calib = json.load(open(G["calib"])); prof = V.load_profile(None)
    band = Z.band_from_calib(calib)
    print("net band (1080p):", band)
    W = []
    for w in G["windows"]:
        hi = load_frames(G["video_hi"], w["t0"], w["t1"], a.fps, a.cache)
        W.append((w, hi, [cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_AREA) for f in hi]))
        print(f"{w['what']}: {len(hi)} frames")
    s = W[0][1][0].shape[1] / 1920
    pose = YOLO(a.pose_model)
    rows = []
    fl = lambda x: [float(v) for v in x.split(",")]
    # ---------------- people: geometry runs (cached), then cheap knobs
    for T, ov, iou in itertools.product([int(v) for v in fl(a.tiles)], fl(a.overlaps), fl(a.ious)):
        if T == 0 and ov != fl(a.overlaps)[0]:
            continue
        cfg = Z.ZoomConfig(hi_scale=s, band=band, tile=max(T, 64), overlap=ov, conf=min(fl(a.confs)), iou=iou,
                           tile_imgsz=640 if T in (0, 640) else 640)
        zm = Z.Zoomer(pose, cfg=cfg)
        t_start = time.time(); nfr = 0; raw = []
        for w, HI, LO in W:
            per = []
            for hi, lo in zip(HI, LO):
                full = pose.predict(lo, classes=[0], conf=cfg.conf, iou=iou, imgsz=1280, verbose=False)[0]
                if T == 0:
                    d = Z._people_from_result(full)
                else:
                    cfg_all = Z.ZoomConfig(**{**Z.config_dict(cfg), "dup_kp": 0.0, "dup_iou": 1.01})
                    zm.cfg = cfg_all          # no merging yet: keep everything for the cheap knobs
                    d = zm.people(hi, lo, full_result=full)
                per.append(d); nfr += 1
            raw.append(per)
        spf = (time.time() - t_start) / max(1, nfr)
        for conf, dk in itertools.product(fl(a.confs), fl(a.dup_kps)):
            if T == 0 and dk != fl(a.dup_kps)[0]:
                continue
            cfg2 = Z.ZoomConfig(**{**Z.config_dict(cfg), "conf": conf, "dup_kp": dk})
            rb = ro = 0; eb = eo = 0; pn = []
            for (w, HI, LO), per in zip(W, raw):
                mb = mo = 0
                for hi, d in zip(HI, per):
                    d = [x for x in d if x[1] >= conf]
                    if T == 0:      # full frame only: ultralytics NMS already done
                        m = d
                    else:
                        m = Z.merge(d, cfg2)
                    b_, o_, n_ = blue_arms_up_at_net(m, hi, band, prof, s)
                    mb, mo = max(mb, b_), max(mo, o_); pn.append(n_)
                rb += min(mb, w["blue"]); eb += w["blue"]; ro += min(mo, w["opp"]); eo += w["opp"]
            rows.append(dict(kind="people", tile=T, overlap=ov if T else "", iou=iou, conf=conf,
                             dup_kp=dk if T else "", recall_blue=round(rb / eb, 3), recall_opp=round(ro / eo, 3),
                             people_net=round(float(np.mean(pn)), 2), sec_frame=round(spf, 2)))
            print(rows[-1], flush=True)
    # ---------------- ball
    ballm = YOLO(a.ball_model)
    for bw in [int(v) for v in fl(a.ball_wins)]:
        t_start = time.time(); nfr = 0; found = 0; cons = []
        for w, HI, LO in W:
            zm = Z.Zoomer(pose, ballm, Z.ZoomConfig(hi_scale=s, band=band, ball_win=max(bw, 1),
                                                    ball_lost=0 if bw == 0 else 6))
            pts = []
            for hi, lo in zip(HI, LO):
                r = zm.ball(hi, lo); nfr += 1
                pts.append(None if r is None else (r[0], r[1])); found += r is not None
            cons.append(ball_consistency(pts))
        rows.append(dict(kind="ball", ball_win=bw, ball_found=round(found / nfr, 3),
                         ball_consistent=round(float(np.mean(cons)), 3), sec_frame=round((time.time() - t_start) / nfr, 2)))
        print(rows[-1], flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    best = max((r for r in rows if r["kind"] == "people"),
               key=lambda r: (r["recall_blue"] + 0.5 * r["recall_opp"], -r["sec_frame"]))
    print("BEST people:", best)
    print("saved", a.out)


if __name__ == "__main__":
    main()
