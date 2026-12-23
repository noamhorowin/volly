#!/usr/bin/env python3
"""
vstats - per-player volleyball stats from a single match video.

Pipeline (each stage writes a file, so stages can be re-run separately):
  1. download   : YouTube -> match.mp4                         (yt-dlp)
  2. calibrate  : click net, end lines, our side once           -> calib.json
  3. track      : people + pose + ball, per frame              -> tracks.csv, ball.csv
                  (YOLO11-pose + ByteTrack, YOLO11 ball)
  4. identify   : which tracks are the chosen player           -> player_tracks.csv
                  (team shirt colour, jersey-number OCR votes,
                   shorts/shoe colours, relative height)
  5. events     : attack / block / reception / dig candidates  -> events.csv + clips/
                  (jump + arm pose + ball contact + net side,
                   point winner counted from the video - scoreboard ignored)
  6. review     : HTML page of every clip; fix labels in events.csv
  7. report     : final stats from the reviewed events.csv

Auto-detection gives candidates; the 1-click review step is what makes
the numbers trustworthy.
"""
import argparse, json, math, os, subprocess, sys
from collections import Counter, defaultdict

import numpy as np
import pathlib

# ultralytics looks for a .git folder in every parent of its install path; a folder it may not read
# (e.g. C:\Users\<you>\.git locked by a sandbox) raises PermissionError and kills the import.
# Treat "can't look" as "not there".
_exists = pathlib.Path.exists
def _safe_exists(self, *a, **k):
    try:
        return _exists(self, *a, **k)
    except PermissionError:
        return False
pathlib.Path.exists = _safe_exists

# Some Python wrappers replace os.mkdir with a 1-2 argument version, which breaks pathlib.mkdir on
# Python 3.10 (it passes 3). Route Path.mkdir through os.makedirs instead - same result.
def _mkdir(self, mode=0o777, parents=False, exist_ok=False):
    if parents:
        os.makedirs(self, exist_ok=exist_ok)
    else:
        if exist_ok and os.path.isdir(self):
            return
        os.mkdir(self)
pathlib.Path.mkdir = _mkdir

# --------------------------------------------------------------------------
# player profile (edit or pass --profile json)
# --------------------------------------------------------------------------
DEFAULT_PROFILE = {
    "team_name": "Ramat Aviv",
    "shirt_hsv": [[95, 80, 40], [130, 255, 255]],   # blue shirt range (OpenCV HSV)
    "number": "5",
    "shorts_hsv": [[0, 0, 0], [180, 255, 70]],     # black shorts
    "shoes_hsv": [[130, 60, 80], [175, 255, 255]],  # pink/purple shoes
    "height_rank": "tall",                         # middle blocker: tall vs teammates
    "position": "middle",
}

def ffmpeg_exe():
    """system ffmpeg if installed, else the binary bundled with the imageio-ffmpeg package."""
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found: install it, or  pip install imageio-ffmpeg")

def hsv_frac(img_bgr, lo, hi):
    import cv2
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return float(m.mean() / 255.0)

def crop(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    x1, x2 = int(max(0, min(x1, x2))), int(min(w, max(x1, x2)))
    y1, y2 = int(max(0, min(y1, y2))), int(min(h, max(y1, y2)))
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None
    return frame[y1:y2, x1:x2]

# COCO keypoint indices
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN, LAN, RAN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16

def body_regions(kp, box):
    """torso / shorts / shoes boxes from pose keypoints (fallback: bbox fractions)."""
    x1, y1, x2, y2 = box
    H = y2 - y1
    ok = lambda i: kp[i][2] > 0.3
    if ok(LSH) and ok(RSH) and ok(LHIP) and ok(RHIP):
        tx1 = min(kp[LSH][0], kp[RSH][0], kp[LHIP][0], kp[RHIP][0])
        tx2 = max(kp[LSH][0], kp[RSH][0], kp[LHIP][0], kp[RHIP][0])
        ty1 = min(kp[LSH][1], kp[RSH][1]); ty2 = max(kp[LHIP][1], kp[RHIP][1])
        torso = (tx1, ty1, tx2, ty2)
        shorts = (tx1, ty2 - 0.05 * H, tx2, ty2 + 0.15 * H)
    else:
        torso = (x1, y1 + 0.18 * H, x2, y1 + 0.5 * H)
        shorts = (x1, y1 + 0.5 * H, x2, y1 + 0.65 * H)
    if ok(LAN) and ok(RAN):
        ay = max(kp[LAN][1], kp[RAN][1])
        shoes = (min(kp[LAN][0], kp[RAN][0]) - 0.06 * H, ay - 0.03 * H,
                 max(kp[LAN][0], kp[RAN][0]) + 0.06 * H, ay + 0.06 * H)
    else:
        shoes = (x1, y2 - 0.08 * H, x2, y2)
    return torso, shorts, shoes

# --------------------------------------------------------------------------
# 1. download
# --------------------------------------------------------------------------
def cmd_download(a):
    import yt_dlp
    opts = {"format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080]",
            "outtmpl": a.out, "merge_output_format": "mp4"}
    with yt_dlp.YoutubeDL(opts) as y:
        y.download([a.url])
    print("saved", a.out)

# --------------------------------------------------------------------------
# 2. calibrate (interactive, once per video)
# --------------------------------------------------------------------------
def cmd_calibrate(a):
    import cv2
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, a.at * 1000)
    ok, frame = cap.read()
    if not ok:
        sys.exit("cannot read video")
    pts = []
    names = ["net LEFT top", "net RIGHT top", "net LEFT bottom (floor)",
             "a point on OUR (Ramat Aviv) side of the court, first set",
             "NEAR end line (any point on it)", "FAR end line (any point on it)",
             "court corner NEAR-LEFT", "court corner NEAR-RIGHT", "court corner FAR-RIGHT", "court corner FAR-LEFT"]
    win = "calibrate - click: " + names[0]
    def on(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < len(names):
            pts.append((x, y)); cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
            print("got", names[len(pts) - 1], (x, y))
            if len(pts) < len(names):
                print("now click:", names[len(pts)])
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.setMouseCallback(win, on)
    print("click:", names[0], "(q when done)")
    while True:
        cv2.imshow(win, frame); k = cv2.waitKey(30) & 0xFF
        if k == ord("q") or len(pts) == len(names):
            break
    cv2.destroyAllWindows()
    calib = {"net_top": [pts[0], pts[1]], "net_floor_left": pts[2],
             "our_side_point": pts[3] if len(pts) > 3 else None,
             "near_baseline_y": pts[4][1] if len(pts) > 4 else frame.shape[0] * 0.95,
             "far_baseline_y": pts[5][1] if len(pts) > 5 else frame.shape[0] * 0.40,
             "court_corners": pts[6:10] if len(pts) >= 10 else None,
             # far-side zoom window: from above the net tape to a bit past the far end line
             "far_roi": [max(0, min(p[0] for p in pts[:2]) - 150), max(0, pts[5][1] - 250) if len(pts) > 5 else 0,
                         abs(pts[1][0] - pts[0][0]) + 300, (pts[2][1] - (pts[5][1] - 250)) if len(pts) > 5 else 400]
                        if len(pts) > 2 else None,
             "frame_size": [frame.shape[1], frame.shape[0]]}
    json.dump(calib, open(a.out, "w"), indent=1)
    print("saved", a.out)

def net_side(calib, x, y):
    """signed side of the net line in image (camera usually at end line or side)."""
    (ax, ay), (bx, by) = calib["net_top"]
    fx, fy = calib["net_floor_left"]
    # net plane approximated by the vertical line through net posts in image;
    # for a side camera the net is ~vertical in the image -> use x.
    # for an end-line camera the net is ~horizontal -> use y.
    if abs(bx - ax) < abs(fy - ay):          # side camera
        mid = (ax + bx) / 2
        s = np.sign(x - mid)
        ref = np.sign(calib["our_side_point"][0] - mid) if calib.get("our_side_point") else 1
    else:                                    # end camera
        t = (x - ax) / max(1e-6, bx - ax)
        line_y = ay + t * (by - ay) + (fy - ay)   # net floor line
        s = np.sign(y - line_y)
        ref = np.sign(calib["our_side_point"][1] - line_y) if calib.get("our_side_point") else 1
    return int(s * ref)   # +1 = our side, -1 = opponent side

def dist_to_net(calib, x, y=None):
    """pixel distance from a player's feet to the net's floor line."""
    (ax, ay), (bx, by) = calib["net_top"]
    fx, fy = calib["net_floor_left"]
    if abs(bx - ax) < abs(fy - ay) or y is None:          # side camera: net ~vertical
        return abs(x - (ax + bx) / 2)
    t = (x - ax) / max(1e-6, bx - ax)                     # end camera: net ~horizontal
    return abs(y - (ay + t * (by - ay) + (fy - ay)))

def to_court(calib, x, y):
    """image point -> court metres (x across 0..9, y along 0..18, net at y=9; y<9 is the NEAR half).
    Needs calib['court_corners'] = [near-left, near-right, far-right, far-left] floor corners."""
    import cv2
    cc = calib.get("court_corners")
    if not cc:
        return np.nan, np.nan
    H = cv2.getPerspectiveTransform(np.float32(cc), np.float32([[0, 0], [9, 0], [9, 18], [0, 18]]))
    p = cv2.perspectiveTransform(np.float32([[[x, y]]]), H)[0, 0]
    return round(float(p[0]), 2), round(float(p[1]), 2)

def court_zone(cx, cy):
    """standard zones 1-6 for the half the point is in (seen from that half's end line)."""
    if cx != cx or cy != cy:
        return ""
    if cy < 0 or cy > 18 or cx < -0.5 or cx > 9.5:
        return "out"
    near = cy < 9
    d = cy if near else 18 - cy                 # distance from that half's end line
    col = min(2, max(0, int(cx // 3)))          # 0 left,1 middle,2 right in image
    if not near:
        col = 2 - col                           # far half: their left/right is mirrored
    front = d > 6                               # 3 m from the net
    zone = {(True, 0): 4, (True, 1): 3, (True, 2): 2, (False, 0): 5, (False, 1): 6, (False, 2): 1}[(front, col)]
    return f"{'near' if near else 'far'}{zone}"

# --------------------------------------------------------------------------
# 3. track
# --------------------------------------------------------------------------
class _PaddleOCR:
    """PaddleOCR behind the same readtext() interface as EasyOCR: (box, text, conf) tuples.
    More accurate on small, blurry jersey digits (far side), heavier to install."""
    def __init__(self, gpu=False):
        from paddleocr import PaddleOCR
        self.m = PaddleOCR(use_angle_cls=False, lang="en", show_log=False, use_gpu=gpu)
    def readtext(self, img, allowlist="0123456789", detail=1):
        out = []
        for line in (self.m.ocr(img, cls=False) or [[]])[0] or []:
            box, (txt, conf) = line
            txt = "".join(ch for ch in txt if ch in allowlist)
            if txt:
                out.append((box, txt, float(conf)))
        return out

def make_ocr(engine, gpu=False):
    if engine == "paddle":
        try:
            return _PaddleOCR(gpu)
        except Exception as e:
            print("PaddleOCR not available, falling back to EasyOCR:", e)
    import easyocr
    # use models shipped next to this script if present (no internet needed)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "ocr")
    if os.path.isdir(here):
        return easyocr.Reader(["en"], gpu=gpu, model_storage_directory=here, download_enabled=False)
    return easyocr.Reader(["en"], gpu=gpu)

def cmd_track(a):
    """people (pose + ByteTrack) and ball, frame by frame.

    Two views of every frame:
      - the full frame (near side players are big here);
      - an enlarged crop of the FAR side (calib 'far_roi', upscaled x far_scale) with its own
        tracker, so far-side players are big enough for pose, colours and jersey OCR.
        Far-view track ids get +100000 so they never clash with near-view ids.
    Ball: 'yolo' (generic detector), 'classic' (motion + trajectory, ball.py) or 'both'."""
    import cv2, csv
    from ultralytics import YOLO
    import ball as B
    prof = load_profile(a.profile)
    calib = json.load(open(a.calib)) if a.calib and os.path.exists(a.calib) else {}
    pose_near, pose_far = YOLO(a.pose_model), YOLO(a.pose_model)   # separate trackers per view
    ballm = YOLO(a.ball_model) if a.ball_method in ("yolo", "both") else None
    reader = None
    if not a.no_ocr:
        reader = make_ocr(a.ocr_engine, a.gpu)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    roi = calib.get("far_roi")            # [x, y, w, h] around the far court, set in calibrate
    ft = open(a.tracks, "w", newline=""); wt = csv.writer(ft)
    hdr = ["frame", "t", "tid", "x1", "y1", "x2", "y2", "conf", "shirt", "shorts", "shoes", "ocr", "ocr_conf", "view"]
    hdr += [f"k{i}_{c}" for i in range(17) for c in "xyc"]
    wt.writerow(hdr)
    yolo_ball, cands, grays = {}, [], []

    def write_people(res, frame, fi, t, view, sx=1.0, ox=0, oy=0, tid_off=0, min_h=a.min_h):
        if res.boxes is None or res.boxes.id is None:
            return []
        Bx = res.boxes.xyxy.cpu().numpy(); I = res.boxes.id.int().cpu().numpy()
        C = res.boxes.conf.cpu().numpy(); K = res.keypoints.data.cpu().numpy().copy()
        rows = []
        for b, tid, c, kp in zip(Bx, I, C, K):
            if (b[3] - b[1]) / sx < min_h:            # height in original pixels
                continue
            b = b / sx + [ox, oy, ox, oy]             # back to full-frame coordinates
            kp[:, 0] = kp[:, 0] / sx + ox; kp[:, 1] = kp[:, 1] / sx + oy
            rows.append((int(tid) + tid_off, b, float(c), kp))
        return write_rows(rows, frame, fi, t, view)

    def write_rows(rows, frame, fi, t, view, hi=None, hs=1.0):
        """rows: (tid, box, conf, kp) in 1080p coords. With hi (the same frame in higher resolution,
        hs = hi px per frame px) colours and the jersey number are read from the hi-res pixels."""
        boxes = []
        src, k = (hi, hs) if hi is not None else (frame, 1.0)
        for tid, b, c, kp in rows:
            torso, shorts, shoes = body_regions(kp, b)
            sc = lambda r: [v * k for v in r]
            tc = crop(src, *sc(torso))
            shirt = hsv_frac(tc, *prof["shirt_hsv"])
            sh = hsv_frac(crop(src, *sc(shorts)), *prof["shorts_hsv"])
            so = hsv_frac(crop(src, *sc(shoes)), *prof["shoes_hsv"])
            txt, oc = "", 0.0
            if reader is not None and shirt > 0.25 and fi % a.ocr_every == 0 and tc is not None:
                f = max(1.0, (3 if view == "near" else 6) / k)
                big = cv2.resize(tc, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
                for _, s_, p in reader.readtext(big, allowlist="0123456789", detail=1):
                    if p > oc and 1 <= len(s_) <= 2:
                        txt, oc = s_, p
            wt.writerow([fi, f"{t:.3f}", tid, *[f"{v:.1f}" for v in b], f"{c:.2f}",
                         f"{shirt:.3f}", f"{sh:.3f}", f"{so:.3f}", txt, f"{oc:.2f}", view,
                         *[f"{v:.1f}" if j % 3 < 2 else f"{v:.2f}" for j, v in enumerate(kp.flatten())]])
            boxes.append(b)
        return boxes

    # optional zoom (zoom.py): the same frame from a higher-resolution copy of the video,
    # pose on tiles of the net band + ball search window. Frame numbers of both files must match.
    zm = tracker_z = cap_hi = None
    if a.zoom:
        import zoom as Z
        cap_hi = cv2.VideoCapture(a.video_hi) if a.video_hi else None
        zcfg = Z.ZoomConfig(**json.load(open(a.zoom_config))) if a.zoom_config else Z.ZoomConfig()
        zcfg.conf, zcfg.iou = a.conf, a.iou
        if calib.get("net_top"):
            zcfg.band = Z.band_from_calib(calib)
        zm = Z.Zoomer(pose_near, ballm, zcfg)
        tracker_z = Z.make_tracker(fps / max(1, a.stride))

    fi = -1
    ref_small, shifts = None, []
    if a.start > 0:                       # jump to the requested part of the video
        fi = int(a.start * fps) - 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi + 1)
        if cap_hi is not None:
            cap_hi.set(cv2.CAP_PROP_POS_FRAMES, fi + 1)
    end_f = int(a.end * fps) if a.end > 0 else None
    while True:
        if a.stride > 1 and (fi + 1) % a.stride:   # skip frames cheaply (decode only every stride-th)
            if not cap.grab():
                break
            if cap_hi is not None:
                cap_hi.grab()
            fi += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        hi = None
        if cap_hi is not None:
            okh, hi = cap_hi.read()
            hi = hi if okh else None
        fi += 1; t = fi / fps
        if end_f is not None and fi > end_f:
            break
        # camera movement check: phase correlation against the first frame, every ~10 s
        if fi % int(10 * fps) == 0:
            sm = cv2.cvtColor(cv2.resize(frame, (480, 270)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if ref_small is None:
                ref_small = sm
            else:
                (dx, dy), _ = cv2.phaseCorrelate(ref_small, sm)
                dx, dy = dx * frame.shape[1] / 480, dy * frame.shape[0] / 270
                shifts.append((round(t, 1), round(dx, 1), round(dy, 1)))
                if abs(dx) > 15 or abs(dy) > 15:
                    print(f"WARNING camera moved by ({dx:.0f},{dy:.0f}) px at {t:.0f}s - re-run calibrate from there")
        if zm is not None:
            hi_ = hi if hi is not None else frame
            zm.cfg.hi_scale = hi_.shape[1] / frame.shape[1]
            dets = zm.people(hi_, frame, full_imgsz=a.imgsz)
            dets = [d for d in dets if d[0][3] - d[0][1] >= a.min_h]
            rows = [(tid, d[0], d[1], d[2]) for tid, d in Z.track_step(tracker_z, dets) if tid >= 0]
            write_rows(rows, frame, fi, t, "near", hi=hi, hs=zm.cfg.hi_scale)
        else:
            rn = pose_near.track(frame, persist=True, tracker=a.tracker, classes=[0], conf=a.conf,
                                 iou=a.iou, imgsz=a.imgsz, verbose=False)[0]
            write_people(rn, frame, fi, t, "near")
        if roi:
            x, y, w, h = map(int, roi)
            sub = cv2.resize(frame[y:y + h, x:x + w], None, fx=a.far_scale, fy=a.far_scale,
                             interpolation=cv2.INTER_CUBIC)
            rf = pose_far.track(sub, persist=True, tracker=a.tracker, classes=[0], conf=0.2,
                                imgsz=a.imgsz, verbose=False)[0]
            write_people(rf, frame, fi, t, "far", sx=a.far_scale, ox=x, oy=y, tid_off=100000, min_h=a.far_min_h)
        if zm is not None and ballm is not None:
            bz = zm.ball(hi if hi is not None else frame, frame, full_imgsz=a.imgsz)
            if bz is not None:
                yolo_ball[fi] = bz[:4]
        elif ballm is not None:
            br = ballm.predict(frame, classes=[32], conf=a.ball_conf, imgsz=a.imgsz, verbose=False)[0]
            if len(br.boxes):
                j = int(br.boxes.conf.argmax()); bx = br.boxes.xyxy[j].cpu().numpy()
                yolo_ball[fi] = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, (bx[2] - bx[0]) / 2,
                                 float(br.boxes.conf[j]))
        if a.ball_method in ("classic", "both") and a.stride == 1:   # classic needs consecutive frames
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            grays.append(g); grays = grays[-3:]
            if len(grays) == 3:
                cands.append((fi, B.candidates(*grays)))
        if fi % 500 == 0:
            print(f"frame {fi}/{n}  ({100*fi/max(1,n):.1f}%)", flush=True)
    ft.close()
    json.dump(shifts, open("camera_shift.json", "w"))
    # ball: classic trajectories, then YOLO where it is confident (or where classic found nothing)
    ballpts = {}
    if cands:
        tracks = B.link(cands)
        ballpts.update(B.best_per_frame(tracks))
        json.dump([[list(map(float, p)) for p in tr] for tr in tracks], open("ball_tracks.json", "w"))
    for f, v in yolo_ball.items():
        if f not in ballpts or v[3] > 0.6:
            ballpts[f] = v
    with open(a.ball, "w", newline="") as fb:
        wb = csv.writer(fb); wb.writerow(["frame", "t", "x", "y", "r", "conf"])
        for f in sorted(ballpts):
            x, y, r, c = ballpts[f]
            wb.writerow([f, f"{f/fps:.3f}", f"{x:.1f}", f"{y:.1f}", f"{r:.1f}", f"{c:.2f}"])
    print("saved", a.tracks, a.ball)

# --------------------------------------------------------------------------
# 4. identify the chosen player
# --------------------------------------------------------------------------
def cmd_identify(a):
    """Assign Ramat Aviv tracks to jersey numbers.
    --number 5  : only that player (uses colours/height profile as extra evidence)
    (no flag)   : every number read on blue shirts -> per-player analysis."""
    import pandas as pd
    prof = load_profile(a.profile)
    d = pd.read_csv(a.tracks, dtype={"ocr": str})
    d["h"] = d.y2 - d.y1; d["feet"] = d.y2
    blue = d[d.shirt > a.team_thr]
    d["rel_h"] = np.nan
    if len(blue):
        med = blue.groupby(pd.cut(blue.feet, 12), observed=False).h.transform("median")
        d.loc[blue.index, "rel_h"] = blue.h / med
    rows = []
    for tid, t in d.groupby("tid"):
        good = t[(t.ocr.notna()) & (t.ocr_conf > 0.4)]
        votes = Counter(good.ocr)
        rows.append(dict(tid=tid, n=len(t), start=t.t.min(), end=t.t.max(), team=t.shirt.median(),
                         votes=dict(votes), shorts=t.shorts.median(),
                         shoes=t.shoes.quantile(0.75), rel_h=t.rel_h.median()))
    s = pd.DataFrame(rows)
    s = s[s.team > a.team_thr]                                   # Ramat Aviv only
    if a.number:
        numbers = [str(a.number)]
    else:                                                        # every number seen often enough
        allv = Counter()
        for v in s.votes: allv.update(v)
        numbers = [k for k, c in allv.items() if c >= a.min_votes]
    out = []
    for num in numbers:
        hit = s.votes.map(lambda v: v.get(num, 0))
        other = s.votes.map(lambda v: sum(v.values()) - v.get(num, 0))
        score = 3.0 * hit - 2.0 * other
        if num == prof.get("number"):                            # extra look cues for the profiled player
            score += 2.0 * (s.shoes > 0.08) + 1.0 * (s.shorts > 0.4)
            if prof.get("height_rank") == "tall":
                score += 1.0 * (s.rel_h > 1.03)
        cand = s.assign(score=score).sort_values("score", ascending=False)
        spans = []
        for _, r in cand.iterrows():
            if r.score < a.min_score:
                break
            if any(not (r.end < b0 or r.start > b1) for b0, b1 in spans):
                continue                                         # one body per number at a time
            spans.append((r.start, r.end)); out.append(dict(r, number=num))
        print(f"#{num}: {len(spans)} tracks, {sum(e-b for b, e in spans)/60:.1f} min covered")
    O = pd.DataFrame(out)
    # a track can only belong to one number: keep the best-scoring claim
    O = O.sort_values("score", ascending=False).drop_duplicates("tid").sort_values(["number", "start"])
    O["via"] = "number"
    if a.reid and a.video:
        O = reid_extend(a, d, s, O).sort_values(["number", "start"])
    O.drop(columns=["votes"]).to_csv(a.out, index=False)
    print("saved", a.out)
    if a.video:
        preview_tracks(a.video, d, O, "identify_preview")

# --------------------------------------------------------------------------
# re-identification (far side of the net, number not readable, across games)
#   embedding per track = deep features (torchvision ResNet, local, no API) of body crops
#   + colour histograms of shirt / shorts / SHOES + relative height + jump height.
#   A gallery per player (gallery/n5.npz) is built from confident near-side tracks
#   and grows with every game, so later games recognise the player even far away.
# --------------------------------------------------------------------------
_REID = None
def reid_model():
    global _REID
    if _REID is None:
        import torch, torchvision
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        m.fc = torch.nn.Identity(); m.eval()
        _REID = m
    return _REID

def track_embedding(cap, t, n=6, size=(128, 256)):
    """mean appearance vector for one track (t = its rows in tracks.csv)."""
    import cv2, torch
    rows = t.iloc[np.linspace(0, len(t) - 1, min(n, len(t))).astype(int)]
    feats, hists = [], []
    for _, r in rows.iterrows():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, f = cap.read()
        if not ok:
            continue
        c = crop(f, r.x1, r.y1, r.x2, r.y2)
        if c is None:
            continue
        x = cv2.resize(c, size)[:, :, ::-1].astype(np.float32) / 255
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        with torch.no_grad():
            feats.append(reid_model()(torch.tensor(x.transpose(2, 0, 1)[None], dtype=torch.float32))[0].numpy())
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV); h = c.shape[0]
        parts = [hsv[int(.15*h):int(.5*h)], hsv[int(.5*h):int(.68*h)], hsv[int(.9*h):]]   # shirt, shorts, shoes
        hists.append(np.concatenate([cv2.calcHist([p], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
                                     / max(1, p.shape[0] * p.shape[1]) for p in parts]))
    if not feats:
        return None
    e = np.concatenate([np.mean(feats, 0) / (np.linalg.norm(np.mean(feats, 0)) + 1e-9),
                        2.0 * np.mean(hists, 0)])                   # shoes/shorts colours weigh in
    return e / (np.linalg.norm(e) + 1e-9)

def gallery_path(num, folder="gallery"):
    return os.path.join(folder, f"n{num}.npz")

def gallery_load(num):
    p = gallery_path(num)
    return np.load(p)["E"] if os.path.exists(p) else np.zeros((0, 1))

def gallery_add(num, embs):
    os.makedirs("gallery", exist_ok=True)
    old = gallery_load(num)
    E = np.vstack([old, embs]) if old.shape[0] and old.shape[1] == embs.shape[1] else embs
    np.savez(gallery_path(num), E=E[-400:])                         # keep the latest 400 views

def reid_extend(a, d, s, O):
    """add far-side / unnumbered blue tracks that look like a player's gallery."""
    import cv2, pandas as pd
    cap = cv2.VideoCapture(a.video)
    assigned = set(O.tid)
    cand = s[~s.tid.isin(assigned)]
    emb = {}
    for tid in cand.tid:
        e = track_embedding(cap, d[d.tid == tid])
        if e is not None:
            emb[tid] = e
    extra = []
    for num in O.number.unique():
        own = [track_embedding(cap, d[d.tid == tid]) for tid in O[O.number == num].tid.head(30)]
        own = [e for e in own if e is not None]
        if own:
            gallery_add(num, np.array(own))                        # learn from this game
        G = gallery_load(num)
        if not G.shape[0]:
            continue
        spans = [(r.start, r.end) for _, r in O[O.number == num].iterrows()]
        sims = sorted(((float(np.max(G @ e)), tid) for tid, e in emb.items() if G.shape[1] == e.shape[0]), reverse=True)
        for sim, tid in sims:
            if sim < a.reid_thr:
                break
            r = s[s.tid == tid].iloc[0]
            if any(not (r.end < b0 or r.start > b1) for b0, b1 in spans):
                continue
            spans.append((r.start, r.end))
            extra.append(dict(r, number=num, score=round(sim, 3), via="reid"))
    print(f"re-id added {len(extra)} far-side / unnumbered tracks")
    return pd.concat([O, pd.DataFrame(extra)], ignore_index=True) if extra else O

def preview_tracks(video, d, O, folder):
    import cv2
    os.makedirs(folder, exist_ok=True)
    cap = cv2.VideoCapture(video)
    for _, o in O.iterrows():
        t = d[d.tid == o.tid]; r = t.iloc[len(t) // 2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame)); ok, f = cap.read()
        if not ok:
            continue
        cv2.rectangle(f, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (0, 0, 255), 3)
        cv2.putText(f, f"#{o.number} tid {o.tid} t={r.t:.0f}s", (int(r.x1), int(r.y1) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imwrite(f"{folder}/n{o.number}_tid{o.tid}.jpg", f)

# --------------------------------------------------------------------------
# 5. events (per player)
# --------------------------------------------------------------------------
def player_features(p, calib, fps):
    p = p.sort_values("frame").reset_index(drop=True)
    H = (p.y2 - p.y1).rolling(int(fps), min_periods=1).median()
    ank = p[["k15_y", "k16_y"]].max(axis=1).where(p[["k15_c", "k16_c"]].min(axis=1) > 0.3, p.y2)
    base = ank.rolling(int(2 * fps), min_periods=1).quantile(0.8)   # standing floor level
    # A real jump lifts the whole body while its size in the image stays the same. Walking or
    # running AWAY from the camera also moves the feet up the image, but the body gets smaller
    # (perspective). So a rise only counts as a jump if the apparent height did not shrink.
    # body size from the TORSO (shoulders to hips), not the box: raising the arms to block makes the box
    # ~25% taller, which made every block jump look like "body grew" and got thrown away.
    sh_y = (p.k5_y + p.k6_y) / 2; hip_y = (p.k11_y + p.k12_y) / 2
    ok_kp = p[["k5_c", "k6_c", "k11_c", "k12_c"]].min(axis=1) > 0.3
    torso = (hip_y - sh_y).where(ok_kp)
    t_ref = torso.rolling(int(2 * fps), min_periods=1).median()
    same_size = ((torso / t_ref).between(0.85, 1.18)) | ~ok_kp
    p["jump"] = ((base - ank) / H).where(same_size, 0.0)           # fraction of body height
    head = p.k0_y.where(p.k0_c > 0.3, p.y1 + 0.08 * (p.y2 - p.y1))
    p["arms_up"] = p[["k9_y", "k10_y"]].min(axis=1) < head
    p["both_up"] = (p.k9_y < head) & (p.k10_y < head)
    p["arms_low"] = p[["k9_y", "k10_y"]].max(axis=1) > p[["k11_y", "k12_y"]].min(axis=1) - 0.05 * H
    p["cx"] = (p.x1 + p.x2) / 2
    # where the player stands on the floor: in the air the box bottom is NOT on the floor, so use
    # the standing floor level from just before take-off (`base`) instead of the feet in the air.
    p["floor_y"] = np.where(p.jump > 0.03, base, p.y2)
    p["net_dist"] = [dist_to_net(calib, x, y) for x, y in zip(p.cx, p.floor_y)]
    return p

def cmd_events(a):
    import pandas as pd
    calib = json.load(open(a.calib))
    d = pd.read_csv(a.tracks, dtype={"ocr": str})
    ball = pd.read_csv(a.ball).drop_duplicates("frame").set_index("frame")
    pt = pd.read_csv(a.player_tracks, dtype={"number": str})
    if a.number:
        pt = pt[pt.number == str(a.number)]
    fps = 1 / np.median(np.diff(d.drop_duplicates("frame").t))          # processed frames per second
    fr_u = d.drop_duplicates("frame")
    vfps = float(np.median(np.diff(fr_u.frame)) / np.median(np.diff(fr_u.t)))   # VIDEO frames per second
    step = max(1, int(round(vfps / fps)))                               # = --stride used in track
    # ball windows are in video frame numbers; with --stride the ball exists only every `step` frames,
    # so windows written for 30 fps ("next 0.5 s" = fps/2 frames) found nothing and no attack/set was ever seen.

    def ball_near(fr, pts, rad):
        for f in range(fr - 2 * step, fr + 2 * step + 1):
            if f in ball.index:
                bx, by = ball.loc[f, ["x", "y"]]
                if any(math.hypot(bx - x, by - y) < rad for x, y in pts):
                    return True
        return False

    def ball_dir_after(fr):
        seg = ball.loc[fr + 1: fr + int(0.5 * vfps)]
        if len(seg) < 2:
            return None
        return seg.x.iloc[-1] - seg.x.iloc[0], seg.y.iloc[-1] - seg.y.iloc[0]

    def ball_speed_after(fr):
        dv = ball_dir_after(fr)
        return None if dv is None else math.hypot(*dv)

    def ball_landing(fr):
        """image point where the ball's flight after contact ends: bounce/contact (y-velocity flips
        from going down-screen to up) or the last point before it is lost."""
        seg = ball.loc[fr + 1: fr + int(2.0 * vfps)]
        if len(seg) < 3:
            return None
        ys, fs = seg.y.values, seg.index.values
        for i in range(1, len(seg) - 1):
            if fs[i + 1] - fs[i] > 0.4 * vfps:                # lost
                return seg.x.iat[i], ys[i]
            if ys[i] - ys[i - 1] > 0 and ys[i + 1] - ys[i] < -2:   # was moving down-screen, now up: hit floor/player
                return seg.x.iat[i], ys[i]
        return seg.x.iat[-1], ys[-1]

    def landing_cols(fr):
        lp = ball_landing(fr)
        if lp is None:
            return dict(land_x=np.nan, land_y=np.nan, land_zone="")
        cx, cy = to_court(calib, *lp)
        return dict(land_x=cx, land_y=cy, land_zone=court_zone(cx, cy))

    ev = []
    for num, tids in pt.groupby("number").tid:
        p = player_features(d[d.tid.isin(tids)], calib, fps)
        net_px = a.net_px * (p.y2 - p.y1).median() / 200          # scale with player size in image
        last = -1e9
        for _, r in p.iterrows():
            if r.t - last < a.refractory:
                continue
            hb = r.y2 - r.y1
            fr = int(r.frame)
            wrists = [(r.k9_x, r.k9_y), (r.k10_x, r.k10_y)]
            kind, conf, extra = None, 0.0, {}
            behind = r.y2 > calib.get("near_baseline_y", 1e9) + 5 or r.y2 < calib.get("far_baseline_y", -1e9) - 5
            if behind and r.arms_up and ball_near(fr, wrists, 0.4 * hb):
                ev.append(dict(number=num, t=round(r.t, 2), frame=fr, auto="serve", subtype="",
                               conf=0.7, label="serve", result="", note="", **landing_cols(fr)))
                last = r.t
                continue
            if r.jump > a.jump_thr and r.arms_up and r.net_dist < net_px and not ball_near(fr, wrists, 0.2 * hb):
                # block: one hand or two hands up at the net
                kind, conf = "block", 0.5 + 0.3 * ball_near(fr, wrists, 0.35 * hb)
                extra = dict(subtype="two_hands" if r.both_up else "one_hand")
            if r.jump > a.jump_thr and r.arms_up and ball_near(fr, wrists, 0.3 * hb):
                sp = ball_speed_after(fr)
                fast = sp is not None and sp > 0.8 * hb
                if fast or r.net_dist < 2 * net_px:
                    # tip (חור) = attack contact with a slow ball out of the hand; spike (הנחתה) = fast
                    tip = sp is not None and sp < a.tip_speed * hb
                    kind, conf = "attack", 0.6 + 0.3 * fast
                    extra = dict(subtype="tip" if tip else "spike", **landing_cols(fr))
                else:
                    kind, conf, extra = "set", 0.6, dict(subtype="jump_set")
            elif r.jump <= a.jump_thr and r.both_up and ball_near(fr, wrists, 0.3 * hb):
                dv = ball_dir_after(fr)
                if dv is not None and dv[1] < 0 and math.hypot(*dv) < 0.8 * hb:   # soft, upward = set
                    kind, conf, extra = "set", 0.55, dict(subtype="standing_set")
            elif r.jump <= a.jump_thr and r.arms_low and ball_near(fr, wrists, 0.25 * hb):
                dv = ball_dir_after(fr)
                if dv is not None and dv[1] < 0:                  # ball goes up after contact
                    kind, conf = "reception", 0.6
            if kind:
                pcx, pcy = to_court(calib, r.cx, r.floor_y)
                one_foot = (abs(r.k15_y - r.k16_y) > 0.08 * hb) if (r.k15_c > 0.3 and r.k16_c > 0.3) else False
                ev.append(dict(number=num, t=round(r.t, 2), frame=fr, auto=kind, conf=round(conf, 2),
                               label=kind, result="", note="", px=pcx, py=pcy, one_foot=bool(one_foot),
                               **{"subtype": "", **extra}))
                last = r.t

    # --- opponent attacks (any player in the other shirt): where from, where to -> opp_attacks.csv
    them = d[d.shirt <= a.team_thr]
    # "not blue" is not enough: referees, line judges, coaches and fans near the court are not blue
    # either. Keep only people standing INSIDE a court half (1 m margin), and drop anyone standing
    # at the net posts outside the sidelines (the first referee's stand).
    if calib.get("court_corners") and len(them):
        cc = [to_court(calib, (r.x1 + r.x2) / 2, r.y2) for r in them.itertuples()]
        cx_ = np.array([c[0] for c in cc]); cy_ = np.array([c[1] for c in cc])
        inside = (cx_ > -1) & (cx_ < 10) & (cy_ > -1) & (cy_ < 19)
        ref_stand = ((cx_ < 0) | (cx_ > 9)) & (np.abs(cy_ - 9) < 1.5)
        them = them[inside & ~ref_stand]
    opp = []
    for tid, t in them.groupby("tid"):
        if len(t) < fps:
            continue
        q = player_features(t, calib, fps)
        lastq = -1e9
        for _, r in q[(q.jump > a.jump_thr) & q.arms_up].iterrows():
            if r.t - lastq < a.refractory:
                continue
            hb = r.y2 - r.y1; fr = int(r.frame)
            wrists = [(r.k9_x, r.k9_y), (r.k10_x, r.k10_y)]
            if not ball_near(fr, wrists, 0.3 * hb):
                continue
            sp = ball_speed_after(fr)
            if sp is None or (sp < 0.8 * hb and dist_to_net(calib, r.cx, r.y2) > 2 * a.net_px):
                continue
            fx, fy = to_court(calib, r.cx, r.floor_y)
            opp.append(dict(t=round(r.t, 2), frame=fr, tid=tid, from_x=fx, from_y=fy,
                            from_zone=court_zone(fx, fy), subtype="tip" if sp < a.tip_speed * hb else "spike",
                            **landing_cols(fr)))
            lastq = r.t
    O = pd.DataFrame(opp)
    opp_out = os.path.join(os.path.dirname(a.out), "opp_" + os.path.basename(a.out)) if a.out != "events.csv" else "opp_attacks.csv"
    O.to_csv(opp_out, index=False)
    print(f"{len(O)} opponent attacks -> {opp_out}")

    E = pd.DataFrame(ev).sort_values("t").reset_index(drop=True) if ev else pd.DataFrame()
    if len(E) and os.path.exists(a.points):
        E["point_to"] = [point_after(a.points, t) for t in E.t]   # score counted from the video
        E = add_rally_context(E, a.points)
        # a low contact that is not the first contact after THEIR serve is a dig (defence), not a reception
        rec = E.auto == "reception"
        P_ = pd.read_csv(a.points)
        E["rally_start"] = [P_[P_.start <= t + 0.5].start.max() if (P_.start <= t + 0.5).any() else np.nan for t in E.t]
        first = E[rec & (E.server_team == "THEM")].groupby("rally_start").t.idxmin()
        is_first = E.index.isin(first.values)
        E.loc[rec & ~is_first, ["auto", "label"]] = "dig"     # any later low contact = defence
    # ball-flight contacts (from ball.py trajectories) confirm that a touch really happened
    if len(E) and os.path.exists("ball_tracks.json"):
        import ball as Bm
        cf = set()
        for tr in json.load(open("ball_tracks.json")):
            cf.update(Bm.contacts(tr))
        E["ball_contact"] = [any(abs(f - c) <= 3 for c in cf if abs(f - c) <= 3) for f in E.frame]
    # rotations: where each player must be on this rally (rotation.py + lineup.json)
    if a.lineup and not os.path.exists(a.lineup) and os.path.exists("lineup_auto.json"):
        a.lineup = "lineup_auto.json"                         # detected automatically (formation)
    if len(E) and a.lineup and os.path.exists(a.lineup) and os.path.exists(a.points):
        import rotation as R
        rows = R.rally_positions(pd.read_csv(a.points), R.load(a.lineup))
        st = [R.player_state(rows, str(n), t) for n, t in zip(E.number, E.t)]
        E["row"] = [x[0] or "" for x in st]; E["pos"] = [x[1] or "" for x in st]
        off = E.row == "off"
        print(f"rotation check: dropped {int(off.sum())} events of players who were off court (libero in)")
        E = E[~off].reset_index(drop=True)
        bad = (E.auto == "block") & (E.row == "back")
        E.loc[bad, "note"] = "block from back row? check"
    if len(E) and len(O):
        # block timing: + = our block was late vs their hitter's contact, - = early (seconds)
        E["block_dt"] = np.nan
        for i in E.index[E.auto == "block"]:
            dt = O.t.values - E.at[i, "t"]
            j = np.argmin(np.abs(dt))
            if abs(dt[j]) < 0.8:
                E.at[i, "block_dt"] = round(-dt[j], 2)
    E.to_csv(a.out, index=False)
    if len(E) and len(O):
        fr = front_row_blocking(E, O, calib, d, pt, fps)
        json.dump(fr, open("front_row_blocking.json", "w"), indent=1)
    if len(E):
        print(E.groupby(["number", "auto"]).size().unstack(fill_value=0))
        cut_clips(a.video, E, "clips", pre=a.pre, post=a.post)

def clip_name(folder, i, r):
    return f"{folder}/{i:04d}_n{r.get('number', '')}_{r.auto}_{r.t:.0f}s.mp4"

def cut_clips(video, E, folder, pre=2.0, post=2.0):
    os.makedirs(folder, exist_ok=True)
    for i, r in E.iterrows():
        out = clip_name(folder, i, r)
        if os.path.exists(out):
            continue
        subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-ss", str(max(0, r.t - pre)),
                        "-i", video, "-t", str(pre + post), "-an", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "26", "-vf", "scale=-2:540", out])

# --------------------------------------------------------------------------
# 6. review page  /  7. report
# --------------------------------------------------------------------------
def cmd_review(a):
    import pandas as pd
    E = pd.read_csv(a.events)
    rows = []
    for i, r in E.iterrows():
        clip = clip_name("clips", i, r)
        rows.append(f"<div class=c><video src='{clip}' controls loop muted width=480></video>"
                    f"<p>#{i} player <b>{r.get('number','')}</b> t={r.t}s auto=<b>{r.auto}</b> conf={r.conf} point_to={r.get('point_to','')}</p></div>")
    html = ("<meta charset=utf-8><style>body{font-family:sans-serif;background:#111;color:#eee}"
            ".c{display:inline-block;margin:8px}</style>"
            "<h2>Review: edit 'label' (attack/block/reception/dig/serve/none) and 'result' "
            "(attack: kill/error/blocked/in_play | block: stuff/touch(soft block)/error | "
            "serve: ace/pressure(no first-tempo for them)/in/out/net | reception: perfect/good/poor/error) "
            "in events.csv</h2>" + "".join(rows))
    open(a.out, "w").write(html); print("open", a.out)

def player_stats(E):
    import pandas as pd
    out = {}
    at = E[E.label == "attack"]
    if len(at):
        k = (at.result == "kill").sum(); er = at.result.isin(["error", "blocked"]).sum()
        out["attack"] = dict(attempts=len(at), kills=int(k), errors=int(er),
                             kill_pct=round(100 * k / len(at), 1), efficiency=round((k - er) / len(at), 3))
        if "subtype" in at:
            for st in ["spike", "tip"]:
                x = at[at.subtype == st]
                if len(x):
                    kk = (x.result == "kill").sum()
                    out["attack"][st] = dict(n=len(x), kills=int(kk), kill_pct=round(100 * kk / len(x), 1))
    bl = E[E.label == "block"]
    if len(bl):
        out["block"] = dict(attempts=len(bl), stuff=int((bl.result == "stuff").sum()),
                            touch=int((bl.result == "touch").sum()), error=int((bl.result == "error").sum()),
                            tooled=int((bl.result == "tool").sum()))
        if out["block"]["tooled"]:
            out["block"]["stuff_to_tool"] = round(out["block"]["stuff"] / out["block"]["tooled"], 2)
        if "subtype" in bl:
            out["block"]["one_hand"] = int((bl.subtype == "one_hand").sum())
            out["block"]["two_hands"] = int((bl.subtype == "two_hands").sum())
        if "block_dt" in bl and bl.block_dt.astype(str).str.len().gt(0).any():
            dt = pd.to_numeric(bl.block_dt, errors="coerce").dropna()
            if len(dt):
                out["block"]["timing_s_median"] = round(float(dt.median()), 2)
                out["block"]["late_pct"] = round(100 * float((dt > 0.15).mean()), 1)
                out["block"]["early_pct"] = round(100 * float((dt < -0.15).mean()), 1)
    rc = E[E.label == "reception"]
    if len(rc):
        v = rc.result.map({"perfect": 3, "good": 2, "poor": 1, "error": 0}).dropna()
        out["reception"] = dict(n=len(rc), avg_0_3=round(v.mean(), 2) if len(v) else None,
                                errors=int((rc.result == "error").sum()))
    sv = E[E.label == "serve"]
    if len(sv):
        c = Counter(sv.result)
        n_in = sum(c[k] for k in ["ace", "pressure", "in"])
        out_ = c["out"] + c["net"]
        out["serve"] = dict(total=len(sv), ace=c["ace"], pressure_no_quick=c["pressure"], in_play=c["in"],
                            out=c["out"], net=c["net"], in_pct=round(100 * n_in / len(sv), 1),
                            pressure_pct=round(100 * (c["ace"] + c["pressure"]) / len(sv), 1))
    for k in ["dig", "set"]:
        x = E[E.label == k]
        if len(x):
            out[k] = dict(n=len(x), **{str(r): int(c) for r, c in Counter(x.result).items() if r})
    if "point_to" in E and len(E):
        out["rallies_involved"] = dict(won=int((E.point_to == "US").sum()), lost=int((E.point_to == "THEM").sum()))
    return out

def cmd_report(a):
    import pandas as pd
    E = pd.read_csv(a.events, dtype={"number": str}).fillna("")
    E = E[E.label != "none"]
    rep = {f"#{n}": player_stats(g) for n, g in E.groupby("number")}
    rep["TEAM"] = player_stats(E)
    if os.path.exists("front_row_blocking.json"):
        for n, v in json.load(open("front_row_blocking.json")).items():
            rep.setdefault(f"#{n}", {})["block_front_row"] = v
    if os.path.exists(a.points):
        P = pd.read_csv(a.points)
        rep["SCORE"] = {f"set {s}": f"{g.us.iat[-1]}-{g.them.iat[-1]}" for s, g in P.groupby("set")}
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    # flat table, one row per player
    rows = []
    for k, v in rep.items():
        if k.startswith("#"):
            at, bl, rc = v.get("attack", {}), v.get("block", {}), v.get("reception", {})
            sv = v.get("serve", {})
            rows.append(dict(player=k, serves=sv.get("total", 0), serve_in_pct=sv.get("in_pct"),
                             serve_out=sv.get("out", 0) + sv.get("net", 0), aces=sv.get("ace", 0),
                             serve_pressure=sv.get("pressure_no_quick", 0),
                             att=at.get("attempts", 0), kills=at.get("kills", 0),
                             kill_pct=at.get("kill_pct"), att_eff=at.get("efficiency"),
                             blocks=bl.get("stuff", 0), block_touch=bl.get("touch", 0),
                             rec=rc.get("n", 0), rec_avg=rc.get("avg_0_3")))
    pd.DataFrame(rows).to_csv(a.out.replace(".json", "_players.csv"), index=False)

# --------------------------------------------------------------------------
# 5a. points: count the score from the video itself (no scoreboard needed)
#
#   rally  = stretch where the ball is tracked / players move fast;
#   server = player standing behind an end line at rally start;
#   rule   : in volleyball the team that wins a rally serves the next one,
#            so winner(rally k) = serving team(rally k+1);
#   sets   : long breaks (>90 s) or teams switching ends; a set ends at
#            25 (15 in set 5) with a 2-point lead -> used to fix the last
#            rally of each set and to sanity-check the count.
# --------------------------------------------------------------------------
def cmd_points(a):
    import pandas as pd
    calib = json.load(open(a.calib))
    d = pd.read_csv(a.tracks, dtype={"ocr": str})
    ball = pd.read_csv(a.ball)
    fps = 1 / np.median(np.diff(d.drop_duplicates("frame").t))
    d["team"] = np.where(d.shirt > a.team_thr, "US", "THEM")
    d["feet"] = d.y2; d["cx"] = (d.x1 + d.x2) / 2
    near_y, far_y = calib["near_baseline_y"], calib["far_baseline_y"]

    # 1) rally segmentation: ball seen (or fast player motion) with small gaps bridged
    t_ball = np.sort(ball[ball.conf > a.ball_conf].t.values)
    seg, s0, prev = [], None, None
    for t in t_ball:
        if s0 is None: s0 = prev = t; continue
        if t - prev > a.gap:
            if prev - s0 >= a.min_rally: seg.append((s0, prev))
            s0 = t
        prev = t
    if s0 is not None and prev - s0 >= a.min_rally: seg.append((s0, prev))

    # 2) server of each rally: player beyond an end line in the first 2 s
    rows = []
    for s, e in seg:
        w = d[(d.t >= s - 1.5) & (d.t <= s + 1.0)]
        back_near = w[w.feet > near_y + a.margin]
        back_far = w[w.feet < far_y - a.margin]
        cand = back_near if len(back_near) >= len(back_far) else back_far
        server_team = cand.team.mode().iat[0] if len(cand) else ""
        # fallback when the server is lost in the background (far side): look at OUR formation.
        # 3+ of our players deep in our half (>5 m from the net) = we are in serve-receive.
        us_side, deep = our_half_snapshot(calib, w[w.team == "US"])
        if not server_team:
            server_team = "THEM" if deep >= 3 else ("US" if len(w[w.team == "US"]) else "")
        rows_side = us_side
        side = "near" if len(back_near) >= len(back_far) else "far"
        rows.append(dict(start=round(s, 2), end=round(e, 2), server_team=server_team, server_end=side,
                         us_side=rows_side))
    R = pd.DataFrame(rows)
    if R.empty:
        sys.exit("no rallies found - check ball.csv / thresholds")

    # 3) sets: break > set_gap seconds between rallies
    gap = R.start.diff() > a.set_gap
    switched = R.us_side.ne(R.us_side.shift()) & R.us_side.shift().notna() & (R.us_side != "")
    R["set"] = 1 + (gap & switched).cumsum()
    print(f"breaks > {a.set_gap}s: {int(gap.sum())}, of them with an end change (= new set): {int((gap & switched).sum())}"
          " - the others are timeouts")

    # 4) winner(k) = server(k+1) within a set; last rally of a set -> set winner
    R["winner"] = R.groupby("set").server_team.shift(-1)
    out = []
    for sn, S in R.groupby("set"):
        us = them = 0; target = 15 if sn == 5 else 25
        for i, r in S.iterrows():
            w = r.winner
            if not isinstance(w, str) or not w:          # last rally of set
                w = "US" if us + 1 >= target and us >= them else "THEM"
                if us < them: w = "THEM"
                if us > them: w = "US"
            if w == "US": us += 1
            else: them += 1
            out.append(dict(r, winner=w, us=us, them=them))
        ok = max(us, them) >= target and abs(us - them) >= 2
        print(f"set {sn}: US {us} - {them} THEM  ({len(S)} rallies){'' if ok else '  <- does not look like a finished set, check'}")
    P = pd.DataFrame(out)
    P.to_csv(a.out, index=False)
    print("saved", a.out, "- review: python vstats.py review --points")

def front_row_blocking(E, O, calib, d, pt, fps, team_thr=0.25):
    """per player: of all opponent attacks while he was front row (within 3 m of the net),
    how many he blocked (stuff), touched (soft/touch), and tooled out (ball off his hands out)."""
    out = {}
    for num, tids in pt.groupby("number").tid:
        p = d[d.tid.isin(tids)]
        faced = stuff = touch = tool = 0
        for _, o in O.iterrows():
            near = p[(p.t - o.t).abs() < 0.3]
            if not len(near):
                continue
            r = near.iloc[0]; cx, cy = to_court(calib, (r.x1 + r.x2) / 2, r.y2)
            if cy != cy or abs(cy - 9) > 3:
                continue                                 # back row at that moment
            faced += 1
            b = E[(E.number == num) & (E.label == "block") & ((E.t - o.t).abs() < 0.8)]
            if len(b):
                res = b.result.iat[0]
                stuff += res == "stuff"; touch += res == "touch"; tool += res == "tool"
        if faced:
            out[num] = dict(attacks_faced_front_row=faced, stuff=stuff, touch=touch, tooled=tool,
                            stuff_pct=round(100 * stuff / faced, 1),
                            stuff_to_tool=round(stuff / tool, 2) if tool else None)
    return out

def add_rally_context(E, points_csv):
    """set, score before the rally, seconds since rally start, who served."""
    import pandas as pd
    P = pd.read_csv(points_csv)
    cols = dict(set=[], score=[], rally_sec=[], server_team=[])
    for t in E.t:
        r = P[(P.start <= t + 0.5)].tail(1)
        if not len(r):
            for k in cols: cols[k].append("" if k != "rally_sec" else np.nan)
            continue
        r = r.iloc[0]
        us0 = r.us - (r.winner == "US"); them0 = r.them - (r.winner == "THEM")
        cols["set"].append(int(r.set)); cols["score"].append(f"{us0}-{them0}")
        cols["rally_sec"].append(round(t - r.start, 2)); cols["server_team"].append(r.server_team)
    for k, v in cols.items():
        E[k] = v
    return E

def our_half_snapshot(calib, us_rows):
    """which end our team occupies ('near'/'far') and how many of us stand deep (>5 m from net)."""
    if not len(us_rows) or not calib.get("court_corners"):
        return "", 0
    cs = [to_court(calib, (r.x1 + r.x2) / 2, r.y2) for _, r in us_rows.iterrows()]
    cy = np.array([c[1] for c in cs if c[1] == c[1]])
    if not len(cy):
        return "", 0
    side = "near" if np.median(cy) < 9 else "far"
    d = (9 - cy) if side == "near" else (cy - 9)
    return side, int((d > 5).sum())

def point_after(points_csv, t):
    """who won the rally that contains / follows time t (used by events/report)."""
    import pandas as pd
    if not points_csv or not os.path.exists(points_csv):
        return ""
    P = pd.read_csv(points_csv)
    r = P[(P.start <= t + 0.5) & (P.end >= t - 0.5)]
    if not len(r):
        r = P[P.start > t].head(1)
    return r.winner.iat[0] if len(r) else ""

# --------------------------------------------------------------------------
# 5b. verify with Claude vision (optional; needs ANTHROPIC_API_KEY)
#     Fills 'label'/'result' as a first pass. Its labels on the reviewed
#     clips later become training data for a fully local classifier.
# --------------------------------------------------------------------------
VERIFY_PROMPT = """These are {n} frames ({dt:.2f}s apart) from an indoor volleyball match.
The player in the RED box wears a blue shirt, number {num}. Frame {mid} is the moment our
detector flagged as a possible "{auto}".
What did the boxed player do in this window, and what happened to the ball right after?
Answer ONLY JSON: {{"label": "attack|block|reception|dig|set|serve|none",
"result": "kill|error|blocked|in_play|stuff|touch|tool|ace|pressure|in|out|net|perfect|good|poor|unknown",
("pressure" = serve in play that forced a bad pass so they could not run a quick/first-tempo attack;
 "touch" = soft block: blocker touched the ball and it stayed in play on our side or was slowed)
"confidence": 0-1, "why": "<12 words"}}"""

def cmd_verify(a):
    import pandas as pd, cv2, base64, anthropic
    client = anthropic.Anthropic()
    d = pd.read_csv(a.tracks, dtype={"ocr": str})
    pt = pd.read_csv(a.player_tracks)
    p = d[d.tid.isin(pt.tid)].set_index("frame")
    E = pd.read_csv(a.events).fillna("")
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(a.dt * fps))
    for i, r in E.iterrows():
        if a.only_missing and r.get("claude_label"):
            continue
        frames = list(range(int(r.frame) - a.n // 2 * step, int(r.frame) + (a.n - a.n // 2) * step, step))
        content = []
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            if not ok:
                continue
            if f in p.index:
                q = p.loc[[f]].iloc[0]
                cv2.rectangle(img, (int(q.x1), int(q.y1)), (int(q.x2), int(q.y2)), (0, 0, 255), 3)
            img = cv2.resize(img, None, fx=a.scale, fy=a.scale)
            b64 = base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
        content.append({"type": "text", "text": VERIFY_PROMPT.format(
            n=len(frames), dt=step / fps, num=a.number, mid=a.n // 2 + 1, auto=r.auto)})
        msg = client.messages.create(model=a.model, max_tokens=200,
                                     messages=[{"role": "user", "content": content}])
        txt = msg.content[0].text
        try:
            j = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
        except Exception:
            j = {"label": "", "result": "", "confidence": 0, "why": txt[:60]}
        E.at[i, "claude_label"] = j.get("label", ""); E.at[i, "claude_result"] = j.get("result", "")
        E.at[i, "claude_conf"] = j.get("confidence", 0); E.at[i, "claude_why"] = j.get("why", "")
        if j.get("confidence", 0) >= a.accept:
            E.at[i, "label"] = j["label"]; E.at[i, "result"] = j["result"]
        print(i, r.t, r.auto, "->", j.get("label"), j.get("result"), j.get("confidence"), flush=True)
        E.to_csv(a.events, index=False)       # save as we go
    print("done; low-confidence rows still need your review")

# --------------------------------------------------------------------------
# 8. clips: "give me all of #5's attacks between 30:00 and 55:00, 5 s before/after"
# --------------------------------------------------------------------------
ACTION_ALIASES = {
    # attack / spike  (הנחתה = spike in Israeli volleyball)
    "attack": "attack", "spike": "attack", "התקפה": "attack", "הנחתה": "attack", "הנחתות": "attack",
    # serve
    "serve": "serve", "סרב": "serve", "סרבים": "serve", "הגשה": "serve", "הגשות": "serve",
    # block (soft block = result 'touch')
    "block": "block", "בלוק": "block", "בלוקים": "block", "חסימה": "block",
    # reception (first ball after their serve)
    "reception": "reception", "pass": "reception", "קבלה": "reception", "קבלות": "reception",
    # dig / defence
    "dig": "dig", "defence": "dig", "defense": "dig", "הגנה": "dig", "הגנות": "dig",
    # set (מסירה = set / second ball)
    "set": "set", "setting": "set", "מסירה": "set", "מסירות": "set", "הגבהה": "set",
    "all": "all", "הכל": "all", "כל": "all",
    # subtypes
    "tip": "attack:tip", "חור": "attack:tip", "חורים": "attack:tip", "spike_only": "attack:spike",
    "one_hand": "block:one_hand", "יד אחת": "block:one_hand", "two_hands": "block:two_hands", "שתי ידיים": "block:two_hands"}
RESULT_ALIASES = {"החוצה מהידיים": "tool", "טול": "tool", "tool": "tool", "סיום": "kill", "נקודה": "kill", "טעות": "error", "בחוץ": "out", "רשת": "net",
                  "אייס": "ace", "לחץ": "pressure", "סופט": "touch", "נגיעה": "touch", "סטאף": "stuff",
                  "נחסם": "blocked", "מושלם": "perfect", "טוב": "good", "גרוע": "poor"}

def parse_time(x):
    """'1:23:05', '83:05', '4985' -> seconds."""
    if x is None or x == "":
        return None
    p = [float(v) for v in str(x).split(":")]
    sec = 0.0
    for v in p:
        sec = sec * 60 + v
    return sec

def hms(t):
    t = int(round(t)); return f"{t//3600:d}h{(t%3600)//60:02d}m{t%60:02d}s"

def cmd_clips(a):
    import pandas as pd
    if a.interactive:                                   # simple prompt-driven interface
        a.number = input("player number (e.g. 5, or 'all'): ").strip() or a.number
        a.action = input("action (התקפה/הנחתה, סרב, בלוק, קבלה, הגנה, מסירה, הכל — or English): ").strip() or a.action
        a.start = input("from (e.g. 30:00, empty = start): ").strip() or a.start
        a.end = input("to   (e.g. 55:00, empty = end): ").strip() or a.end
        r = input("result filter (kill/error/out/touch/... empty = any): ").strip()
        a.result = r or a.result
    E = pd.read_csv(a.events, dtype={"number": str}).fillna("")
    lab = E.label.where(E.label != "", E.auto)
    actions = [ACTION_ALIASES.get(x.strip().lower(), x.strip().lower()) for x in a.action.split(",")]
    q = E[lab != "none"]
    if "all" not in actions:
        sub = E.get("subtype", pd.Series("", index=E.index)).astype(str)
        keep = pd.Series(False, index=E.index)
        for act in actions:
            if ":" in act:
                k, st = act.split(":"); keep |= (lab == k) & (sub == st)
            else:
                keep |= lab == act
        q = q[keep.loc[q.index]]
    actions = [x.replace(":", "-") for x in actions]
    if a.number and a.number != "all":
        q = q[q.number.isin([n.strip() for n in a.number.split(",")])]
    t0, t1 = parse_time(a.start), parse_time(a.end)
    if t0 is not None: q = q[q.t >= t0]
    if t1 is not None: q = q[q.t <= t1]
    if a.set: q = q[q.get("set", "").astype(str) == str(a.set)]
    if a.result:
        res = [RESULT_ALIASES.get(x.strip(), x.strip()) for x in a.result.split(",")]
        q = q[q.result.isin(res)]
    if not len(q):
        print("no matching events"); return
    title = a.title or "_".join(filter(None, [f"n{a.number}" if a.number else "all",
                                              "-".join(actions),
                                              f"{a.start.replace(':','')}-{a.end.replace(':','')}" if (a.start or a.end) else "",
                                              f"set{a.set}" if a.set else ""]))
    folder = os.path.join(a.out_dir, title)
    os.makedirs(folder, exist_ok=True)
    items = []
    for k, (_, r) in enumerate(q.sort_values("t").iterrows(), 1):
        what = r.label or r.auto
        tag = "_".join(filter(None, [f"{k:03d}", f"n{r.number}", what,
                                     str(r.get("subtype", "") or ""), str(r.result or ""),
                                     f"set{r['set']}" if "set" in r and r["set"] != "" else "",
                                     str(r.get("score", "")).replace("-", "to") if r.get("score", "") else "",
                                     hms(r.t)]))
        out = os.path.join(folder, tag + ".mp4")
        if not os.path.exists(out):
            subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-ss", str(max(0, r.t - a.before)),
                            "-i", a.video, "-t", str(a.before + a.after), "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "23", "-vf", f"scale=-2:{a.height}",
                            "-c:a", "aac", "-b:a", "96k", out])
        items.append((tag, r))
    # index page to flip through the clips
    cards = "".join(
        f"<div class=c><video src='{t}.mp4' controls preload=metadata width=560></video>"
        f"<p><b>#{r.number} {r.label or r.auto}</b> {r.result} &middot; set {r.get('set','')} "
        f"({r.get('score','')}) &middot; {hms(r.t)}</p></div>" for t, r in items)
    open(os.path.join(folder, "index.html"), "w", encoding="utf-8").write(
        "<meta charset=utf-8><title>" + title + "</title><style>body{font-family:sans-serif;background:#111;"
        "color:#eee}.c{display:inline-block;margin:8px;vertical-align:top}</style>"
        f"<h2>{title} &mdash; {len(items)} clips</h2>" + cards)
    q.to_csv(os.path.join(folder, "events.csv"), index=False)
    print(f"{len(items)} clips -> {folder}  (open index.html)")

# --------------------------------------------------------------------------
# 9. analyze: rotations, momentum, attack / serve maps, block timing -> report/
# --------------------------------------------------------------------------
def draw_court(ax, title):
    ax.add_patch(__import__("matplotlib").patches.Rectangle((0, 0), 9, 18, fill=False, lw=1.5))
    ax.plot([0, 9], [9, 9], lw=2.5, color="k")                       # net
    for y in (6, 12):
        ax.plot([0, 9], [y, y], lw=0.8, ls="--", color="grey")       # attack lines
    ax.set_xlim(-1.5, 10.5); ax.set_ylim(-1.5, 19.5); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)

def cmd_analyze(a):
    import pandas as pd, matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(a.out_dir, exist_ok=True)
    res, imgs = {}, []
    if os.path.exists(a.points):
        P = pd.read_csv(a.points)
        # rotations (relative to each set's start): ours advance when we win back the serve (sideout)
        rot_rows = []
        for sn, S in P.groupby("set"):
            rot = 1; prev_server = None
            for _, r in S.iterrows():
                if prev_server == "THEM" and r.server_team == "US":
                    rot = rot % 6 + 1
                rot_rows.append(dict(set=sn, rot=rot, server=r.server_team, winner=r.winner))
                prev_server = r.server_team
        R = pd.DataFrame(rot_rows)
        tab = {}
        for rot, g in R.groupby("rot"):
            rec = g[g.server == "THEM"]; srv = g[g.server == "US"]
            tab[f"R{rot}"] = dict(rallies=len(g), won=int((g.winner == "US").sum()), lost=int((g.winner == "THEM").sum()),
                                  sideout_pct=round(100 * (rec.winner == "US").mean(), 1) if len(rec) else None,
                                  breakpoint_pct=round(100 * (srv.winner == "US").mean(), 1) if len(srv) else None)
        res["rotations"] = tab
        res["sideout_pct_total"] = round(100 * (R[R.server == "THEM"].winner == "US").mean(), 1)
        # momentum
        fig, axs = plt.subplots(1, P.set.nunique(), figsize=(3.2 * P.set.nunique(), 2.8), squeeze=False)
        for ax, (sn, S) in zip(axs[0], P.groupby("set")):
            diff = (S.us - S.them).values
            ax.axhline(0, color="grey", lw=0.8)
            ax.fill_between(range(1, len(diff) + 1), diff, 0, where=diff >= 0, color="#2b6cb0", alpha=.6, step="mid")
            ax.fill_between(range(1, len(diff) + 1), diff, 0, where=diff < 0, color="#222", alpha=.6, step="mid")
            ax.set_title(f"set {sn}: {S.us.iat[-1]}-{S.them.iat[-1]}", fontsize=10); ax.set_xlabel("rally")
        axs[0][0].set_ylabel("us - them")
        fig.tight_layout(); fig.savefig(f"{a.out_dir}/momentum.png", dpi=120); plt.close(fig); imgs.append("momentum.png")
        # longest runs against us
        runs = []
        for sn, S in P.groupby("set"):
            run = 0; start = None
            for _, r in S.iterrows():
                if r.winner == "THEM":
                    run += 1; start = start if start is not None else f"{r.us}-{r.them - 1}"
                else:
                    if run >= 3: runs.append(dict(set=sn, run=run, from_score=start))
                    run = 0; start = None
            if run >= 3: runs.append(dict(set=sn, run=run, from_score=start))
        res["their_runs_3plus"] = runs
    E = pd.read_csv(a.events, dtype={"number": str}).fillna("") if os.path.exists(a.events) else pd.DataFrame()
    O = pd.read_csv("opp_attacks.csv") if os.path.exists("opp_attacks.csv") else pd.DataFrame()
    # opponent attack map
    if len(O) and O.from_x.notna().any():
        fig, ax = plt.subplots(figsize=(3.4, 6.2)); draw_court(ax, f"Netanya attacks (n={len(O)})")
        for _, r in O.dropna(subset=["from_x", "land_x"]).iterrows():
            ax.annotate("", (r.land_x, r.land_y), (r.from_x, r.from_y),
                        arrowprops=dict(arrowstyle="->", color="#c53030" if r.subtype == "spike" else "#dd6b20", alpha=.5))
        fig.tight_layout(); fig.savefig(f"{a.out_dir}/their_attacks.png", dpi=130); plt.close(fig); imgs.append("their_attacks.png")
        res["their_attacks"] = dict(from_zone=O.from_zone.value_counts().to_dict(),
                                    land_zone=O.land_zone.value_counts().to_dict(),
                                    tip_pct=round(100 * (O.subtype == "tip").mean(), 1))
    # our serve map + attack map
    for kind, fname, col in [("serve", "our_serves.png", "#2b6cb0"), ("attack", "our_attacks.png", "#2f855a")]:
        x = E[(E.get("label", "") == kind)] if len(E) else E
        if len(x) and "land_x" in x and pd.to_numeric(x.land_x, errors="coerce").notna().any():
            x = x.assign(land_x=pd.to_numeric(x.land_x, errors="coerce"), land_y=pd.to_numeric(x.land_y, errors="coerce")).dropna(subset=["land_x"])
            fig, ax = plt.subplots(figsize=(3.4, 6.2)); draw_court(ax, f"our {kind}s landing (n={len(x)})")
            for _, r in x.iterrows():
                good = r.result in ("ace", "pressure", "kill")
                bad = r.result in ("out", "net", "error", "blocked")
                ax.plot(r.land_x, r.land_y, "o", ms=6, color="#38a169" if good else "#e53e3e" if bad else col, alpha=.8)
            fig.tight_layout(); fig.savefig(f"{a.out_dir}/{fname}", dpi=130); plt.close(fig); imgs.append(fname)
            res[f"our_{kind}_zones"] = x.land_zone.value_counts().to_dict()
    json.dump(res, open(f"{a.out_dir}/analysis.json", "w"), indent=1, ensure_ascii=False)
    html = ("<meta charset=utf-8><style>body{font-family:sans-serif;max-width:1100px;margin:auto}"
            "img{max-width:100%;margin:8px}pre{background:#f4f4f4;padding:8px}</style><h1>Match analysis</h1>"
            + "".join(f"<img src='{i}'>" for i in imgs)
            + "<pre>" + json.dumps(res, indent=1, ensure_ascii=False) + "</pre>")
    open(f"{a.out_dir}/report.html", "w", encoding="utf-8").write(html)
    print(json.dumps(res, indent=1, ensure_ascii=False)); print("->", f"{a.out_dir}/report.html")

def cmd_formation(a):
    """Our rotation from the serve-receive formation (5-1), smoothed over each set by the rules;
    run it after `events` so the setter can be found automatically;
    starting line-up per set and substitutions - all automatic. -> rotations_auto.csv, lineup_auto.json"""
    import pandas as pd, formation as Fm
    calib = json.load(open(a.calib))
    d = pd.read_csv(a.tracks, dtype={"ocr": str})
    P = pd.read_csv(a.points)
    num_of = {}
    if os.path.exists(a.player_tracks):
        pt = pd.read_csv(a.player_tracks, dtype={"number": str}); num_of = dict(zip(pt.tid, pt.number))
    setter = str(a.setter) if a.setter else None
    # In a 5-1 the formation is symmetric: rotation k and k+3 look the same if nobody is known
    # (setter<->opposite, OH1<->OH2, MB1<->MB2 swap). One identity breaks it: the setter =
    # the player with by far the most second-ball 'set' contacts.
    if not setter and os.path.exists("events.csv"):
        ev = pd.read_csv("events.csv", dtype={"number": str})
        sets_ = ev[ev.get("auto", "") == "set"].number.value_counts()
        if len(sets_):
            setter = sets_.index[0]
            print(f"setter detected automatically: #{setter} ({sets_.iat[0]} sets)")
    if not setter:
        print("WARNING: setter unknown - rotation k and k+3 cannot be told apart from the formation alone")
    out, lineups, onc, roles_all = [], {}, [], {}
    for sn, S in P.groupby("set"):
        rallies, snaps = [], []
        prev = None
        for _, r in S.iterrows():
            sideout = prev == "THEM" and r.server_team == "US"
            costs, snap = None, None
            w = d[(d.t >= r.start - 0.3) & (d.t <= r.start + 0.1)].drop_duplicates("tid")
            pts, tids, blue = [], [], []
            for _, q in w.iterrows():
                cx, cy = to_court(calib, (q.x1 + q.x2) / 2, q.y2)
                if cx != cx:
                    continue
                side = "near" if cy < 9 else "far"
                if side != r.get("us_side", side):
                    continue                                    # other half = other team
                x, dd = (cx, 9 - cy) if side == "near" else (9 - cx, cy - 9)
                if -1 <= x <= 10 and 0 <= dd <= 10:
                    pts.append((x, dd)); tids.append(q.tid); blue.append(q.shirt)
            if len(pts) >= 6:
                order = np.argsort(blue)[::-1][:6] if len(pts) > 6 else np.arange(len(pts))
                pts = [pts[i] for i in order]; tids = [tids[i] for i in order]; blue = [blue[i] for i in order]
                nums = [num_of.get(t, "") for t in tids]
                onc.append((r.start, set(n for n in nums if n)))
                if r.server_team == "THEM":                    # we receive -> formation tells rotation
                    lib = int(np.argmin(blue)) if min(blue) < 0.15 else None
                    known = {i: "S" for i, n in enumerate(nums) if setter and n == setter}
                    costs = Fm.rotation_costs(pts, lib, known)
                    snap = (pts, lib, known, nums)
            rallies.append(dict(sideout=sideout, costs=costs)); snaps.append(snap)
            prev = r.server_team
        rots = Fm.smooth_rotations(rallies)
        for (_, r), rot, sn_ in zip(S.iterrows(), rots, snaps):
            out.append(dict(set=sn, start=r.start, server=r.server_team, rotation=rot,
                            setter_position=rot, receive_snapshot=bool(sn_)))
            if sn_ and str(sn) not in lineups:
                _, roles, _, _ = Fm.infer_rotation(sn_[0], sn_[1], sn_[2])
                lu = Fm.lineup_from(rot, roles, sn_[3])
                # walk back to the first rally of the set: undo the sideouts before this one
                k = list(S.start).index(r.start)
                back = sum(x["sideout"] for x in rallies[1:k + 1])
                lineups[str(sn)] = lu[-back % 6:] + lu[:-back % 6] if back % 6 else lu
                first_rot = rots[0]
                for p, num in enumerate(lineups[str(sn)], 1):
                    if num:
                        role = Fm.ORDER_5_1[(p - first_rot) % 6]
                        roles_all[num] = {"S": "setter", "O": "opposite", "MB1": "middle", "MB2": "middle"}.get(role, "outside")
    pd.DataFrame(out).to_csv(a.out, index=False)
    subs = Fm.substitutions(onc)
    json.dump(dict(sets=lineups, roles=roles_all, substitutions=[dict(t=t, out=o, in_=i) for t, o, i in subs]),
              open("lineup_auto.json", "w"), indent=1)
    print(pd.DataFrame(out).groupby("set").rotation.agg(lambda x: x.iloc[0]).rename("first rotation (setter pos)"))
    print("line-ups:", lineups, " substitutions:", subs[:10])

def cmd_rotations(a):
    """print / save who is where on each rally (check it against the video once)."""
    import pandas as pd, rotation as R
    rows = R.rally_positions(pd.read_csv(a.points), R.load(a.lineup))
    out = [dict(set=r["set"], start=r["start"], server=r["server"],
                **{f"#{n}": (f"P{p}" + ("" if r["on_court"][n] else "(libero in)")) for n, p in r["pos"].items()})
           for r in rows]
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(pd.DataFrame(out).head(12).to_string(index=False)); print("->", a.out)

# --------------------------------------------------------------------------
def load_profile(path):
    p = dict(DEFAULT_PROFILE)
    if path and os.path.exists(path):
        p.update(json.load(open(path)))
    return p

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("download"); s.add_argument("url"); s.add_argument("--out", default="match.mp4")
    s.set_defaults(f=cmd_download)
    s = sp.add_parser("calibrate"); s.add_argument("video"); s.add_argument("--at", type=float, default=60)
    s.add_argument("--out", default="calib.json"); s.set_defaults(f=cmd_calibrate)
    s = sp.add_parser("track"); s.add_argument("video")
    s.add_argument("--pose-model", default="yolo11m-pose.pt"); s.add_argument("--ball-model", default="yolo11m.pt")
    s.add_argument("--tracker", default="bytetrack.yaml"); s.add_argument("--imgsz", type=int, default=1280)
    s.add_argument("--min-h", type=float, default=40); s.add_argument("--ball-conf", type=float, default=0.15)
    s.add_argument("--calib", default="calib.json"); s.add_argument("--far-scale", type=float, default=2.0)
    s.add_argument("--far-min-h", type=float, default=15, help="min far-side person height in original pixels")
    s.add_argument("--ball-method", default="both", choices=["yolo", "classic", "both"])
    s.add_argument("--ocr-engine", default="paddle", choices=["paddle", "easy"])
    s.add_argument("--ocr-every", type=int, default=5); s.add_argument("--no-ocr", action="store_true")
    s.add_argument("--gpu", action="store_true"); s.add_argument("--profile")
    s.add_argument("--stride", type=int, default=1, help="process every n-th frame (CPU: 5 = 6 fps for 30 fps video)")
    s.add_argument("--start", type=float, default=0, help="start time in seconds"); s.add_argument("--end", type=float, default=0, help="end time in seconds (0 = to the end)")
    s.add_argument("--conf", type=float, default=0.15, help="person confidence (0.25 lost blockers at the net)")
    s.add_argument("--iou", type=float, default=0.85, help="NMS IoU; high keeps players who overlap across the net")
    s.add_argument("--zoom", action="store_true", help="second look on the same frame: pose on 4K tiles of the net band, ball window (zoom.py)")
    s.add_argument("--video-hi", help="higher-resolution copy of the same video for --zoom (e.g. the 4K download)")
    s.add_argument("--zoom-config", help="json with zoom.ZoomConfig fields (from tools/zoom_tune.py)")
    s.add_argument("--tracks", default="tracks.csv"); s.add_argument("--ball", default="ball.csv")
    s.set_defaults(f=cmd_track)
    s = sp.add_parser("identify"); s.add_argument("--tracks", default="tracks.csv"); s.add_argument("--video")
    s.add_argument("--number"); s.add_argument("--profile"); s.add_argument("--team-thr", type=float, default=0.25)
    s.add_argument("--min-score", type=float, default=3.0); s.add_argument("--min-votes", type=int, default=15)
    s.add_argument("--reid", action="store_true", help="find players also where the number isn't readable (far side), using gallery/")
    s.add_argument("--reid-thr", type=float, default=0.82)
    s.add_argument("--out", default="player_tracks.csv")
    s.set_defaults(f=cmd_identify)
    s = sp.add_parser("events"); s.add_argument("video"); s.add_argument("--calib", default="calib.json")
    s.add_argument("--tracks", default="tracks.csv"); s.add_argument("--ball", default="ball.csv")
    s.add_argument("--player-tracks", default="player_tracks.csv"); s.add_argument("--number")
    s.add_argument("--jump-thr", type=float, default=0.12); s.add_argument("--net-px", type=float, default=150)
    s.add_argument("--refractory", type=float, default=1.0)
    s.add_argument("--pre", type=float, default=2.0); s.add_argument("--post", type=float, default=2.5)
    s.add_argument("--points", default="points.csv")
    s.add_argument("--reception-window", type=float, default=3.0, help="s after their serve that counts as reception")
    s.add_argument("--lineup", default="lineup.json", help="starting line-ups per set (see rotation.py)")
    s.add_argument("--tip-speed", type=float, default=0.45, help="ball speed (body heights / 0.5 s) below which an attack is a tip")
    s.add_argument("--team-thr", type=float, default=0.25)
    s.add_argument("--out", default="events.csv"); s.set_defaults(f=cmd_events)
    s = sp.add_parser("points"); s.add_argument("--calib", default="calib.json")
    s.add_argument("--tracks", default="tracks.csv"); s.add_argument("--ball", default="ball.csv")
    s.add_argument("--team-thr", type=float, default=0.25); s.add_argument("--ball-conf", type=float, default=0.2)
    s.add_argument("--gap", type=float, default=2.5, help="max ball-less gap inside a rally (s)")
    s.add_argument("--min-rally", type=float, default=2.0); s.add_argument("--set-gap", type=float, default=90)
    s.add_argument("--margin", type=float, default=10, help="px beyond end line to count as server")
    s.add_argument("--out", default="points.csv"); s.set_defaults(f=cmd_points)
    s = sp.add_parser("verify"); s.add_argument("video"); s.add_argument("--events", default="events.csv")
    s.add_argument("--tracks", default="tracks.csv"); s.add_argument("--player-tracks", default="player_tracks.csv")
    s.add_argument("--number", default="5"); s.add_argument("--model", default="claude-sonnet-5-5")
    s.add_argument("--n", type=int, default=8); s.add_argument("--dt", type=float, default=0.2)
    s.add_argument("--scale", type=float, default=0.6); s.add_argument("--accept", type=float, default=0.75)
    s.add_argument("--only-missing", action="store_true"); s.set_defaults(f=cmd_verify)
    s = sp.add_parser("clips", help="short clips of one player's actions in a time window")
    s.add_argument("video"); s.add_argument("--events", default="events.csv")
    s.add_argument("--number", default="5", help="5, '5,8' or all")
    s.add_argument("--action", default="all", help="attack,serve,block,reception,dig,set,all — Hebrew: הנחתה,סרב,בלוק,קבלה,הגנה,מסירה,הכל")
    s.add_argument("--start", default="", help="from, e.g. 30:00 or 1:05:00")
    s.add_argument("--end", default="", help="to")
    s.add_argument("--set", default="", help="only this set (needs points.csv when events were built)")
    s.add_argument("--result", default="", help="e.g. kill,error or touch")
    s.add_argument("--before", type=float, default=5.0); s.add_argument("--after", type=float, default=5.0)
    s.add_argument("--height", type=int, default=720); s.add_argument("--title", default="")
    s.add_argument("--out-dir", default="highlights"); s.add_argument("-i", "--interactive", action="store_true")
    s.set_defaults(f=cmd_clips)
    s = sp.add_parser("analyze", help="rotations, momentum, attack/serve maps, block timing")
    s.add_argument("--points", default="points.csv"); s.add_argument("--events", default="events.csv")
    s.add_argument("--out-dir", default="report"); s.set_defaults(f=cmd_analyze)
    s = sp.add_parser("formation", help="rotation from serve-receive formation (5-1), auto line-up + subs")
    s.add_argument("--calib", default="calib.json"); s.add_argument("--tracks", default="tracks.csv")
    s.add_argument("--points", default="points.csv"); s.add_argument("--player-tracks", default="player_tracks.csv")
    s.add_argument("--setter", help="our setter's number (makes the rotation read near-certain)")
    s.add_argument("--out", default="rotations_auto.csv"); s.set_defaults(f=cmd_formation)
    s = sp.add_parser("rotations", help="who stands where on every rally (needs lineup.json + points.csv)")
    s.add_argument("--points", default="points.csv"); s.add_argument("--lineup", default="lineup.json")
    s.add_argument("--out", default="rotations.csv"); s.set_defaults(f=cmd_rotations)
    s = sp.add_parser("review"); s.add_argument("--events", default="events.csv")
    s.add_argument("--out", default="review.html"); s.set_defaults(f=cmd_review)
    s = sp.add_parser("report"); s.add_argument("--events", default="events.csv"); s.add_argument("--points", default="points.csv")
    s.add_argument("--out", default="stats.json"); s.set_defaults(f=cmd_report)
    a = ap.parse_args(); a.f(a)

if __name__ == "__main__":
    main()
