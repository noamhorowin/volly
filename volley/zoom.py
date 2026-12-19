"""zoom.py - a second, high-resolution look at the parts of the frame that matter.

Why
---
The match camera stands behind the near end line. Everything that decides a point at the net
(blocks, quick attacks, the set) happens in a band about 1100 x 450 px of the 1920 x 1080 frame,
where 4-8 players from BOTH teams overlap. Running the pose model on the whole frame has three
problems there, all measured on set 1 (see docs/FIX_LOOP.md):

  1. Detail: at imgsz 1280 the frame is shrunk to 2/3, so a far-side player at the net is ~60 px
     tall and his wrists are 2-3 px. Keypoints (wrists, ankles) are what jump/arms-up need.
  2. Overlap: a blocker and the attacker on the other side of the net overlap in the image.
     Standard NMS keeps only one of two boxes that overlap a lot, so during a block one of the
     players simply disappears (2.8 people per frame at the net instead of 5-6).
  3. Ball: the ball is ~12 px in 1080p and blurred; the generic detector found it in 442 of
     ~7700 frames of set 1.

What this module does with the SAME frame
-----------------------------------------
  * people(): cuts the net band of the 4K frame into overlapping tiles and runs pose on each
    tile at the tile's own size - the model sees the players 2-3x bigger. Tile detections are
    mapped back to 1080p coordinates and merged with the full-frame detections.
  * merge(): duplicates are removed by comparing KEYPOINTS, not only boxes. Two detections
    are the same person only if their boxes overlap AND their skeletons coincide. A blocker
    and an attacker overlap in the box but have different skeletons, so both are kept.
  * ball(): a small window around where the ball is expected (last position + velocity),
    cut from the 4K frame and enlarged, then the detector runs only there. When the ball is
    lost, it falls back to the full frame.
  * refine(): optional - re-runs pose on an enlarged crop around one player (for the chosen
    player away from the net: serve, reception).

All the knobs (tile size, overlap, margins, confidences) are in ZoomConfig; tools/zoom_tune.py
searches for the best values against hand-checked moments of the match.
"""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class ZoomConfig:
    hi_scale: float = 2.0          # hi-res frame pixels per 1080p pixel (4K source = 2.0)
    band: tuple = (380, 230, 1500, 720)   # net band in 1080p coords (x1, y1, x2, y2); from calib if None
    tile: int = 640                # tile size in HI-RES pixels (model input = tile, no shrinking)
    overlap: float = 0.25          # tile overlap fraction
    tile_imgsz: int = 640          # model input size for a tile
    conf: float = 0.15             # person confidence (tiles and full frame)
    iou: float = 0.85              # model-internal NMS IoU; high = keep overlapping people
    dup_iou: float = 0.45          # our merge: boxes at least this overlapping...
    dup_kp: float = 0.12           # ...and skeletons closer than this * body height are one person
    ball_win: int = 160            # ball search window, 1080p px (square)
    ball_imgsz: int = 640
    ball_conf: float = 0.10
    ball_lost: int = 6             # frames without ball before searching the full frame again
    refine_margin: float = 0.3


def band_from_calib(calib, pad_up=260, pad_down=150, pad_x=140):
    """net band: from above the far blockers' hands to below the near blockers' feet."""
    (ax, ay), (bx, by) = calib["net_top"]
    fy = calib["net_floor_left"][1]
    return (int(min(ax, bx) - pad_x), int(min(ay, by) - pad_up),
            int(max(ax, bx) + pad_x), int(fy + pad_down))


def tiles(band, cfg):
    """overlapping tiles (x1, y1, x2, y2) in HI-RES coords covering the band."""
    s = cfg.hi_scale
    X1, Y1, X2, Y2 = [int(v * s) for v in band]
    T = cfg.tile; step = max(32, int(T * (1 - cfg.overlap)))
    xs = list(range(X1, max(X1 + 1, X2 - T + 1), step)) or [X1]
    ys = list(range(Y1, max(Y1 + 1, Y2 - T + 1), step)) or [Y1]
    if xs[-1] + T < X2: xs.append(X2 - T)
    if ys[-1] + T < Y2: ys.append(Y2 - T)
    return [(x, y, x + T, y + T) for y in ys for x in xs]


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, union), inter / max(1e-6, small)


def _kp_dist(ka, kb, h):
    """mean distance of keypoints visible in both skeletons, in body heights (inf if none shared)."""
    m = (ka[:, 2] > 0.3) & (kb[:, 2] > 0.3)
    if m.sum() < 3:
        return np.inf
    return float(np.linalg.norm(ka[m, :2] - kb[m, :2], axis=1).mean() / max(1.0, h))


def merge(dets, cfg):
    """dets: list of (box[4], conf, kp[17,3], source). Keep the best of each person.
    Same person = boxes overlap (IoU, or one mostly inside the other: a tile cut him in half)
    AND the shared keypoints coincide. Overlap without matching skeletons = two people."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i][1] * (1.1 if dets[i][3] == "tile" else 1.0))
    keep = []
    for i in order:
        b, c, k, _ = dets[i]
        h = b[3] - b[1]
        dup = False
        for j in keep:
            bj, cj, kj, _ = dets[j]
            iou, inside = _iou(b, bj)
            if iou < cfg.dup_iou and inside < 0.8:
                continue
            d = _kp_dist(k, kj, max(h, bj[3] - bj[1]))
            if d < cfg.dup_kp or (d == np.inf and iou > 0.7):
                dup = True; break
        if not dup:
            keep.append(i)
    return [dets[i] for i in keep]


def _people_from_result(r, sx=1.0, ox=0.0, oy=0.0, src="full"):
    out = []
    if r.boxes is None or len(r.boxes) == 0:
        return out
    B = r.boxes.xyxy.cpu().numpy(); C = r.boxes.conf.cpu().numpy()
    K = r.keypoints.data.cpu().numpy().copy() if r.keypoints is not None else np.zeros((len(B), 17, 3))
    for b, c, k in zip(B, C, K):
        b = b / sx + [ox, oy, ox, oy]
        k[:, 0] = k[:, 0] / sx + ox; k[:, 1] = k[:, 1] / sx + oy
        out.append((b, float(c), k, src))
    return out


def _drop_cut(dets, tile_lo, band_lo, margin=4):
    """a tile detection touching an INNER tile edge is a cut-off person; the neighbour tile
    (overlap) or the full frame has him whole."""
    x1, y1, x2, y2 = tile_lo; bx1, by1, bx2, by2 = band_lo
    keep = []
    for d in dets:
        b = d[0]
        cut = ((b[0] - x1 < margin and x1 > bx1 + 1) or (x2 - b[2] < margin and x2 < bx2 - 1) or
               (b[1] - y1 < margin and y1 > by1 + 1) or (y2 - b[3] < margin and y2 < by2 - 1))
        if not cut:
            keep.append(d)
    return keep


class Zoomer:
    def __init__(self, pose_model, ball_model=None, cfg=None, calib=None):
        self.pose, self.ballm = pose_model, ball_model
        self.cfg = cfg or ZoomConfig()
        if calib and (self.cfg.band is None):
            self.cfg.band = band_from_calib(calib)
        self.ball_state = None      # (x, y, vx, vy, frames_since_seen) in 1080p coords
        self.stats = {"tiles": 0, "ball_zoom": 0, "ball_full": 0}

    # ---------------------------------------------------------------- people
    def people(self, hi, lo, full_result=None, full_imgsz=1280):
        """hi: high-res frame (4K), lo: the same frame in 1080p. Returns merged detections in
        1080p coords: list of (box, conf, kp, source)."""
        cfg = self.cfg; s = cfg.hi_scale
        if full_result is None:
            full_result = self.pose.predict(lo, classes=[0], conf=cfg.conf, iou=cfg.iou,
                                            imgsz=full_imgsz, verbose=False)[0]
        dets = _people_from_result(full_result, src="full")
        T = tiles(cfg.band, cfg)
        crops = [hi[y1:y2, x1:x2] for x1, y1, x2, y2 in T]
        res = self.pose.predict(crops, classes=[0], conf=cfg.conf, iou=cfg.iou,
                                imgsz=cfg.tile_imgsz, verbose=False)
        self.stats["tiles"] += len(T)
        for (x1, y1, x2, y2), r in zip(T, res):
            td = _people_from_result(r, sx=s, ox=x1 / s, oy=y1 / s, src="tile")
            dets += _drop_cut(td, (x1 / s, y1 / s, x2 / s, y2 / s), cfg.band)
        return merge(dets, cfg)

    # ---------------------------------------------------------------- one player
    def refine(self, hi, box):
        """re-run pose on an enlarged crop around one 1080p box; returns (box, conf, kp) or None."""
        cfg = self.cfg; s = cfg.hi_scale
        x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1; m = cfg.refine_margin
        X1, Y1 = int(max(0, (x1 - m * w) * s)), int(max(0, (y1 - m * h) * s))
        X2, Y2 = int(min(hi.shape[1], (x2 + m * w) * s)), int(min(hi.shape[0], (y2 + m * h) * s))
        r = self.pose.predict(hi[Y1:Y2, X1:X2], classes=[0], conf=cfg.conf, imgsz=cfg.tile_imgsz,
                              verbose=False)[0]
        best, bi = None, 0.3
        for d in _people_from_result(r, sx=s, ox=X1 / s, oy=Y1 / s, src="refine"):
            iou, _ = _iou(d[0], box)
            if iou > bi:
                best, bi = d[:3], iou
        return best

    # ---------------------------------------------------------------- ball
    def ball(self, hi, lo, full_imgsz=1280):
        """returns (x, y, r, conf, source) in 1080p coords, or None."""
        cfg = self.cfg; s = cfg.hi_scale
        st = self.ball_state
        if st is not None and st[4] < cfg.ball_lost and self.ballm is not None:
            px, py = st[0] + st[2] * (st[4] + 1), st[1] + st[3] * (st[4] + 1)   # constant velocity
            W = cfg.ball_win * (1 + 0.5 * st[4])                                # widen while lost
            X1 = int(np.clip((px - W / 2) * s, 0, hi.shape[1] - 2)); Y1 = int(np.clip((py - W / 2) * s, 0, hi.shape[0] - 2))
            X2 = int(min(hi.shape[1], X1 + W * s)); Y2 = int(min(hi.shape[0], Y1 + W * s))
            r = self.ballm.predict(hi[Y1:Y2, X1:X2], classes=[32], conf=cfg.ball_conf,
                                   imgsz=cfg.ball_imgsz, verbose=False)[0]
            self.stats["ball_zoom"] += 1
            hit = self._best_ball(r, s, X1 / s, Y1 / s, (px, py))
            if hit is not None:
                return self._ball_update(hit, "zoom")
            self.ball_state = (st[0], st[1], st[2], st[3], st[4] + 1)
            return None
        if self.ballm is None:
            return None
        r = self.ballm.predict(lo, classes=[32], conf=cfg.ball_conf, imgsz=full_imgsz, verbose=False)[0]
        self.stats["ball_full"] += 1
        hit = self._best_ball(r, 1.0, 0, 0, None)
        if hit is not None:
            return self._ball_update(hit, "full")
        if st is not None:
            self.ball_state = (st[0], st[1], st[2], st[3], st[4] + 1)
        return None

    @staticmethod
    def _best_ball(r, sx, ox, oy, near):
        if r.boxes is None or len(r.boxes) == 0:
            return None
        B = r.boxes.xyxy.cpu().numpy() / sx + [ox, oy, ox, oy]; C = r.boxes.conf.cpu().numpy()
        cx, cy = (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2
        score = C.copy()
        if near is not None:                       # prefer the candidate close to the prediction
            score = C - 0.002 * np.hypot(cx - near[0], cy - near[1])
        j = int(np.argmax(score))
        return float(cx[j]), float(cy[j]), float((B[j, 2] - B[j, 0]) / 2), float(C[j])

    def _ball_update(self, hit, src):
        x, y, rad, c = hit; st = self.ball_state
        if st is not None and st[4] < self.cfg.ball_lost:
            n = st[4] + 1
            vx, vy = (x - st[0]) / n, (y - st[1]) / n
        else:
            vx = vy = 0.0
        self.ball_state = (x, y, vx, vy, 0)
        return x, y, rad, c, src


class Dets:
    """minimal detections object for ultralytics' BYTETracker (conf, cls, xywh, xyxy, indexing)."""
    def __init__(self, boxes, conf):
        self.xyxy = np.asarray(boxes, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), np.float32)
        b = self.xyxy
        self.xywh = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                              b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1) if len(b) else np.zeros((0, 4), np.float32)
        self.data = np.concatenate([self.xyxy, self.conf[:, None], self.cls[:, None]], 1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        d = Dets(self.xyxy[m], self.conf[m]); return d


def make_tracker(fps=30, buffer_s=1.0):
    from types import SimpleNamespace
    from ultralytics.trackers.byte_tracker import BYTETracker
    args = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=0.25, track_low_thresh=0.1,
                           new_track_thresh=0.25, track_buffer=int(buffer_s * fps), match_thresh=0.8,
                           fuse_score=True)
    return BYTETracker(args)   # track_buffer is already in frames


def track_step(tracker, dets):
    """dets from Zoomer.people -> list of (tid, det). Detections the tracker did not confirm get tid -1."""
    if not dets:
        tracker.update(Dets(np.zeros((0, 4)), np.zeros(0)), None)
        return []
    out = tracker.update(Dets([d[0] for d in dets], [d[1] for d in dets]), None)
    ids = {int(row[-1]): int(row[4]) for row in out}
    return [(ids.get(i, -1), d) for i, d in enumerate(dets)]


def config_dict(cfg):
    return asdict(cfg)
