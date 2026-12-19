"""Classic (no-training) volleyball tracker.

Why: a generic detector (YOLO 'sports ball') misses a small, fast, motion-blurred ball,
especially on the far side of the net. This tracker instead uses what a ball *does*:
  1. candidates  - small, roughly round blobs that MOVE (3-frame differencing), not too big
                   to be a player's arm, in the expected brightness range of the ball;
  2. trajectories- link candidates frame to frame with a constant-acceleration prediction
                   (gravity is ~constant in image space over a short flight) and gating;
  3. selection   - keep long, smooth tracks (a flight is >=5 frames and fits a parabola);
                   per frame the best-supported track wins.
Contacts (where a player touched the ball) show up as sharp changes of the trajectory's
velocity, which vstats.py uses to confirm attacks/blocks/sets.
"""
import numpy as np


def candidates(prev2, prev, cur, min_r=2, max_r=14, diff_thr=22):
    """moving round blobs in `cur` (grayscale uint8 frames)."""
    import cv2
    d1 = cv2.absdiff(cur, prev)
    d2 = cv2.absdiff(prev, prev2)
    m = cv2.bitwise_and(cv2.threshold(d1, diff_thr, 255, cv2.THRESH_BINARY)[1],
                        cv2.threshold(cv2.absdiff(cur, prev2), diff_thr, 255, cv2.THRESH_BINARY)[1])
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        r = (w + h) / 4
        if not (min_r <= r <= max_r):
            continue
        fill = area / max(1, w * h)                    # round blob ~0.6-0.8, limbs are thin
        aspect = max(w, h) / max(1, min(w, h))
        if fill < 0.35 or aspect > 2.5:
            continue
        out.append((float(cent[i][0]), float(cent[i][1]), float(r)))
    return out


def link(frames_cands, max_gap=3, gate=60.0, min_len=5):
    """frames_cands: list of (frame_idx, [(x,y,r),...]) -> list of tracks [(frame,x,y,r),...]."""
    active, done = [], []
    for f, cands in frames_cands:
        # predicted position of every active track
        preds = []
        for tr in active:
            pts = tr[-3:]
            dt = f - tr[-1][0]
            if len(pts) >= 3:
                (f0, x0, y0, _), (f1, x1, y1, _), (f2, x2, y2, _) = pts
                px = x2 + (x2 - x1) * dt + 0.5 * (x2 - 2 * x1 + x0) * dt * dt
                py = y2 + (y2 - y1) * dt + 0.5 * (y2 - 2 * y1 + y0) * dt * dt
            elif len(pts) == 2:
                (f1, x1, y1, _), (f2, x2, y2, _) = pts
                px, py = x2 + (x2 - x1) * dt, y2 + (y2 - y1) * dt
            else:
                px, py = tr[-1][1], tr[-1][2]
            g = (gate if len(tr) >= 3 else gate * 0.6) * max(1, dt)
            preds.append((px, py, g))
        # global greedy matching: smallest normalised distance first, longer tracks win ties
        pairs = []
        for i, (px, py, g) in enumerate(preds):
            for j, (x, y, r) in enumerate(cands):
                dd = np.hypot(x - px, y - py)
                if dd < g:
                    pairs.append((dd / g - 0.01 * min(len(active[i]), 20), i, j))
        pairs.sort()
        ut, uc = set(), set()
        for _, i, j in pairs:
            if i in ut or j in uc:
                continue
            ut.add(i); uc.add(j); active[i].append((f, *cands[j]))
        for j, c in enumerate(cands):
            if j not in uc:
                active.append([(f, *c)])
        still = []
        for tr in active:
            (done if f - tr[-1][0] > max_gap else still).append(tr)
        active = still
    done += active
    good = []
    for tr in done:
        if len(tr) < min_len:
            continue
        for seg in _split_smooth(tr, min_len):
            good.append(seg)
    return good


def _fit_res(a):
    t = a[:, 0] - a[0, 0]
    deg = 2 if len(a) >= 4 else 1
    rx = a[:, 1] - np.polyval(np.polyfit(t, a[:, 1], deg), t)
    ry = a[:, 2] - np.polyval(np.polyfit(t, a[:, 2], deg), t)
    return np.hypot(rx, ry)


def _split_smooth(tr, min_len, tol=6.0):
    """cut a linked track into smooth flights: at contacts (abrupt turns) and by dropping
    stray points that a noise blob added, so each returned segment fits one parabola."""
    pieces, cur = [], [tr[0]]
    cuts = set(contacts(tr)) if len(tr) >= 5 else set()
    for p in tr[1:]:
        if int(p[0]) in cuts and len(cur) >= 2:
            pieces.append(cur); cur = [cur[-1]]          # the contact point ends one flight, starts the next
        cur.append(p)
    pieces.append(cur)
    out = []
    for pc in pieces:
        a = np.array(pc)
        for _ in range(max(1, len(a) // 5)):             # drop up to 20% outliers, worst first
            if len(a) < min_len:
                break
            r = _fit_res(a)
            if r.max() <= tol:
                break
            a = np.delete(a, int(r.argmax()), axis=0)
        if len(a) >= min_len and _fit_res(a).max() <= tol * 1.5:
            out.append([tuple(x) for x in a])
    return out


def best_per_frame(tracks):
    """one ball per frame: the point from the longest track covering that frame."""
    best = {}
    for tr in sorted(tracks, key=len):
        for f, x, y, r in tr:
            best[int(f)] = (x, y, r, min(1.0, len(tr) / 15))
    return best


def contacts(track, min_turn_deg=35):
    """frames where the flight direction/speed changes abruptly (a touch)."""
    a = np.array(track)
    out = []
    for i in range(2, len(a) - 2):
        v1 = a[i, 1:3] - a[i - 2, 1:3]
        v2 = a[i + 2, 1:3] - a[i, 1:3]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1 or n2 < 1:
            continue
        ang = np.degrees(np.arccos(np.clip(v1 @ v2 / (n1 * n2), -1, 1)))
        if ang > min_turn_deg or n2 / n1 > 2.2:
            out.append(int(a[i, 0]))
    return out
