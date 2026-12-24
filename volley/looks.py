"""looks.py - how a player looks when his number is hidden: shoes, socks, shorts, arms.

A blocker's number is covered by the net, by his own arms or by the attacker in front of him, exactly at the moment that
counts. His shoes are not. Nobody has to describe them: in every match there are thousands of moments in which the number
IS readable, and those moments teach a small classifier what each player looks like in this match.

    look(img, kp, box) -> feature vector (colours of the feet, lower legs, shorts, shirt, forearms and the body shape)
    Looks().fit(X, numbers, groups)   learn from the readable moments;  .loglik(X) -> log evidence per number
"""
import numpy as np

HUES = 12                                        # hue bins; pixels without colour go to dark / grey / white


def _hist(img, x, y, rx, ry):
    """share of every colour in a small ellipse-like box; None when it is outside the picture."""
    import cv2
    H, W = img.shape[:2]; x0, x1, y0, y1 = int(max(0, x - rx)), int(min(W, x + rx)), int(max(0, y - ry)), int(min(H, y + ry))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    q = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3); h, s, v = q[:, 0].astype(int), q[:, 1], q[:, 2]
    b = np.where(v < 60, HUES, np.where(s < 60, np.where(v < 160, HUES + 1, HUES + 2), h * HUES // 180))
    return np.bincount(b, minlength=HUES + 3) / len(b)


PARTS = ["shin", "thigh", "shirt", "arm"]
SHOE = 18                                        # finer hue bins for the shoes, strong colours only


def _shoe(img, x, y, r):
    """strong colours around one ankle, 10 degrees of hue each, then dark and white: share of the pixels."""
    import cv2
    H, W = img.shape[:2]; x0, x1, y0, y1 = int(max(0, x - .8 * r)), int(min(W, x + .8 * r)), int(max(0, y - .3 * r)), int(min(H, y + 1.1 * r))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    q = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3); h, s, v = q[:, 0].astype(int), q[:, 1], q[:, 2]; k = (s > 110) & (v > 80)
    return np.r_[np.bincount(h[k] * SHOE // 180, minlength=SHOE) / len(q), (v < 55).mean(), ((s < 50) & (v > 165)).mean()]


def look(img, kp, box):
    """img: any picture, kp (17x3) and box in its pixels. -> vector; unseen parts are NaN."""
    k = np.asarray(kp, float); ok = k[:, 2] > .3; n = HUES + 3; out = []
    leg = [np.linalg.norm(k[a, :2] - k[b, :2]) for a, b in ((15, 13), (16, 14)) if ok[a] and ok[b]]; s = max(4., np.mean(leg) if leg else (box[3] - box[1]) * .22)
    P = {p: [] for p in PARTS}; shoes = []
    for a, b, h in ((15, 13, 11), (16, 14, 12)):
        if ok[a]:
            f = _shoe(img, k[a, 0], k[a, 1], .42 * s)
            if f is not None:
                shoes.append(f)
        if ok[a] and ok[b]:
            P["shin"].append((*(k[a, :2] * .5 + k[b, :2] * .5), .16 * s, .3 * s))
        if ok[b] and ok[h]:
            P["thigh"].append((*(k[b, :2] * .4 + k[h, :2] * .6), .2 * s, .25 * s))
    if ok[[5, 6, 11, 12]].all():
        P["shirt"].append((*k[[5, 6, 11, 12], :2].mean(0), .35 * s, .4 * s))
    for w, e in ((9, 7), (10, 8)):
        if ok[w] and ok[e]:
            P["arm"].append((*(k[w, :2] * .5 + k[e, :2] * .5), .12 * s, .2 * s))
    out += [np.max(shoes, 0), np.mean(shoes, 0)] if shoes else [np.full(2 * SHOE + 4, np.nan)]      # one shoe is often hidden, so the better one counts too
    for p in PARTS:
        h = [x for x in (_hist(img, *q) for q in P[p]) if x is not None]; out.append(np.mean(h, 0) if h else np.full(n, np.nan))
    sh = np.linalg.norm(k[5, :2] - k[6, :2]) if ok[5] and ok[6] else np.nan; hi = np.linalg.norm(k[11, :2] - k[12, :2]) if ok[11] and ok[12] else np.nan
    tr = np.linalg.norm(k[[5, 6], :2].mean(0) - k[[11, 12], :2].mean(0)) if ok[[5, 6, 11, 12]].all() else np.nan
    return np.concatenate(out + [[sh / s, hi / s, tr / s]]).astype(np.float32)


class Looks:
    """one classifier for the whole match; probabilities are tempered so that ten frames of one jump are not ten proofs."""
    def __init__(self, numbers):
        self.numbers = list(numbers); self.m = None

    def fit(self, X, y, w=None):
        from sklearn.ensemble import ExtraTreesClassifier
        X = np.nan_to_num(X, nan=-1.); self.m = ExtraTreesClassifier(300, min_samples_leaf=5, class_weight="balanced", max_features=.3, n_jobs=-1, random_state=0).fit(X, y, w)
        self.numbers = list(self.m.classes_); return self

    def proba(self, X):
        return self.m.predict_proba(np.nan_to_num(X, nan=-1.))
