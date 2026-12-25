"""view.py - any camera position. The rules of the automatic chain were written for one view (behind the end line, net
straight across the picture). For another view two maps bring everything into that reference view, and the rules stay as they are:

  on the floor   court lines -> metres -> where the same feet would be in the reference picture (serve formations)
  at the net     the net itself -> the net of the reference picture (who jumped, hands over the tape, attack or block)

calib.json of a match filmed from another place (calibrate.py writes it) needs, in pixels of the 1080p picture:
  court_corners  [near left, near right, far right, far left], seen by the team on the near side looking at the net
  net_quad       [top left, top right, bottom right, bottom left] of the net where the antennas are
  ours_hsv       optional [h low, h high, s min, v min] of our shirt (OpenCV units)
  bench          optional "right" when benches and second referee are on the right of the picture (reference: left)
  action_region  optional [x1, y1, x2, y2] in which the action model looks; found from the court when it is not given
Without net_quad the match is in the reference view and nothing changes.
"""
import json

import numpy as np

REF_CORNERS = [[233.5, 839.6], [1593.9, 808.9], [1131.6, 505.8], [733.3, 513.1]]    # calib.json, fitted to ten crossings of the court lines (within 3 px)
REF_NET = [[592, 411], [1258, 411], [1258, 485], [592, 485]]        # antennas of the reference view, tape top and bottom
TAPE, NET = 2.43, 1.0                                                # height of the tape and of the net, metres
UV = np.float32([[0, 18], [9, 18], [9, 0], [0, 0]])


def _map(M, P):
    P = np.asarray(P, float).reshape(-1, 2); q = np.c_[P, np.ones(len(P))] @ np.asarray(M, float).T; return q[:, :2] / q[:, 2:]


class View:
    def __init__(self, calib):
        import cv2
        c = json.load(open(calib)) if isinstance(calib, str) else calib
        self.calib = c; self.custom = "net_quad" in c; self.ours = c.get("ours_hsv", [100, 130, 90, 35])
        self.mirror = c.get("bench", "left") == "right"
        self.court = cv2.getPerspectiveTransform(np.float32(c["court_corners"]), UV)                 # picture -> metres
        self.quad = np.float32(c.get("net_quad", REF_NET)); self.net = cv2.getPerspectiveTransform(self.quad, np.float32(REF_NET))
        self.floor = np.linalg.inv(self.court); self.ref_floor = np.linalg.inv(cv2.getPerspectiveTransform(np.float32(REF_CORNERS), UV))
        self.k = np.mean([self._net_px(self.quad, u) * self._depth(self.floor, u, 9) for u in (0, 9)])       # pixels per metre = k / depth
        self.ref_k = np.mean([self._net_px(np.float32(REF_NET), u) * self._depth(self.ref_floor, u, 9) for u in (0, 9)])
        self.region = c.get("action_region") or (self._window() if self.custom else [192, 200, 1728, 1088])

    @staticmethod
    def _depth(F, u, v):
        return F[2, 0] * np.asarray(u, float) + F[2, 1] * np.asarray(v, float) + F[2, 2]

    @staticmethod
    def _net_px(q, u):
        a, b = (q[0], q[3]) if u == 0 else (q[1], q[2]); return np.linalg.norm(a - b) / NET

    def _window(self):
        """where the action model looks: the near half and the net, at the magnification it was tested at (a player about 120 pixels high)."""
        F = np.r_[_map(self.floor, [(u, v) for u in (0, 9) for v in (9, 18)]), self.quad]; s = float(self.px_per_m(4.5, 9)); w = float(np.clip(1024 * self.px_per_m(4.5, 13.5) * 1.9 / 120, 900, 1920)); h = min(w * 888 / 1536, 1080)
        x = np.clip((F[:, 0].min() + F[:, 0].max()) / 2 - w / 2, 0, 1920 - w); y = np.clip((self.quad[:2, 1].min() - 1.3 * s + F[:, 1].max() + 10) / 2 - h / 2, 0, 1080 - h)
        return [int(v) // 2 * 2 for v in (x, y, x + w, y + h)]

    def uv(self, boxes):
        """court metres of the feet."""
        b = np.asarray(boxes, float).reshape(-1, 4); return _map(self.court, np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]])

    def px_per_m(self, u, v):
        return self.k / self._depth(self.floor, u, v)

    def people_to_ref(self, boxes):
        """the same people as the reference camera would see them: feet by the floor, size by the distance."""
        b = np.asarray(boxes, float).reshape(-1, 4); w = self.uv(b); u, v = np.clip(w[:, 0], -12, 21), np.clip(w[:, 1], -8, 21.5)
        f = _map(self.ref_floor, np.c_[9 - u if self.mirror else u, v]); s = np.clip(self.ref_k / self._depth(self.ref_floor, u, v) / np.maximum(self.px_per_m(u, v), 1), .2, 5)
        W, H = (b[:, 2] - b[:, 0]) * s, (b[:, 3] - b[:, 1]) * s
        return np.c_[f[:, 0] - W / 2, f[:, 1] - H, f[:, 0] + W / 2, f[:, 1]]

    def at_net(self, P):
        """picture points -> points of the reference picture, exact for everything in the plane of the net."""
        return _map(self.net, P)

    def box_at_net(self, b):
        x1, y1, x2, y2 = [float(v) for v in b]; m = (x1 + x2) / 2; q = self.at_net([[x1, (y1 + y2) / 2], [x2, (y1 + y2) / 2], [m, y1], [m, y2]])
        return np.array([min(q[0, 0], q[1, 0]), q[2, 1], max(q[0, 0], q[1, 0]), q[3, 1]])

    def tape(self, x):
        """(y of the tape, pixels per metre relative to the reference net) at this x of the picture."""
        q = self.quad; f = (x - q[0, 0]) / (q[1, 0] - q[0, 0]); a, b = self._net_px(q, 0), self._net_px(q, 9); r = REF_NET[3][1] - REF_NET[0][1]
        return float(q[0, 1] + f * (q[1, 1] - q[0, 1])), float(np.clip(a + f * (b - a), .8 * min(a, b), 1.25 * max(a, b)) / r)

    def end_line_window(self, near):
        """x, y, w, h (1080p) of the zone behind an end line, with room for standing players."""
        v = 18 if near else 0; o = 3.2 if near else -3.2; P = np.array([(u, w) for u in (-.5, 9.5) for w in (v, v + o)]); F = _map(self.floor, P); s = self.px_per_m(P[:, 0], P[:, 1])
        x1, x2 = (F[:, 0] - .5 * s).min(), (F[:, 0] + .5 * s).max(); y1, y2 = (F[:, 1] - 2.3 * s).min(), (F[:, 1] + .2 * s).max()
        x1, x2, y1, y2 = max(0, x1), min(1920, x2), max(0, y1), min(1080, y2); return x1, y1, x2 - x1, y2 - y1

    def shirt(self, hsv):
        """share of pixels in our shirt colour."""
        h0, h1, s, v = self.ours; H, S, Vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]; return float(((H > h0) & (H < h1) & (S > s) & (Vv > v)).mean())
