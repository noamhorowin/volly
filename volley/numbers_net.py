"""numbers_net.py - reads the number on a volleyball shirt (0 = nothing readable, 1..99).

A small network trained on 120,000 drawn shirts (random numbers, fonts, folds, blur, net tape, arms) and then on
hand-labelled shirts from the 17/12/2026 match. On sets it had not seen: 90-94 % of the readable numbers right
(48 % before the real shirts). The input is a 64x64 upright cut of the back or chest, see torso().
"""
import os
import numpy as np

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "numbers.pt")
_net = None


def build():
    import torch.nn as nn

    def cb(i, o, s=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Net(nn.Module):
        def __init__(self, n=100):
            super().__init__()
            self.f = nn.Sequential(cb(3, 32, 2), cb(32, 48), cb(48, 64, 2), cb(64, 96), cb(96, 128, 2), cb(128, 160))
            self.d = nn.Dropout(.3); self.o = nn.Linear(160 * 64, n)

        def forward(self, x):
            return self.o(self.d(self.f(x / 127.5 - 1).flatten(1)))
    return Net()


def torso(im, k, up=(-0.05, 1.0), side=.12, size=64):
    """upright cut between shoulders and hips. k: 17x3 key points (x, y, confidence) in the image."""
    import cv2
    k = np.asarray(k, float)
    if k[[5, 6, 11, 12], 2].min() < .3:
        return None
    p = k[:, :2]; sh, hp = (p[5] + p[6]) / 2, (p[11] + p[12]) / 2; L = np.linalg.norm(hp - sh)
    if L < 18:
        return None
    ax = (hp - sh) / L; nx = np.array([ax[1], -ax[0]])
    w = max(np.linalg.norm(p[5] - p[6]), np.linalg.norm(p[11] - p[12]), .45 * L) * (1 + 2 * side)
    a, b = sh + ax * L * up[0], sh + ax * L * up[1]
    src = np.float32([a - nx * w / 2, a + nx * w / 2, b + nx * w / 2, b - nx * w / 2]); H = 96
    cw = int(np.clip(H * w / (L * (up[1] - up[0])), 24, 160))
    M = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [cw, 0], [cw, H], [0, H]]))
    c = cv2.warpPerspective(im, M, (cw, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


def read(cuts):
    """list of 64x64 BGR cuts -> array n x 100 of probabilities."""
    global _net
    import torch
    if _net is None:
        _net = build(); _net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(W, map_location="cpu").items()}); _net.eval()
    if not len(cuts):
        return np.zeros((0, 100))
    x = torch.from_numpy(np.stack(cuts)).permute(0, 3, 1, 2).float()
    with torch.no_grad():
        return torch.softmax(_net(x), 1).numpy()
