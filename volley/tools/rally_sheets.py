"""Find rallies from data/motion4fps.npy and make contact sheets (4x4) of the serve moment of each rally,
so a person (or Claude) can read who served each rally -> who won the previous one (side-out rule).
Output: data/rallies.csv, data/sheets/sheet_XX.jpg"""
import glob, os, subprocess, sys
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS = 4
m = np.load(os.path.join(P, "data", "motion4fps.npy"))
video = os.path.join(P, "data", "game.f614.mp4")
ff = glob.glob(os.path.join(P, ".venv", "Lib", "site-packages", "imageio_ffmpeg", "binaries", "ffmpeg*.exe"))[0]

# per-second max motion, smoothed threshold relative to the video's own level
sec = m[: len(m) // FPS * FPS].reshape(-1, FPS).max(1)
thr = float(sys.argv[1]) if len(sys.argv) > 1 else np.percentile(sec, 55)
gap, minlen = 3, 4
rallies, cur = [], None
for t, v in enumerate(sec):
    if v >= thr:
        if cur and t - cur[1] <= gap:
            cur[1] = t
        else:
            if cur:
                rallies.append(cur)
            cur = [t, t]
if cur:
    rallies.append(cur)
rallies = [r for r in rallies if r[1] - r[0] >= minlen]
# a long rally often has a quiet moment (ball high, defence far from the net) that splits it in two;
# a real gap between rallies is >= ~12 s (point, celebration, walk to serve), so join pieces < 8 s apart
merged = []
for r in rallies:
    if merged and r[0] - merged[-1][1] < 8:
        merged[-1][1] = r[1]
    else:
        merged.append(list(r))
rallies = merged
with open(os.path.join(P, "data", "rallies.csv"), "w") as f:
    f.write("i,start,end\n")
    for i, (a, b) in enumerate(rallies):
        f.write(f"{i},{a},{b}\n")
print(len(rallies), "rallies, thr", round(thr, 2))

out = os.path.join(P, "data", "sheets")
tiles = os.path.join(out, "tiles")
os.makedirs(tiles, exist_ok=True)
from PIL import Image, ImageDraw, ImageFont
try:
    font = ImageFont.truetype("arial.ttf", 26)
except OSError:
    font = ImageFont.load_default()
names = []
for i, (a, b) in enumerate(rallies):
    t = max(0, a - 1.5)                       # just before the ball reaches the net: server visible
    f = os.path.join(tiles, f"{i:04d}.jpg")
    if not os.path.exists(f):
        subprocess.run([ff, "-v", "error", "-y", "-ss", str(t), "-i", video, "-frames:v", "1",
                        "-vf", "scale=480:270", f])
    names.append((f, f"{i}  {int(t//3600)}:{int(t%3600//60):02d}:{int(t%60):02d}"))
for s0 in range(0, len(names), 16):
    sheet = Image.new("RGB", (4 * 480, 4 * 270))
    for k, (f, lab) in enumerate(names[s0:s0 + 16]):
        if not os.path.exists(f):
            continue
        im = Image.open(f).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 200, 34], fill=(0, 0, 0))
        d.text((6, 4), lab, fill=(255, 255, 0), font=font)
        sheet.paste(im, ((k % 4) * 480, (k // 4) * 270))
    sheet.save(os.path.join(out, f"sheet_{s0//16:02d}.jpg"), quality=85)
print("sheets:", (len(names) + 15) // 16)
