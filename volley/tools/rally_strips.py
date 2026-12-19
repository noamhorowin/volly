"""Film strips to check rallies by eye: for rallies i0..i1 (data/rallies.csv) one row per rally with
frames at start-3s, start-1s, start+1s, middle, end, end+2s. 4 rallies per image -> data/strips/strip_<i>.jpg
Usage: python tools/rally_strips.py 226 262"""
import csv, glob, os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
video = os.path.join(P, "data", "game.f614.mp4")
ff = glob.glob(os.path.join(P, ".venv", "Lib", "site-packages", "imageio_ffmpeg", "binaries", "ffmpeg*.exe"))[0]
R = {int(r["i"]): (float(r["start"]), float(r["end"])) for r in csv.DictReader(open(os.path.join(P, "data", "rallies.csv")))}
i0, i1 = int(sys.argv[1]), int(sys.argv[2])
out = os.path.join(P, "data", "strips"); os.makedirs(out, exist_ok=True)
tmp = os.path.join(out, "f.jpg")
try:
    font = ImageFont.truetype("arial.ttf", 22)
except OSError:
    font = ImageFont.load_default()
W, H = 320, 180
ids = [i for i in range(i0, i1 + 1) if i in R]
for k in range(0, len(ids), 4):
    sheet = Image.new("RGB", (6 * W, 4 * H))
    for row, i in enumerate(ids[k:k + 4]):
        s, e = R[i]
        for col, t in enumerate([s - 3, s - 1, s + 1, (s + e) / 2, e, e + 2]):
            subprocess.run([ff, "-v", "error", "-y", "-ss", str(max(0, t)), "-i", video, "-frames:v", "1",
                            "-vf", f"scale={W}:{H}", tmp])
            im = Image.open(tmp).convert("RGB")
            d = ImageDraw.Draw(im)
            lab = f"#{i} {int(t//3600)}:{int(t%3600//60):02d}:{t%60:04.1f}"
            d.rectangle([0, 0, 190, 26], fill=(0, 0, 0)); d.text((4, 2), lab, fill=(255, 255, 0), font=font)
            sheet.paste(im, (col * W, row * H))
    sheet.save(os.path.join(out, f"strip_{ids[k]:03d}.jpg"), quality=85)
print("done", len(ids))
