"""Net-zone motion over the whole video (4 samples/s) -> data/motion4fps.npy.
Rallies show up as stretches of high motion around the net; dead time between points is low.
Uses ffmpeg to decode + downscale (fast) instead of OpenCV."""
import glob, os, subprocess, sys, time
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
video = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P, "data", "game.f614.mp4")
ff = glob.glob(os.path.join(P, ".venv", "Lib", "site-packages", "imageio_ffmpeg", "binaries", "ffmpeg*.exe"))[0]
W, H, FPS = 192, 108, 4
cmd = [ff, "-v", "error", "-threads", "4", "-i", video, "-vf", f"fps={FPS},scale={W}:{H}",
       "-f", "rawvideo", "-pix_fmt", "gray", "-"]
t0 = time.time()
p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
prev, m = None, []
while True:
    b = p.stdout.read(W * H)
    if len(b) < W * H:
        break
    g = np.frombuffer(b, np.uint8).reshape(H, W).astype(np.int16)
    s = g[38:64, 45:140]                      # band around the net (full-res y 380-640, x 450-1400)
    m.append(0.0 if prev is None else float(np.abs(s - prev).mean()))
    prev = s
m = np.array(m)
np.save(os.path.join(P, "data", "motion4fps.npy"), m)
print(len(m), "samples =", round(len(m) / FPS / 60, 1), "min;", round(time.time() - t0), "s")
