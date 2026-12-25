"""action_scan.py - find every spike / block / serve / set of the match with a volleyball action detector.

    python tools/action_scan.py --view near --start 0 --end 1290 --out data/actions_all.csv
    python tools/action_scan.py --sheets data/actions_all.csv --team us --cls spike,block --start 0 --end 1290

Scan: for each rally the court is cut out by ffmpeg (nothing is decoded between rallies), scaled so
players have the size the detector was trained on, and the detector runs on --fps frames per second. Every detection is
written with time, class, confidence, box (1080p px) and team (share of blue in the shirt area).
Resumable: rallies already in the output are skipped, so a stopped run continues where it was.

Sheets: detections of the same action close in time and place are merged into one event; for each
event the player is cut from the 4K frame at the most confident moment. The crops are tiled into
numbered contact sheets, so a person can check ~40 jumpers at a glance (number, shoes).

The detector only finds the team that is near the camera (players seen from behind), at any
magnification. For sets where our team is on the far side, scan the near team instead and look
across the net: their block = our attack, their spike = our block. Use --team them --zoom-out 1.4.
"""
import argparse, csv, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vstats as V                    # noqa: E402
import zoom as Z                      # noqa: E402

COLS = ["rally", "t", "cls", "conf", "team", "blue", "x1", "y1", "x2", "y2"]


def frames(ff, video, t0, dur, fps, crop, w, h, base=1920):
    """yield (t, bgr) for one rally, cut and scaled by ffmpeg. crop is in pixels of a picture that is `base` wide, whatever the real
    size of the video: the original file of a 4K camera works like the 1080p copy."""
    z = V.video_info(video)["width"] / base; cx, cy, cw, ch = (round(v * z) for v in crop)
    p = subprocess.Popen([ff, "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", video, "-vf",
                          f"fps={fps},crop={cw}:{ch}:{cx}:{cy},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE)
    k = 0; n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield t0 + k / fps, np.frombuffer(b, np.uint8).reshape(h, w, 3)
        k += 1
    p.wait()


def scan(a):
    import cv2
    import logging
    from ultralytics import YOLO
    logging.getLogger("ultralytics").setLevel(logging.ERROR)          # one deprecation warning per frame would fill the log
    from view import View
    calib = json.load(open(a.calib)); prof = V.load_profile(None); ff = V.ffmpeg_exe(); view = View(calib)
    # region: 1080p px. The detector works best when a player is ~90-130 px tall at the model input:
    # near side = whole court of the 1080p video at 2/3 (same scale as a full frame at imgsz 1280);
    # far side = net band of the 4K video enlarged.
    if a.view == "near":
        X1, Y1, X2, Y2 = view.region; s, video, w = 1.0, a.video, 1024
    else:
        X1, Y1, X2, Y2 = Z.band_from_calib(calib, pad_down=a.pad_down); s, video, w = a.hi_scale, a.video_hi, a.width
    cw, ch = int((X2 - X1) * s) // 2 * 2, int((Y2 - Y1) * s) // 2 * 2
    h = int(round(w * ch / cw / 32)) * 32
    print(f"region {X1},{Y1},{X2},{Y2} -> input {w}x{h}")
    sx, sy = w / (X2 - X1), h / (Y2 - Y1)
    m = YOLO(a.model, task="detect")
    R = [(int(r["i"]), float(r["start"]), float(r["end"])) for r in csv.DictReader(open(a.rallies))]
    R = [r for r in R if a.start <= r[1] < a.end]
    log = a.out + ".done"
    done = set(int(x) for x in open(log).read().split()) if os.path.exists(log) else set()
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline=""); wr = csv.writer(f)
    if new:
        wr.writerow(COLS)
    T0 = time.time(); nf = 0
    for i, t0, t1 in R:
        if i in done:
            continue
        rows = []
        for t, img in frames(ff, video, max(0, t0 - 1), t1 - t0 + 2, a.fps, (int(X1 * s), int(Y1 * s), cw, ch), w, h, 1920 * s):
            nf += 1
            r = m.predict(img, conf=a.conf, imgsz=(h, w), device=a.device or None, verbose=False)[0]
            for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.int().cpu().numpy()):
                bw, bh = b[2] - b[0], b[3] - b[1]
                tc = V.crop(img, b[0] + .2 * bw, b[1] + .25 * bh, b[2] - .2 * bw, b[1] + .6 * bh)
                blue = V.hsv_frac(tc, *prof["shirt_hsv"]) if not view.custom else view.shirt(cv2.cvtColor(tc, cv2.COLOR_BGR2HSV)) if tc is not None and tc.size else 0.
                rows.append([i, f"{t:.2f}", m.names[int(k)], f"{c:.2f}", "us" if blue > .25 else "them", f"{blue:.2f}",
                             *[f"{v:.0f}" for v in (b[0] / sx + X1, b[1] / sy + Y1, b[2] / sx + X1, b[3] / sy + Y1)]])
        wr.writerows(rows); f.flush(); open(log, "a").write(f"{i}\n")
        print(f"rally {i} {t0:.0f}s: {len(rows)} detections, {(time.time()-T0)/max(1,nf):.2f} s/frame", flush=True)


def events(rows, gap=0.7, dist=1.0):
    """merge detections of one class/team that follow each other in time (gap s) and place (dist body heights)."""
    out = []
    for r in sorted(rows, key=lambda r: r["t"]):
        cx, h = (r["x1"] + r["x2"]) / 2, r["y2"] - r["y1"]
        for e in reversed(out):
            if r["t"] - e["t1"] > gap:
                continue
            if e["cls"] == r["cls"] and e["team"] == r["team"] and abs(cx - e["cx"]) < dist * h:
                e["t1"] = r["t"]; e["cx"] = cx; e["n"] += 1
                if r["conf"] > e["best"]["conf"]:
                    e["best"] = r
                break
        else:
            out.append(dict(rally=r["rally"], cls=r["cls"], team=r["team"], t0=r["t"], t1=r["t"], cx=cx, n=1, best=r))
    return out


def sheets(a):
    import cv2
    ff = V.ffmpeg_exe()
    rows = [{**r, "t": float(r["t"]), "conf": float(r["conf"]), **{k: float(r[k]) for k in ("x1", "y1", "x2", "y2")}}
            for r in csv.DictReader(open(a.sheets))]
    cl = a.cls.split(",")
    rows = [r for r in rows if r["cls"] in cl and (a.team == "all" or r["team"] == a.team) and a.start <= r["t"] < a.end]
    E = [e for e in events(rows) if e["n"] >= a.min_n and e["best"]["conf"] >= a.min_conf]
    s = a.hi_scale; W, H = a.cell_w, a.cell_h; cells = []
    for j, e in enumerate(E):
        b = e["best"]; cx, h = (b["x1"] + b["x2"]) / 2, b["y2"] - b["y1"]
        ph = a.zoom_out * 1.25 * h; pw = ph * W / H; x = max(0, cx - pw / 2); y = max(0, b["y1"] - .12 * a.zoom_out * h)
        r = subprocess.run([ff, "-v", "error", "-ss", f"{b['t']:.3f}", "-i", a.video_hi, "-frames:v", "1", "-vf",
                            f"crop={int(pw*s)}:{int(ph*s)}:{int(x*s)}:{int(y*s)},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                           capture_output=True).stdout
        img = np.frombuffer(r, np.uint8).reshape(H, W, 3).copy() if len(r) == W * H * 3 else np.zeros((H, W, 3), np.uint8)
        cv2.rectangle(img, (0, 0), (W, 16), (0, 0, 0), -1)
        cv2.putText(img, f"{j} {int(b['t']//60)}:{b['t']%60:04.1f} {e['cls'][0]}{b['conf']:.2f}", (2, 12), 0, .42, (0, 255, 255), 1, cv2.LINE_AA)
        cells.append(img)
    per = a.cols * a.rows
    for k in range(0, len(cells), per):
        c = cells[k:k + per]; c += [np.zeros((H, W, 3), np.uint8)] * (-len(c) % a.cols)
        name = f"{a.prefix}_{k // per}.jpg"
        cv2.imwrite(name, np.vstack([np.hstack(c[i:i + a.cols]) for i in range(0, len(c), a.cols)]), [1, 88]); print(name)
    with open(a.prefix + "_events.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["id", "rally", "cls", "team", "t0", "t1", "t", "conf", "n", "x", "y"])
        for j, e in enumerate(E):
            b = e["best"]; wr.writerow([j, e["rally"], e["cls"], e["team"], e["t0"], e["t1"], b["t"], b["conf"], e["n"], round(e["cx"]), b["y2"]])
    print(len(E), "events")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rallies", default="data/rallies.csv"); ap.add_argument("--video-hi", default="data/game_4k_video.mp4")
    ap.add_argument("--video", default="data/game.f614.mp4"); ap.add_argument("--view", default="near", choices=["near", "far"])
    ap.add_argument("--calib", default="calib.json"); ap.add_argument("--model", default="models/vv_actions_yv8m.pt")
    ap.add_argument("--device", default="", help="e.g. intel:gpu for an OpenVINO export on the built-in Intel graphics")
    ap.add_argument("--fps", type=float, default=5); ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.15); ap.add_argument("--hi-scale", type=float, default=2.0)
    ap.add_argument("--pad-down", type=int, default=150); ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--out", default="data/actions_all.csv")
    ap.add_argument("--sheets"); ap.add_argument("--team", default="us"); ap.add_argument("--cls", default="spike,block")
    ap.add_argument("--min-n", type=int, default=1); ap.add_argument("--min-conf", type=float, default=0.25)
    ap.add_argument("--zoom-out", type=float, default=1.0, help=">1 shows more around the player, e.g. who is across the net")
    ap.add_argument("--cell-w", type=int, default=190); ap.add_argument("--cell-h", type=int, default=230)
    ap.add_argument("--cols", type=int, default=8); ap.add_argument("--rows", type=int, default=5); ap.add_argument("--prefix", default="sheet")
    a = ap.parse_args(); sheets(a) if a.sheets else scan(a)
