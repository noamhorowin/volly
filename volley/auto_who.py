"""auto_who.py - the players around every attack / block, with number, arms, look and ball.

    python auto_who.py --actions data/actions_near.csv,data/actions_theirs.csv --out data/who

The action detector (tools/action_scan.py) only sees the team near the camera. For each of its spikes and blocks this
step cuts a short window from the 4K video (near: at the player; far: across the net) and stores for every frame
  people : box, 17 key points, shirt colours, number probabilities, look (colours of shoes, legs, arms: looks.py)
  ball   : detections of the ball
auto_stats.py turns that into actions of a player. The number is often hidden during the jump, so the window starts
before it: one clean reading while the player stands is enough. Resumable per event.
"""
import argparse, csv, os, pickle, queue, subprocess, sys, threading, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vstats as V                          # noqa: E402
import numbers_net as N                     # noqa: E402
from auto_people import ov_model, shirt_colors   # noqa: E402
from looks import look                      # noqa: E402


def merge(rows, gap=.7, dist=1.0, min_conf=.35):
    """detections of one person close in time -> one event; spike and block votes are kept."""
    out = []
    for r in sorted((r for r in rows if r["cls"] in ("spike", "block")), key=lambda r: r["t"]):
        cx, h = (r["x1"] + r["x2"]) / 2, r["y2"] - r["y1"]
        for e in reversed(out):
            if r["t"] - e["t1"] > gap:
                continue
            if abs(cx - e["cx"]) < dist * h:
                e["t1"] = r["t"]; e["cx"] = cx; e[r["cls"]] += r["conf"]; e["n"] += 1
                if r["conf"] > e["conf"]:
                    e.update(t=r["t"], conf=r["conf"], box=[r[k] for k in ("x1", "y1", "x2", "y2")])
                break
        else:
            e = dict(t=r["t"], t0=r["t"], t1=r["t"], cx=cx, n=1, conf=r["conf"], spike=0., block=0., box=[r[k] for k in ("x1", "y1", "x2", "y2")])
            e[r["cls"]] += r["conf"]; out.append(e)
    return [e for e in out if e["conf"] >= min_conf]


def window(e, far, view=None):
    """time window and 4K crop (x, y, w, h) + output size for one event."""
    x1, y1, x2, y2 = [2 * v for v in e["box"]]; cx, h = (x1 + x2) / 2, y2 - y1
    if view is not None and view.custom and (far or e.get("close")):
        if e.get("kind") == "serve":
            x, y, w, h = [2 * v for v in view.end_line_window(False)]; w, h = max(w, h * 5 / 3), max(h, w * 3 / 5); w, h = min(w, 3840), min(h, 2160)
            return e["t"] - 3, 3.6, 3, (int(np.clip(x, 0, 3840 - w)), int(np.clip(y, 0, 2160 - h)), int(w), int(h)), (960, 576)
        y, s = view.tape(cx / 2); w, h, up = [v * s for v in ((900, 600, 262) if e.get("close") else (1200, 720, 302))]
        box = (int(np.clip(cx - w / 2, 0, 3840 - w)), int(np.clip(2 * y - up, 0, 2160 - h)), int(w), int(h))
        return (e["t"] - .55, 1.15, 10, box, (960, 640)) if e.get("close") else (e["t"] - 1.9, 2.9, 6, box, (960, 576))
    if e.get("kind") == "serve":
        if far:
            return e["t"] - 3, 3.6, 3, (1240, 600, 1200, 720), (960, 576)
        s = int(max(700, 1.9 * h)); s = min(s, 1500)
        return e["t"] - 3, 3.6, 3, (int(np.clip(cx - s / 2, 0, 3840 - s)), int(np.clip(y2 - .85 * s, 0, 2160 - s)), s, s), (640, 640)
    if e.get("close"):                                  # second look across the net: only the jump, larger and denser
        return e["t"] - .55, 1.15, 10, (int(np.clip(cx - 450, 0, 2940)), 560, 900, 600), (960, 640)
    if far:
        return e["t"] - 1.9, 2.9, 6, (int(np.clip(cx - 600, 0, 2640)), 520, 1200, 720), (960, 576)
    s = int(max(560, 1.75 * h)); return e["t"] - .8, 1.5, 10, (int(np.clip(cx - s / 2, 0, 3840 - s)), int(np.clip(y1 - .28 * s, 0, 2160 - s)), s, s), (640, 640)


def serve_events(serves, people, view=None):
    """our own serves as extra events (kind = serve): the server stands still behind the line, number to the camera
    or on the back. near: around the deepest player; far: the whole far end line."""
    d = {}
    for r in csv.DictReader(open(people)):
        d.setdefault(round(float(r["t"]), 1), []).append([float(r[k]) for k in ("x1", "y1", "x2", "y2", "blue")])
    out = []
    for r in csv.DictReader(open(serves)):
        if r["server"] != "us":
            continue
        t = float(r["t"]); far = r["side"] == "far"; box = [820, 0, 1020, 0]
        if not far:
            P = [p for dt in (0, -.5, -1, -1.5, -2) for p in d.get(round(t + dt, 1), []) if p[4] > .25 and p[3] - p[1] > 110]
            if view is not None and view.custom:                    # deepest player of ours on or behind the court
                P = [(v, p) for p in P for (u, v) in view.uv([p[:4]]) if -1.5 < u < 10.5 and 15 < v < 23]; P = [max(P)[1]] if P else []
            if not P:
                continue
            box = max(P, key=lambda p: p[3])[:4]
        out.append(dict(t=t, t0=t, t1=t, cx=(box[0] + box[2]) / 2, n=1, conf=float(r["p"]), spike=0., block=0., box=box, far=far, kind="serve"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actions", default="data/actions_near.csv"); ap.add_argument("--serves", default="data/serves_auto.csv")
    ap.add_argument("--video-hi", default="data/game_4k_video.mp4"); ap.add_argument("--device", default="intel:gpu")
    ap.add_argument("--people", default="data/people2fps.csv", help="for the servers; empty = skip serves")
    ap.add_argument("--no-close", action="store_true", help="skip the second, closer look at far-side jumps")
    ap.add_argument("--out", default="data/who"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--calib", default="calib.json"); a = ap.parse_args(); from view import View; view = View(a.calib); import auto_people; auto_people.OURS[:] = view.ours
    import logging
    from ultralytics import YOLO
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    rows = []
    for f in a.actions.split(","):
        rows += [{**r, "t": float(r["t"]), "conf": float(r["conf"]), **{k: float(r[k]) for k in ("x1", "y1", "x2", "y2")}} for r in csv.DictReader(open(f))]
    S = [(float(r["t"]), r["near"]) for r in csv.DictReader(open(a.serves))]; st = np.array([s[0] for s in S])
    if view.custom:                                         # a slanting view shows actions across the net as well; the same moment is seen from our side too
        near = lambda t: S[int(np.abs(st - t).argmin())][1] == "us"
        rows = [r for r in rows if float(r["blue"]) > .08 and near(r["t"]) or float(r["blue"]) < .3 and not near(r["t"])]
    E = merge(rows)
    for i, e in enumerate(E):
        e["id"] = i; e["far"] = S[int(np.abs(st - e["t"]).argmin())][1] != "us"        # our team is across the net
        e["kind"] = "action"
    for i, e in enumerate(serve_events(a.serves, a.people, view) if a.people else []):
        E.append({**e, "id": f"s{i}"})
    if not a.no_close:
        E += [{**e, "id": f"{e['id']}c", "close": True} for e in E if e["far"] and e["kind"] == "action"]
    os.makedirs(a.out, exist_ok=True); ff = V.ffmpeg_exe()
    import cv2
    zoom = 3840 / (cv2.VideoCapture(a.video_hi).get(cv2.CAP_PROP_FRAME_WIDTH) or 3840)             # windows are in 4K pixels; a 1080p video works too, with fewer readable numbers
    todo = [e for e in E if not os.path.exists(f"{a.out}/{e['id']}.pkl")]
    if a.limit:
        todo = todo[::max(1, len(todo) // a.limit)][:a.limit]
    print(len(E), "events,", len(todo), "to do", flush=True)
    M = {}
    for size in sorted({window(e, e["far"], view)[4] for e in todo}):
        for name, task in (("yolo11s-pose.pt", "pose"), ("yolo11s.pt", "detect")):
            M[size, task] = YOLO(ov_model(name, *size) if a.device.startswith("intel") else name, task=task)
    Q = queue.Queue(6); it = iter(todo); lock = threading.Lock()

    def reader():
        while True:
            with lock:
                e = next(it, None)
            if e is None:
                break
            t0, dur, fps, (x, y, w, h), (W, H) = window(e, e["far"], view); t0 = max(0, t0)
            b = subprocess.run([ff, "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", a.video_hi, "-vf", f"fps={fps},crop={w / zoom:.0f}:{h / zoom:.0f}:{x / zoom:.0f}:{y / zoom:.0f},scale={W}:{H}",
                                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
            n = len(b) // (W * H * 3); Q.put((e, [t0 + k / fps for k in range(n)], np.frombuffer(b[:n * W * H * 3], np.uint8).reshape(n, H, W, 3), x, y, w / W))
        Q.put(None)
    for _ in range(2):
        threading.Thread(target=reader, daemon=True).start()
    ended = 0; done = 0; T0 = time.time()
    while ended < 2:
        q = Q.get()
        if q is None:
            ended += 1; continue
        e, T, F, x0, y0, s = q; people, balls, cuts = [], [], []; W, H = F.shape[2], F.shape[1]
        for k, (t, im) in enumerate(zip(T, F)):
            r = M[(W, H), "pose"].predict(im, imgsz=(H, W), conf=.12 if e.get("close") else .2, iou=.75, device=a.device, verbose=False)[0]
            for b, c, kp in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()):
                cut = N.torso(im, kp); g = kp.copy(); g[:, 0] = (kp[:, 0] * s + x0) / 2; g[:, 1] = (kp[:, 1] * s + y0) / 2
                col = shirt_colors(im, b)
                people.append(dict(k=k, t=t, conf=float(c), box=(b * s + [x0, y0, x0, y0]) / 2, kp=g.astype(np.float32), col=col, look=look(im, kp, b) if col[0] > .15 else None, cut=len(cuts) if cut is not None else -1))
                if cut is not None:
                    cuts.append(cut)
            r = M[(W, H), "detect"].predict(im, imgsz=(H, W), conf=.08, classes=[32], device=a.device, verbose=False)[0]
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                balls.append((k, t, float(c), *((b * s + [x0, y0, x0, y0]) / 2)))
        P = N.read(cuts)
        for p in people:
            p["num"] = P[p["cut"]].astype(np.float16) if p["cut"] >= 0 else None
        pickle.dump(dict(event=e, times=T, people=people, balls=balls), open(f"{a.out}/{e['id']}.pkl", "wb")); done += 1
        if done % 10 == 0:
            print(f"{done}/{len(todo)} events, {(time.time()-T0)/done:.1f} s each", flush=True)
    print("done", done, flush=True)


if __name__ == "__main__":
    main()
