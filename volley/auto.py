"""auto.py - one command from a match video to the statistics of a player.

    python auto.py --player 5 --video data/game.f614.mp4 --video-hi data/game_4k_video.mp4

Steps (each writes a file and is skipped or resumed when it already exists):
  1 people  auto_people.py       everyone on court, twice a second                    ~20 min for a 2 h match *
  2 serves  auto_serves.py       who served, who won each rally, the score            1 min
  3 actions tools/action_scan.py attacks / blocks of the team near the camera         ~45 min *
  4 who     auto_who.py          number, arms, ball around every action, 4K           ~25 min *
  5 stats   auto_stats.py        actions of all our players + a report for --player   1 min
  * measured on an Intel Core 5 120U laptop with its built-in graphics (--device intel:gpu)
Before the first run of a new hall or camera: calibrate the court (vstats.py calibrate).
"""
import argparse, csv, os, subprocess, sys

P = os.path.dirname(os.path.abspath(__file__))


def run(*a):
    print("\n>>", " ".join(map(str, a)), flush=True)
    r = subprocess.run([sys.executable, "-W", "ignore", *map(str, a)], cwd=P)
    if r.returncode:
        sys.exit(f"step failed: {a[0]}")


def rallies_from_serves(serves, out, before=5, after_next=7, longest=75):
    """time windows for the action scan: from just before each serve to the walk to the next one."""
    with open(os.path.join(P, out), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["i", "start", "end"])
        for i, r in enumerate(csv.DictReader(open(os.path.join(P, serves)))):
            t, n = float(r["t"]), float(r["next_t"]); w.writerow([i, round(t - before + 1), round(max(t + 4, min(n - after_next, t + longest)))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", default="5"); ap.add_argument("--roster", default="3,4,5,7,8,10,11,13,16,28,34", help="our shirt numbers")
    ap.add_argument("--video", default="data/game.f614.mp4"); ap.add_argument("--video-hi", default="data/game_4k_video.mp4")
    ap.add_argument("--calib", default="calib.json"); ap.add_argument("--device", default="intel:gpu", help="intel:gpu, cpu or 0 (NVIDIA)")
    ap.add_argument("--data", default="data", help="folder for the intermediate files; one per match")
    ap.add_argument("--winners", default="", help="optional: who won each set, e.g. them,us,them,us,them")
    ap.add_argument("--starts-mid-set", action="store_true"); ap.add_argument("--from-step", type=int, default=1)
    a = ap.parse_args(); d = a.data; end = duration(a.video); k = a.from_step
    if k <= 1:
        run("auto_people.py", "--video", a.video, "--device", a.device, "--end", end, "--out", f"{d}/people2fps.csv")
    if k <= 2:
        run("auto_serves.py", "--people", f"{d}/people2fps.csv", "--calib", a.calib, "--video", a.video, "--motion", f"{d}/motion4fps.npy",
            "--out", f"{d}/serves_auto.csv", *(["--winners", a.winners] if a.winners else []), *(["--starts-mid-set"] if a.starts_mid_set else []))
    if k <= 3:
        rallies_from_serves(f"{d}/serves_auto.csv", f"{d}/rallies_auto.csv")
        m = "models/vv_near_openvino_model" if a.device.startswith("intel") and os.path.isdir(os.path.join(P, "models/vv_near_openvino_model")) else "models/vv_actions_yv8m.pt"
        run("tools/action_scan.py", "--rallies", f"{d}/rallies_auto.csv", "--video", a.video, "--calib", a.calib, "--model", m, "--device", a.device,
            "--fps", 8, "--view", "near", "--out", f"{d}/actions_all.csv")
    if k <= 4:
        run("auto_who.py", "--actions", f"{d}/actions_all.csv", "--serves", f"{d}/serves_auto.csv", "--people", f"{d}/people2fps.csv",
            "--video-hi", a.video_hi, "--device", a.device, "--out", f"{d}/who")
    run("auto_stats.py", "--who", f"{d}/who", "--serves", f"{d}/serves_auto.csv", "--player", a.player, "--roster", a.roster, "--out", f"{d}/stats_auto.csv")


def duration(video):
    import cv2
    c = cv2.VideoCapture(os.path.join(P, video)); return round(c.get(cv2.CAP_PROP_FRAME_COUNT) / max(c.get(cv2.CAP_PROP_FPS), 1), 1)


if __name__ == "__main__":
    main()
