"""auto.py - one command from a match video to the statistics of a player.

    python auto.py --player 5 --video data/game.f614.mp4 --video-hi data/game_4k_video.mp4
    python auto.py --url "https://www.youtube.com/watch?v=..." --data data/my_match --calib my_camera.json --roster auto --game 63Rzde
                   (downloads the match, finds our shirt numbers by itself, checks the score against iva.org.il)

Steps (each writes a file and is skipped or resumed when it already exists):
  1 people  auto_people.py       everyone on court, twice a second                    ~20 min for a 2 h match *
  2 serves  auto_serves.py       who served, who won each rally, the score            1 min
  3 actions tools/action_scan.py attacks / blocks of the team near the camera         ~95 min *
  4 who     auto_who.py          number, arms, ball around every action, 4K           ~40 min *
  5 stats   auto_stats.py        actions of all our players + a report for --player   1 min
  * measured on an Intel Core 5 120U laptop with its built-in graphics (--device intel:gpu)
The camera stands somewhere else than in the reference match? The program asks once per match where the court is (calibrate.py).
Everything that is printed also goes to log.txt in the --data folder. While it runs the computer is asked not to fall asleep.
"""
import argparse, codecs, csv, glob, io, json, os, subprocess, sys, time

P = os.path.dirname(os.path.abspath(__file__)); LOG = None


def say(text):
    """on the screen and in the log"""
    sys.stdout.write(text); sys.stdout.flush()
    if LOG:
        LOG.write(text); LOG.flush()


def call(*a, python=sys.executable):
    """runs python with these arguments, shows and logs what it prints; returns (exit code, the end of what it printed)."""
    say(f"\n>> {time.strftime('%H:%M')} " + " ".join(map(str, a)) + "\n"); end = ""
    r = subprocess.Popen([python, "-W", "ignore", *map(str, a)], cwd=P, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
    text = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")("replace"), translate=True)
    while True:
        b = r.stdout.read1(4096)
        if not b:
            return r.wait(), end
        b = text.decode(b); say(b); end = (end + b)[-4000:]


def run(*a):
    if call(*a)[0]:
        say(f"step failed: {a[0]}\n"); sys.exit(1)


def stay_awake():
    """Windows: no sleep while this program runs (nothing in the settings changes; closing the lid still puts it to sleep)."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


REFUSED = """
YouTube wants a sign-in to make sure that this is not a robot, and this program does not go around that check.
What helps: ask the person who uploaded the match for the original file, save it as  {0}.mp4  and start again.
The analysis then begins with that file.
"""


def have(stem):
    """the video or sound file with this name, whatever its type."""
    return next((f for f in sorted(glob.glob(os.path.join(P, stem) + ".*")) if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".m4a", ".opus"))), None)


def downloader():
    """the Python that runs yt-dlp. YouTube turns away a yt-dlp that is old or has no JavaScript engine, and new versions want Python 3.11
    or later: when this program runs on an older one, the downloader gets a small environment of its own (.venv_dl), once."""
    own = os.path.join(P, ".venv_dl", *(("Scripts", "python.exe") if os.name == "nt" else ("bin", "python"))); py = sys.executable if sys.version_info >= (3, 11) else own
    if not os.path.exists(py):
        say("getting the downloader ready, this happens once\n")
        for v in range(15, 10, -1):
            try:
                if subprocess.run([*(["py", f"-3.{v}"] if os.name == "nt" else [f"python3.{v}"]), "-m", "venv", ".venv_dl"], cwd=P, capture_output=True).returncode == 0:
                    break
            except OSError:
                pass
        if not os.path.exists(py):
            say("Python 3.11 or newer was not found on this computer, YouTube may refuse the older downloader\n"); py = sys.executable
    call("-m", "pip", "install", "-q", "--disable-pip-version-check", "-U", "yt-dlp[default,deno]", python=py); return py


def download(url, stem, now=True):
    """the match from YouTube: 1080p to find the people, the sound (the referee's whistle) as a file of its own, and 4K for numbers and
    arms. The 4K file is big and only needed for step 4, so it goes on in the background while the first steps run. What is here already is
    not fetched again: an interrupted download continues, and the original file from the camera, saved as <stem>.mp4, needs no download.
    now=False: only the 1080p file and the sound. Returns the video and a function that waits for the 4K file (the video itself if there is none)."""
    import vstats as V
    st = dict(py=None, refused=False)

    def fetch(name, f, wait=True):
        if have(name) or st["refused"]:
            return have(name)
        st["py"] = st["py"] or downloader(); a = ["-m", "yt_dlp", "--newline", "--progress-delta", 10, "--ffmpeg-location", V.ffmpeg_exe(), "-f", f, "-o", name + ".%(ext)s", url]
        if not wait:
            return subprocess.Popen([st["py"], *map(str, a)], cwd=P, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        st["refused"] = "not a bot" in call(*a, python=st["py"])[1]; return have(name)
    if not fetch(stem, "137/bv*[height<=1080][ext=mp4]/bv*[height<=1080]"):
        say(REFUSED.format(stem) if st["refused"] else f"the video could not be downloaded, see above. Start again to continue, or save the match as {stem}.mp4\n"); sys.exit(1)
    kind = V.video_info(have(stem)); big, best = stem + "_4k", "bv*[height>1080][height<=2160]"; job = None; more = kind["width"] <= 1920      # wider: the original file, with everything in it
    if not kind["sound"]:
        fetch(stem + "_sound", "ba[ext=m4a]/ba")
    if now and more and not have(big) and not st["refused"]:
        say("the 4K file is downloading in the background\n"); job = fetch(big, best, wait=False)

    def finish():
        if job and job.poll() is None:
            say("waiting for the 4K file\n"); job.wait()
        if more and not fetch(big, best):
            say("no 4K version: going on with this video, fewer shirt numbers will be readable\n")
        return have(big) or have(stem)
    return have(stem), finish


def check(game, d):
    """the score counted from the video alone against the official one; both go into the report. Returns the official score if it can be used."""
    import official
    try:
        real = official.set_scores(game)
    except Exception as e:
        say(f"the official score could not be read, going on without it: {e}\n"); return ""
    alone = [(int(r["us"]), int(r["them"])) for r in csv.DictReader(open(os.path.join(P, d, "serves_auto_sets.csv")))]
    say(f"official score {official.text(real) or 'not on the page'}; counted from the video alone {official.text(alone)}\n")
    json.dump(dict(official=real, alone=alone), open(os.path.join(P, d, "score_check.json"), "w"))
    return official.text(real)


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
    ap.add_argument("--url", default="", help="instead of --video: the address of the match on YouTube; saved next to the --data folder")
    ap.add_argument("--calib", default="", help="where the court is in the picture; default: calib.json in the --data folder, and when there is none a page opens on which you click it")
    ap.add_argument("--device", default="intel:gpu", help="intel:gpu, cpu or 0 (NVIDIA)")
    ap.add_argument("--data", default="data", help="folder for the intermediate files; one per match")
    ap.add_argument("--winners", default="", help="optional: who won each set, e.g. them,us,them,us,them")
    ap.add_argument("--starts-mid-set", action="store_true"); ap.add_argument("--from-step", type=int, default=1)
    ap.add_argument("--scores", default="", help="optional: the official set scores, us:them, e.g. 25:15,25:18,25:22; the rallies are then made to fit them")
    ap.add_argument("--game", default="", help="optional: the match on iva.org.il (its address or the code at the end); the program's own count is checked against the official score, then corrected by it")
    ap.add_argument("--download-only", action="store_true", help="with --url: fetch the video and the sound, analyse later")
    global LOG
    a = ap.parse_args(); d = a.data; k = a.from_step; stay_awake(); sys.stdout.reconfigure(errors="replace"); t0 = time.time()
    os.makedirs(os.path.join(P, d), exist_ok=True); LOG = open(os.path.join(P, d, "log.txt"), "a", encoding="utf-8")
    finish = lambda: a.video_hi
    if a.url:
        a.video, finish = download(a.url, d, not a.download_only)
        if a.download_only:
            say(f"the video is here: {os.path.relpath(a.video, P)}\n"); return
    if not a.calib and a.video == ap.get_default("video"):
        a.calib = "calib.json"                                                  # the reference match
    elif not a.calib:
        a.calib = f"{d}/calib.json"
        if not os.path.exists(os.path.join(P, a.calib)):
            import calibrate; say("where is the court? a page opens in your browser\n"); calibrate.calibrate(os.path.join(P, a.video), os.path.join(P, a.calib))
    end = duration(a.video)
    if k <= 1:
        run("auto_people.py", "--video", a.video, "--calib", a.calib, "--device", a.device, "--end", end, "--out", f"{d}/people2fps.csv")
    if k <= 2:
        count = ["auto_serves.py", "--people", f"{d}/people2fps.csv", "--calib", a.calib, "--video", a.video, "--motion", f"{d}/motion4fps.npy", "--out", f"{d}/serves_auto.csv",
                 *(["--winners", a.winners] if a.winners else []), *(["--starts-mid-set"] if a.starts_mid_set else [])]
        run(*count, *(["--scores", a.scores] if a.scores else [])); real = check(a.game, d) if a.game else ""
        if real:
            run(*count, "--scores", real)
    if k <= 3:
        rallies_from_serves(f"{d}/serves_auto.csv", f"{d}/rallies_auto.csv")
        m = "models/vv_near_openvino_model" if a.device.startswith("intel") and os.path.isdir(os.path.join(P, "models/vv_near_openvino_model")) else "models/vv_actions_yv8m.pt"
        run("tools/action_scan.py", "--rallies", f"{d}/rallies_auto.csv", "--video", a.video, "--calib", a.calib, "--model", m, "--device", a.device,
            "--fps", 8, "--view", "near", "--out", f"{d}/actions_all.csv")
    if k <= 4:
        run("auto_who.py", "--actions", f"{d}/actions_all.csv", "--serves", f"{d}/serves_auto.csv", "--people", f"{d}/people2fps.csv",
            "--video-hi", finish(), "--device", a.device, "--calib", a.calib, "--out", f"{d}/who")
    run("auto_stats.py", "--who", f"{d}/who", "--serves", f"{d}/serves_auto.csv", "--calib", a.calib, "--player", a.player, "--roster", a.roster, "--out", f"{d}/stats_auto.csv")
    say(f"done in {(time.time()-t0)/60:.0f} minutes -> {d}/stats_auto.html\n")


def duration(video):
    import cv2
    c = cv2.VideoCapture(os.path.join(P, video)); return round(c.get(cv2.CAP_PROP_FRAME_COUNT) / max(c.get(cv2.CAP_PROP_FPS), 1), 1)


if __name__ == "__main__":
    main()
