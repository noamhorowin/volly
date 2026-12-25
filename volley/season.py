"""season.py - all the matches in matches.json, one after the other: download, analysis, report.

    python season.py                    (or a double click on all_matches.bat)

First every video is fetched, so that whatever needs a person shows up in the first minutes. The analyses follow, 2-3 hours each, and
every report opens when it is ready. Start it again at any time: what is finished is skipped, what was interrupted goes on.
A match in matches.json:
  name            its folder data/<name> and its video data/<name>.mp4; an original file from the camera with that name needs no download
  url             optional, the match on YouTube
  game            optional, the code of the match on iva.org.il; the program's own score is checked against the official one
  calib           optional, where the court is in the picture; without it a page opens and asks, before the long part begins
  roster          optional, our shirt numbers; without it they are found in the video
  other_side_of   optional, the name of the same match filmed from the other end line; both cameras go into one report
"""
import argparse, json, os, sys, webbrowser
import auto


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--matches", default="matches.json"); ap.add_argument("--player", default="5"); ap.add_argument("--device", default="intel:gpu")
    ap.add_argument("--no-open", action="store_true", help="don't open the reports"); a = ap.parse_args(); sys.stdout.reconfigure(errors="replace"); auto.stay_awake()
    M = json.load(open(os.path.join(auto.P, a.matches), encoding="utf-8")); folder = lambda m: f"data/{m['name']}"; done = lambda m: os.path.join(auto.P, folder(m), "finished.txt"); title = lambda m: m.get("title", m["name"])

    def report(d, name="stats_auto.html"):
        if not a.no_open:
            webbrowser.open("file:///" + os.path.join(auto.P, d, name).replace("\\", "/"))
    todo = [m for m in M if not os.path.exists(done(m))]; ready = []
    print(f"{len(M)} matches, {len(M) - len(todo)} finished before")
    for m in todo:                                                          # 1. everything that needs the internet or a person
        print(f"\n=== {title(m)}: the video")
        if not auto.have(folder(m)) and (not m.get("url") or auto.call("auto.py", "--url", m["url"], "--data", folder(m), "--download-only")[0]):
            print(f"=== {title(m)}: no video yet. Save it as {folder(m)}.mp4 and start again."); continue
        m["calib"] = m.get("calib") or f"{folder(m)}/calib.json"
        if not os.path.exists(os.path.join(auto.P, m["calib"])):
            import calibrate; calibrate.calibrate(auto.have(folder(m)), os.path.join(auto.P, m["calib"]))
        ready.append(m)
    for m in ready:                                                         # 2. the long part, alone
        print(f"\n=== {title(m)}: the analysis, 2 to 3 hours. Leave this window and the lid open and the charger connected.")
        where = ["--url", m["url"]] if m.get("url") else ["--video", auto.have(folder(m)), "--video-hi", auto.have(folder(m) + "_4k") or auto.have(folder(m))]
        if auto.call("auto.py", *where, "--data", folder(m), "--calib", m["calib"], "--roster", m.get("roster", "auto"), "--player", a.player, "--device", a.device, *(["--game", m["game"]] if m.get("game") else []))[0]:
            print(f"=== {title(m)}: stopped before the end, see above. Start again to continue."); continue
        open(done(m), "w").write("finished"); report(folder(m))
    print("\nfinished:", ", ".join(title(m) for m in M if os.path.exists(done(m))) or "nothing yet"); sys.exit(any(not os.path.exists(done(m)) for m in M))


if __name__ == "__main__":
    main()
