"""season.py - all the matches in matches.json, one after the other: download, analysis, report.

    python season.py                    (or a double click on all_matches.bat)

First every video is fetched, so that whatever needs a person shows up in the first minutes. The analyses follow, 2-3 hours each, and
every report opens when it is ready. Start it again at any time: what is finished is skipped, what was interrupted goes on.
A match in matches.json:
  name            its folder data/<name> and its video data/<name>.mp4; an original file from the camera with that name needs no download
  url             optional, the match on YouTube
  video, video_hi optional, when the files have other names (video_hi = the 4K one)
  game            optional, the code of the match on iva.org.il; the program's own score is checked against the official one
  calib           optional, where the court is in the picture; without it a page opens and asks, before the long part begins
  roster          optional, our shirt numbers; without it they are found in the video
  other_side_of   optional, the name of the same match filmed from the other end line. When both are analysed, one more report is made from
                  the two together (data/<that name>/stats_both.html): every rally as seen from our own side of the net
"""
import argparse, json, os, sys, webbrowser
import auto


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--matches", default="matches.json"); ap.add_argument("--player", default="5"); ap.add_argument("--device", default="intel:gpu")
    ap.add_argument("--no-open", action="store_true", help="don't open the reports"); a = ap.parse_args(); sys.stdout.reconfigure(errors="replace"); auto.stay_awake()
    M = json.load(open(os.path.join(auto.P, a.matches), encoding="utf-8")); folder = lambda m: f"data/{m['name']}"; done = lambda m: os.path.join(auto.P, folder(m), "finished.txt"); title = lambda m: m.get("title", m["name"])
    video = lambda m: next((f for f in [os.path.join(auto.P, m.get("video", "-"))] if os.path.exists(f)), None) or auto.have(folder(m)); calib = lambda m: m.get("calib") or f"{folder(m)}/calib.json"

    def report(d, name="stats_auto.html"):
        if not a.no_open:
            webbrowser.open("file:///" + os.path.join(auto.P, d, name).replace("\\", "/"))
    todo = [m for m in M if not os.path.exists(done(m))]; ready = []
    print(f"{len(M)} matches, {len(M) - len(todo)} finished before")
    for m in todo:                                                          # 1. everything that needs the internet or a person
        print(f"\n=== {title(m)}: the video")
        if not video(m) and (not m.get("url") or auto.call("auto.py", "--url", m["url"], "--data", folder(m), "--download-only")[0]):
            print(f"=== {title(m)}: no video yet. Save it as {folder(m)}.mp4 and start again."); continue
        if not os.path.exists(os.path.join(auto.P, calib(m))):
            import calibrate; calibrate.calibrate(video(m), os.path.join(auto.P, calib(m)))
        ready.append(m)
    for m in ready:                                                         # 2. the long part, alone
        print(f"\n=== {title(m)}: the analysis, 2 to 3 hours. Leave this window and the lid open and the charger connected.")
        where = ["--url", m["url"]] if m.get("url") else ["--video", video(m), "--video-hi", m.get("video_hi") or auto.have(folder(m) + "_4k") or video(m)]
        if auto.call("auto.py", *where, "--data", folder(m), "--calib", calib(m), "--roster", m.get("roster", "auto"), "--player", a.player, "--device", a.device, *(["--game", m["game"]] if m.get("game") else []))[0]:
            print(f"=== {title(m)}: stopped before the end, see above. Start again to continue."); continue
        open(done(m), "w").write("finished"); report(folder(m))
    for m in M:                                                             # 3. the same match from both ends
        one = next((x for x in M if x["name"] == m.get("other_side_of")), None)
        if one and os.path.exists(done(one)) and os.path.exists(done(m)) and (m in ready or one in ready or not os.path.exists(os.path.join(auto.P, folder(one), "stats_both.html"))):
            print(f"\n=== {title(one)}: both cameras together")
            if not auto.call("auto_stats.py", "--who", f"{folder(one)}/who", "--serves", f"{folder(one)}/serves_auto.csv", "--calib", calib(one), "--second", f"{folder(m)},{calib(m)}", "--roster", one.get("roster", "auto"), "--player", a.player, "--out", f"{folder(one)}/stats_both.csv")[0]:
                report(folder(one), "stats_both.html")
    print("\nfinished:", ", ".join(title(m) for m in M if os.path.exists(done(m))) or "nothing yet"); sys.exit(any(not os.path.exists(done(m)) for m in M))


if __name__ == "__main__":
    main()
