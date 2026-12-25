"""season_videos.py - only fetches the matches in season_videos.json (1080p) into data/season, no analysis.

    python season_videos.py             (or a double click on download_season.bat)

What is there already is skipped and an interrupted download goes on. If YouTube asks for a sign-in the program stops at once: it does
not go around that check. An original file from the camera, saved under the same name, counts as downloaded.
"""
import json, os, shutil, sys, time
import auto


def main():
    import vstats as V
    sys.stdout.reconfigure(errors="replace"); auto.stay_awake()
    d = os.path.join(auto.P, "data", "season"); os.makedirs(d, exist_ok=True); auto.LOG = open(os.path.join(d, "log.txt"), "a", encoding="utf-8")
    M = json.load(open(os.path.join(auto.P, "season_videos.json"), encoding="utf-8")); stem = lambda m: "data/season/" + m["name"]
    todo = [m for m in M if not auto.have(stem(m))]; auto.say(f"\n{time.strftime('%d/%m %H:%M')}  {len(M)} matches, {len(M) - len(todo)} here already\n")
    py = auto.downloader() if todo else None
    for m in todo:
        if shutil.disk_usage(d).free < 15e9:
            auto.say("less than 15 GB free on the disk, stopping\n"); break
        end = auto.call("-m", "yt_dlp", "--newline", "--progress-delta", 10, "--ffmpeg-location", V.ffmpeg_exe(), "-f", "137/bv*[height<=1080][ext=mp4]/bv*[height<=1080]",
                        "-o", stem(m) + ".%(ext)s", "https://www.youtube.com/watch?v=" + m["id"], python=py)[1]
        if "not a bot" in end:
            auto.say(auto.REFUSED.format(stem(m))); break
    missing = [m["name"] for m in M if not auto.have(stem(m))]
    auto.say("\nall the matches are here\n" if not missing else f"\nhere: {len(M) - len(missing)} of {len(M)}. Missing: {', '.join(missing)}\n"); sys.exit(bool(missing))


if __name__ == "__main__":
    main()
