# User guide

Every stage of VOLLY is a subcommand of `volley/vstats.py`. Each stage reads the files the
previous stage wrote and writes its own, so you can re-run any stage with different settings
without redoing the slow ones. The files are described in [FILE_FORMATS.md](FILE_FORMATS.md).

- [Install](#install)
- [The short way: one command, no review](#the-short-way-one-command-no-review-autopy)
- [The workflow for one match](#the-workflow-for-one-match)
- [Commands](#commands)
- [Hebrew terms](#hebrew-terms)
- [Speed on CPU](#speed-on-cpu)
- [Troubleshooting](#troubleshooting)

## Install

Requirements: Python 3.10 or newer and about 3 GB of disk space for the libraries and models, plus the video.

```bash
git clone https://github.com/noamhorowin/volly.git
cd volly/volley
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

**Models.** YOLO weights (`yolo11s-pose.pt`, `yolo11s.pt`, …) download automatically on first use.
If your network blocks downloads, put the `.pt` files in `volley/` yourself. For offline OCR,
put the EasyOCR models (`craft_mlt_25k.pth`, `english_g2.pth`) in `volley/models/ocr/`.

**GPU.** Install the CUDA build of PyTorch from pytorch.org and add `--gpu` to `track`.

**Windows note.** Install only `opencv-python-headless`. If both `opencv-python` and
`opencv-python-headless` are installed, `import cv2` fails with a DLL error.

## The short way: one command, no review (`auto.py`)

```bash
python auto.py --url "https://www.youtube.com/watch?v=..." --data data/my_match --roster auto --game 63Rzde       # from YouTube
python auto.py --video data/match_1080p.mp4 --video-hi data/match_4k.mp4 --data data/my_match --roster auto       # from files
```

**Once per match it asks you one thing:** where the court is. A page opens in your browser with a picture of the match; click the
crossings of the court lines you can see (four are enough), the net at both antennas and three shirts of your team.
The page then draws the court over the picture, so you see at once whether it fits. The camera may stand anywhere behind one half of the
court, also at an angle. The answer is kept as `calib.json` in the `--data` folder.

Everything else is worked out from the video: who serves, the score, the serving order, the middle blockers, the setter.

**Several matches in one go.** Every entry of `volley/matches.json` is a match: `name` (its folder `data/<name>` and its video `data/<name>.mp4`), and, when you have
them, `url`, `game`, `calib` and `roster`. `python season.py` (Windows: double-click `all_matches.bat`) first fetches all the videos and asks for the courts it does not know, so
that whatever needs a person comes in the first minutes, and then analyses match after match. Start it again at any time: finished matches are skipped.

**Two cameras.** Both clubs filmed the match, each from its own end line? Give the second video `"other_side_of": "<name of the first>"`. Both are analysed on their own and then
put together: every rally comes from the camera on your side of the net, where your players are big and show their numbers, and the serves count in both. The clocks of the two videos
are matched by the serves. Report: `data/<name of the first>/stats_both.html`; by hand: `python auto_stats.py --who data/a/who --serves data/a/serves_auto.csv --second data/b,data/b/calib.json --out data/a/stats_both.csv`.

**No download?** A file that is already there is never downloaded. Save the original file from the camera as `data/<name>.mp4` (any resolution, `.mov` and `.mkv` work too): when it is
4K the close looks use it as well.

| option | meaning |
|---|---|
| `--data` | folder of this match; use a new one for every match |
| `--roster auto` | finds your team's shirt numbers by itself; or give them: `--roster 3,4,5,7` |
| `--game 63Rzde` | the match on the site of the Israeli association (end of its address). The program first counts the score alone, then compares it with the official one, writes both into the report and corrects its rallies. This is the quickest way to see how far to trust the report of this match |
| `--scores 25:15,25:18,25:22` | the same correction when you know the score from somewhere else (us:them) |
| `--video-hi` | 4K file for the close looks; without it fewer numbers are readable |
| `--calib` | use this calibration file instead of the one in `--data` |

Everything that is printed is also kept in `log.txt` in the `--data` folder. While it runs, Windows is asked not to fall asleep; closing the lid still stops it.

| file | content |
|---|---|
| `data/stats_auto.csv` | every attack, decoy, block and serve of all your players, with time, set, score and result |
| `data/stats_auto.html`, `data/stats_auto_5.html` | Hebrew report of the team and of one player: totals per set and the list of actions (add `--clips` for a video clip of each) |
| `data/serves_auto.csv` | every rally: who served, the score, who won |

On a laptop with Intel graphics (`--device intel:gpu`) it takes a little longer than the video itself: about 2.5 hours for a two-hour match; an NVIDIA card (`--device 0`) is much
faster. Every step is kept on disk, so an interrupted run continues where it stopped; `--from-step 4` repeats only the last steps, and
another player of the same match takes a minute: `python auto_stats.py --player 10`.

What it cannot do yet: receptions, digs and sets; attacks on the far side that nobody blocked; tips against spikes.
How often it is right: [EVALUATION.md](EVALUATION.md).

## The workflow for one match

1. **Get the video:** `download` (YouTube) or copy your own file into `volley/data/`.
2. **Calibrate once:** `calibrate`. Click the court lines, the net and three shirts of your team on the page that opens.
3. **Track:** `track`. This is the slow stage; see [Speed on CPU](#speed-on-cpu).
4. **Find players:** `identify`, which works from shirt colour plus jersey-number reading.
   Add `--reid` to also find a player whose number isn't readable.
5. **Count the score:** `points`. Rallies, who served, who won each one, and sets. No scoreboard needed.
6. **Find actions:** `events`. This produces candidate attacks, blocks, serves, receptions, digs and sets.
7. **Check them:** `review` opens an HTML page with a clip per event. Fix wrong labels in `events.csv`.
   Optionally run `verify` (Claude API) first to pre-label clips.
8. **Use the results:** `report` for stats, `clips` for highlight folders, `analyze` for charts,
   and `formation` / `rotations` for rotations.

## Commands

### `download URL [--out match.mp4]`
Downloads with yt-dlp (best quality up to 1080p plus audio).

### `calibrate VIDEO [--at 60] [--out calib.json]`
Opens a page in your browser with the picture at `--at` seconds (buttons show earlier or later ones). It asks for
1. the crossings of the court lines: corners, attack lines and centre line at both side lines; "can't see it" skips one, four are enough,
2. the net at both antennas, top and bottom,
3. the shirts of three players of your team (their colour tells the teams apart; white and black shirts don't work well yet).

"Near" is the half close to the camera, left and right are those of a player on that half who looks at the net. At the end the court is
drawn over the picture: if the lines don't lie on the real ones, go back and correct the point it names. Re-run it if the camera moved.

### `track VIDEO [options]`
Detects people with YOLO11-pose, follows them with ByteTrack, finds the ball, and reads jersey numbers.

| option | default | meaning |
|---|---|---|
| `--pose-model` | `yolo11m-pose.pt` | `yolo11s-pose.pt` is ~2× faster on CPU |
| `--ball-model` | `yolo11m.pt` | generic "sports ball" detector |
| `--imgsz` | 1280 | inference size; 960 is faster |
| `--stride N` | 1 | process every N-th frame (5 → 6 fps for 30 fps video) |
| `--start S --end E` | whole video | only this part, in seconds |
| `--ball-method` | `both` | `yolo`, `classic` (ball.py), or `both`. `classic` needs `--stride 1` |
| `--ocr-engine` | `paddle` | `paddle` or `easy` (EasyOCR); falls back to `easy` |
| `--ocr-every N` | 5 | read numbers every N processed frames |
| `--no-ocr` | off | skip number reading |
| `--far-scale` | 2.0 | zoom of the far-court crop (second tracker) |
| `--min-h` / `--far-min-h` | 40 / 15 | ignore people smaller than this (pixels) |
| `--calib` | `calib.json` | set `far_roi` to `null` to skip the far-court pass (2–3× faster) |
| `--tracks` / `--ball` | `tracks.csv` / `ball.csv` | output files |
| `--gpu` | off | run models on CUDA |
| `--conf` | 0.15 | person confidence. 0.25 lost blockers who are half hidden at the net |
| `--iou` | 0.85 | NMS overlap. High keeps our blocker and their hitter as two people |
| `--zoom` | off | second, high-resolution look at the same frame (see below) |
| `--video-hi` | none | higher-resolution copy of the same video for `--zoom` (e.g. the 4K download) |
| `--zoom-config` | none | JSON with `zoom.ZoomConfig` fields, e.g. the best row of `tools/zoom_tune.py` |

**Zoom.** With `--zoom --video-hi game_4k.mp4` every frame is first looked at whole (1080p), then
the net band is cut out of the 4K copy of the same frame in overlapping tiles and pose runs on
each tile at full size. Duplicates are removed by comparing skeletons, not only boxes, so two
players who overlap across the net stay two people. The ball is searched in a small 4K window
around where it should be (last position + velocity) and only in the full frame when lost.
Tune the settings for a new gym or camera with
`python tools/zoom_tune.py eval/zoom_gt_set1.json` (a JSON of hand-checked moments; see the file).

### `identify [--tracks tracks.csv] [--video V] [--number 5] [--reid] [--out player_tracks.csv]`
Decides which tracks belong to your team (by shirt colour, `--team-thr`) and which number each
track wears. A track needs at least `--min-votes` OCR reads with a score of at least `--min-score`.
`--reid` adds tracks of players whose number was never read, matched by appearance (shirt, shorts and
shoe colours plus deep features) against a gallery that grows from game to game.

### `points [--calib] [--tracks] [--ball] [--gap 2.5] [--set-gap 90] [--out points.csv]`
Splits the video into rallies, finds the server of each rally, and applies the rule
**winner of rally k = team that serves rally k+1**. A new set starts after a break longer than
`--set-gap` seconds in which the teams changed ends. It prints every set's score and flags sets that
don't look finished.

### `events VIDEO [--number 5] [options]`
Finds candidate actions for your team: `serve`, `attack` (subtype `spike` / `tip`), `block`
(`two_hands` / `one_hand`), `set` (`jump_set` / `standing_set`), `reception`, `dig`. It also writes
`opp_attacks.csv` (where the opponent attacked from and to).
Main thresholds: `--jump-thr 0.12` (jump height as a fraction of body height), `--net-px 150`,
`--tip-speed 0.45`, `--refractory 1.0` (seconds between two events of one player).
With `--lineup lineup.json` (or `lineup_auto.json` from `formation`), events of players who were off
court are dropped.

### `verify VIDEO [--number 5] [--model claude-sonnet-5-5]`
Optional. Sends a short burst of frames around each event to Claude and stores its label. Needs
`ANTHROPIC_API_KEY` in your environment. Never put the key in a file inside the repository.

### `review [--events events.csv] [--out review.html]`
Builds one page with a clip per event. Correct the `label` / `result` columns in `events.csv`.

### `clips VIDEO [--number 5|5,8|all] [--action ...] [--start 30:00] [--end 55:00] [--set N] [--result kill,error]`
Cuts `--before`/`--after` seconds (default 5/5) around each matching event into a folder named after
the query, plus `index.html` and `events.csv`. `-i` asks the questions interactively. Actions accept
Hebrew (see below).

### `analyze [--points] [--events] [--out-dir report]`
Side-out % per rotation, momentum chart, opponent attack map, our serve and attack maps, runs of points,
and block timing.

### `formation [--setter 7] [--out rotations_auto.csv]`
Infers the rotation of every receiving rally from where players stand (5-1 system), smooths it over
the set, identifies the setter (the player with the most sets) and writes `lineup_auto.json` with
starting line-ups and substitutions.

### `rotations [--lineup lineup.json]`
Lists who stood in which position on every rally.

### `report [--events] [--points] [--out stats.json]`
Final numbers: serves (in %, aces, pressure serves), attacks (kills, errors, spike vs tip),
blocks (stuff, touch, tool, one-hand), receptions, digs, sets. Also writes `stats_players.csv`.

### Tools
- `tools/motion.py [VIDEO]`: net-zone motion for the whole video at 4 samples/s, written to `data/motion4fps.npy`. About 12 minutes for a 2-hour video on a laptop CPU.
- `tools/rally_sheets.py [threshold]`: rally list plus 4×4 contact sheets of the serve moment of every rally (`data/sheets/`), for counting the score by eye.

## Hebrew terms

| Hebrew | command value |
|---|---|
| הנחתה | `attack` (spike) |
| חור | `attack:tip` |
| סרב | `serve` |
| בלוק | `block` |
| יד אחת | `block:one_hand` |
| קבלה | `reception` |
| הגנה | `dig` |
| מסירה | `set` |
| הכל | `all` |

## Speed on CPU

Measured on a 12-core laptop with no GPU, 1080p video:

| settings | seconds per processed frame |
|---|---|
| `yolo11s-pose`, `--imgsz 960`, far pass on, EasyOCR every 2 frames | ~1.8 |
| same, far pass off (`far_roi: null`), OCR every 3 | ~0.6–0.8 (estimate) |

At `--stride 5` a 25-minute set is 9,000 processed frames. For full games use a GPU or the cloud
version in `volley_cloud/`.

## Troubleshooting

| symptom | fix |
|---|---|
| `ImportError: DLL load failed while importing cv2` | `pip uninstall -y opencv-python opencv-python-headless` then `pip install opencv-python-headless` |
| `Download failure for .../yolo11s-pose.pt` | your network blocks GitHub release downloads: put the `.pt` files in `volley/` manually |
| YouTube: `Sign in to confirm you're not a bot` | YouTube turns away an outdated downloader. The program keeps its own up to date (`.venv_dl` when your Python is older than 3.11, because new versions of yt-dlp need 3.11). If the message still comes, YouTube refuses your connection; the program tries once and stops, and does not go around the check. Ask whoever uploaded the match for the original file |
| EasyOCR tries to download models | put them in `volley/models/ocr/` |
| `WARNING camera moved` | re-run `calibrate` at a time after the move and use `--start` to split the run |
| a set's score "does not look finished" | check `points.csv` around that set: usually a timeout was read as a set break, or a rally was missed (try a lower `--gap`) |
| your player is never identified | check `shirt` values in `tracks.csv`; adjust `shirt_hsv` in a `--profile` JSON |
