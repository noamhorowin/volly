# Architecture

VOLLY is a chain of independent stages connected by files. Each stage does one job, writes a
CSV/JSON file (see [FILE_FORMATS.md](FILE_FORMATS.md)), and can be replaced as long as the
file it writes keeps the same columns. That is the main extension point for contributors: if you
build a better ball tracker, it only has to write `ball.csv`.

```
               calib.json
                   │
video ─► track ─► tracks.csv ─► identify ─► player_tracks.csv ─┐
           │                                                     │
           └──► ball.csv ─► points ─► points.csv ───────────────┼─► events ─► events.csv ─► review / verify
                                         │                       │                │
                                         └─► formation ─► lineup_auto.json ───────┘
                                                                                  ▼
                                                              report · clips · analyze · rotations
```

## Stages

### 1. Calibration (`calibrate.py`, manual, once per camera position)
A page in the browser asks for the crossings of the court lines. A least-squares fit gives a **homography**
from image pixels to court metres: x runs across 0–9 and y along 0–18, with the net at y = 9. Every later
"where on the court" answer goes through it (`to_court()`, `View.uv()`). The page draws the fitted court over the picture, because a wrong
calibration is silent: the far corners of our own reference match were up to 1.8 m off for a week and nothing complained.
The net line gives `dist_to_net()` in pixels.
`far_roi` is the rectangle around the far half that gets a second, zoomed tracking pass.

### 2. Tracking (`track`)
- **People:** Ultralytics YOLO11-pose on every processed frame, with ByteTrack keeping IDs over time.
  Pose gives 17 COCO keypoints per person: ankles for jumps and wrists for contacts.
- **Far side:** the far half is small in an end-line camera, so it is cropped, upscaled by `--far-scale`
  and run through a separate tracker. IDs get +100000 so the two passes never collide.
- **Appearance:** for each person, the fraction of shirt, shorts and shoe pixels inside HSV ranges from
  the player profile (`hsv_frac`).
- **Numbers:** EasyOCR or PaddleOCR on an enlarged torso crop, digits only. The reads are later voted per
  track, so a few misreads don't matter.
- **Ball:** a generic YOLO "sports ball" detector, and/or the classic tracker in `ball.py`
  (3-frame differencing → candidates → constant-acceleration track linking → split at contacts).
- **Zoom (`zoom.py`, `--zoom`):** the decisive actions happen in a ~1100×500 px band around the
  net where 4–8 players overlap. Full-frame inference shrinks it, and NMS deletes one of two
  overlapping players. The zoom pass runs pose on overlapping 4K tiles of that band (players 2–3× bigger),
  maps the results back, and merges them with the full-frame detections using box overlap AND
  skeleton distance (`merge`). Tracking IDs come from ultralytics' BYTETracker fed with the merged
  boxes (`make_tracker`, `track_step`). Ball: constant-velocity prediction → small 4K window →
  detector; full frame only after `ball_lost` misses. `tools/zoom_tune.py` grid-searches tile size,
  overlap, NMS IoU, confidence and the merge threshold against `eval/zoom_gt_*.json`.
- **Camera movement:** phase correlation against the first frame every 10 s, with a warning if it moved.

### 3. Identification (`identify`)
A track belongs to your team if its median shirt-colour fraction exceeds `--team-thr`. Its number is the
OCR vote winner. `--reid` matches unnamed tracks to named ones by ResNet50 features plus colour
histograms, and keeps a gallery (`gallery/`) that improves across games.

### 4. Score (`points`)
Rallies are stretches where the ball is seen, with gaps of at most `--gap` seconds. The **server** of a rally
is the team with a player behind its end line at the start. If no one is behind a line, the team with
3 or more players deep in its half is the receiving team. The **serve rule** then gives the winner:
whoever serves rally k+1 won rally k. Sets are long breaks in which the teams changed ends; a break
without an end change is a timeout. The hall scoreboard is never read.

### 5. Actions (`events`)
Rules on pose plus ball, per player:
- **jump** = rise of the ankles above the player's own standing floor level (rolling 80th percentile),
  as a fraction of body height. A rise only counts if the body's apparent height stays the same, which
  rejects players walking away from the camera.
- **position** is measured where the player took off, not mid-air, because the box bottom leaves the
  floor in a jump.
- **serve**: behind an end line, arms up, ball at the hand.
- **block**: jump, arms up, near the net, ball *not* at the hand (one or two hands).
- **attack**: jump, arms up, ball at the hand, fast ball after contact. A slow ball counts as a **tip**.
- **set**: ball at both hands above the head, soft and upward.
- **reception / dig**: arms low and together, ball goes up. The first low contact in a rally the opponent
  served is the reception; later ones are digs.
- **opponent attacks**: the same rules on players inside the opponent's half, ignoring people outside the court
  (referees, coaches, fans).

### 6. Rotations (`formation`, `rotation.py`)
In a 5-1 system, the six rotations have distinct serve-receive shapes. `formation.py` matches the players'
court positions at the serve to templates of the six formations with the Hungarian algorithm, and smooths
the result over the set: rotations advance by one on each side-out. Rotations k and k+3 look alike, so
the setter (the player with the most sets) decides between them.

### 7. Outputs
`report` aggregates `events.csv` (reviewed labels win over automatic ones) into per-player stats.
`clips` cuts the video with ffmpeg. `analyze` draws charts with matplotlib.

## Statistics without a person (`auto.py`)

A second, newer chain that needs no review step. One command runs it; every stage writes a file and can be replaced alone.

```
video ─► auto_people.py ─► people2fps.csv ─► auto_serves.py ─► serves_auto.csv ─► tools/action_scan.py ─► actions_all.csv
                                                                      │                                        │
                                                                      ├───────────────► auto_who.py ◄──────────┘   (4K video)
                                                                      ▼                      │
                                                               auto_stats.py ◄───────── data/who/*.pkl
                                                                      │
                                                                      └─► stats_auto.csv · stats_auto_<player>.html
```

0. **Any camera (`calibrate.py`, `view.py`)** — the rules at the net were written for one camera behind the end line. For another camera two
   maps bring everything there: the *floor* map (court lines → metres) for where people stand, and the *net* map (the net's own four corners)
   for hands, shoulders and tape. `tools/view_test.py` moves a finished match into another camera and checks that the statistics stay the same.
1. **People (`auto_people.py`)** — a person detector on the whole match, twice a second: box and shirt colour.
2. **Serves and score (`auto_serves.py`)** — a serve looks the same everywhere: one player behind an end line, nobody else deep on that side,
   the other side spread out to receive. Everything is measured in court metres; people who stand on one spot for minutes (line judges, substitutes,
   ball boys) are left out. A small classifier scores every half second for "near side serves" / "far side serves". It has learned from one match,
   but not only as that match was filmed: `tools/serve_train.py` films it again from random simulated cameras, with hidden players and a slightly
   wrong calibration. Without that, moving everybody by 0.3 m was enough to lose a third of the serves. Dynamic
   programming then picks the list of serves that is *also a legal volleyball match*: whoever won the last rally serves,
   sets end at 25 (15) with a lead of two, teams change ends between sets. A serve that was missed or invented makes the score
   illegal, and that is how it gets repaired. With `--game` the official set scores (`official.py`) check the result and then tighten the rule: only chains that end in those scores count,
   a warm-up that looks like a set is left out, and if the shirts don't show when the teams change ends, the sets are cut at the longest breaks.
3. **Actions (`tools/action_scan.py`)** — an action model on the near half. It sees only the near side reliably, so when our team is
   far away it sees the *opponent*: their attack means our block, and their block means our attack.
4. **Who (`auto_who.py`, `numbers_net.py`)** — around every action a window is cut from the 4K video: skeletons, ball, and the shirt
   numbers read by a small network trained for these shirts. When our team is on the far side the jump gets a second, closer look.
5. **Statistics (`auto_stats.py`)**
   - *Following people*: positions and number readings together, so two players who cross do not swap names.
   - *Serving order*: learned from the numbers seen at our serves. The order moves by one place each time we win the serve back;
     all offsets between the sets are tried and the one that explains the sightings best wins. The two opposite
     places that are mostly seen in the front row and jump in the middle of the net are the middle blockers.
   - *Six places, six players*: the places are filled jointly, not one player at a time, so nobody's place stays empty because he was read badly.
   - *Setter*: the place in the order that jumps just before a team mate hits, hits little himself, and whose opposite man hits on the right
     while the other two hit on the left. Three clues together, because any single one was close to a coin flip in another camera.
   - *Who jumped*: only the three front-row players may block or attack at the net, so they compete for the jumps; numbers decide,
     and what the shirts don't show is settled by elimination and by the place along the net.
   - *Attack or block*, *decoy*, *result*: short rules, each written next to the code.
   - *Two cameras* (`--second`): a second video from the other end line replaces the far side. `clocks()` finds the time between the two videos from the
     serves, `two_cameras()` takes every rally from the camera on our side of the net.

Accuracy is measured with `tools/auto_eval.py` against lists that were checked by hand; see [EVALUATION.md](EVALUATION.md).

## Optional cloud path (`volley_cloud/`)
- `cloud.py`: sends short frame bursts around candidate events to the Claude API for a label
  (`JUDGE` prompt) and a rotation read (`ROTATION` prompt).
- `train_cloud.py`: fine-tunes a YOLO ball detector and trains an action classifier on pose features.
  It splits by match (`GroupKFold`) so no match appears in both training and test data.

## Design rules
- **Every stage writes a file.** Stages can be re-run, inspected and replaced on their own.
- **Candidates, then review.** Automatic labels are suggestions; `review` is how a human makes them trustworthy.
- **No scoreboard.** The score is always derived from the serve rule.
- **Evaluate on held-out matches.** Never tune on the match you report results for (see [EVALUATION.md](EVALUATION.md)).

## Known weak points
These are the most useful places to contribute, in rough order of impact:

1. **Ball tracking.** The generic YOLO detector misses the ball often. The classic tracker failed on real footage:
   about 1,100 motion blobs per frame in a busy hall. Next step: WASB-SBDT, a pretrained volleyball ball
   detector, or fine-tuning on labelled frames.
2. **Action recognition.** The hand-written rules reach macro-F1 ≈ 0.26 on held-out matches of the Volleyball
   Dataset. A small learned model on pose features reaches ≈ 0.50, and digs are the weakest class. Next step:
   a pose-sequence model (ST-GCN / PoseC3D) trained on reviewed clips.
3. **Identity across occlusions.** ByteTrack switches IDs when players cross. Number reading fixes this
   only when the number is visible. Next step: tracklet-level jersey recognition and an OSNet re-ID with
   stronger shoe and shorts cues.
4. **Formation templates** come from coaching knowledge, not data. They should be fitted on a labelled match.
5. **Speed on CPU.** About 1–2 s per frame. Batching, ONNX/OpenVINO export or a smaller far-side model would help.
6. **Single camera.** The far side is small and partly hidden by the net. A second upload from the other end line fixes this (`auto_stats.py --second`); with one camera
   the far side stays the weaker half.
