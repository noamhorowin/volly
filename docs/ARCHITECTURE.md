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

### 1. Calibration (`calibrate`, manual, once per video)
Ten clicked points. The four court corners give a **homography** (`cv2.getPerspectiveTransform`)
from image pixels to court metres: x runs across 0–9 and y along 0–18, with the net at y = 9. Every later
"where on the court" answer goes through `to_court()`. The net line gives `dist_to_net()` in pixels.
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
6. **Single camera.** The far side is small and partly hidden by the net. Syncing a second upload of the same match
   (for example the opponent's camera) by audio would fix this.
