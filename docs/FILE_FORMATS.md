# File formats (the interfaces between stages)

Every stage reads and writes plain CSV/JSON files. If you replace a stage, write the same columns
and the rest of the pipeline keeps working. Times `t` are in seconds from the start of the video;
`frame` is the frame index in the original video, even when `--stride` skips frames.

## `calib.json`, written by `calibrate`
| key | type | meaning |
|---|---|---|
| `net_top` | `[[x,y],[x,y]]` | left and right ends of the net tape (pixels) |
| `net_floor_left` | `[x,y]` | floor point under the left end of the net |
| `our_side_point` | `[x,y]` | any point on our side in the first set |
| `near_baseline_y`, `far_baseline_y` | number | image y of the two end lines |
| `court_corners` | 4 × `[x,y]` | near-left, near-right, far-right, far-left floor corners (homography to 9 × 18 m) |
| `far_roi` | `[x,y,w,h]` or `null` | far-court crop for the second tracking pass; `null` skips that pass |
| `frame_size` | `[w,h]` | frame size the points were clicked on |
| `net_quad` | 4 × `[x,y]` | the net at the antennas: top left, top right, bottom right, bottom left. Present = the camera stands somewhere else than in the reference match and `view.py` converts everything |
| `ours_hsv` | `[h,h,s,v]` | our shirt: hue from, hue to, least saturation, least brightness (OpenCV units) |
| `bench` | `left` / `right` | side of the picture on which the benches are |
| `action_region` | `[x1,y1,x2,y2]` | optional: where the action model looks; worked out from the court when missing |

All points are pixels of a 1920 × 1080 picture.

## Player profile (`--profile profile.json`, optional)
```json
{"team_name": "Ramat Aviv", "number": "5", "position": "middle", "height_rank": "tall",
 "shirt_hsv": [[95,80,40],[130,255,255]], "shorts_hsv": [[0,0,0],[180,255,70]],
 "shoes_hsv": [[130,60,80],[175,255,255]]}
```
HSV ranges use OpenCV units: H 0–180, S and V 0–255.

## `tracks.csv`, written by `track`
One row per detected person per processed frame.

| column | meaning |
|---|---|
| `frame`, `t` | frame index, time |
| `tid` | track id (far-side pass: +100000) |
| `x1,y1,x2,y2`, `conf` | box and detector confidence |
| `shirt`, `shorts`, `shoes` | fraction of pixels in the profile's colour ranges (0–1) |
| `ocr`, `ocr_conf` | jersey number read on this frame (if any) and its confidence |
| `view` | `near` (full frame) or `far` (zoomed far crop) |
| `k0_x,k0_y,k0_c … k16_x,k16_y,k16_c` | 17 COCO keypoints: 0 nose, 5/6 shoulders, 9/10 wrists, 11/12 hips, 15/16 ankles |

## `ball.csv`, written by `track`
`frame, t, x, y, r, conf`: one ball position per frame where it was found.

## `ball_tracks.json`, written by `track` with the classic method
List of trajectories, each a list of `[frame, x, y, r]`.

## `player_tracks.csv`, written by `identify`
One row per track: `tid, n, start, end, team, number, …`, where `number` is the voted jersey number.

## `points.csv`, written by `points`
| column | meaning |
|---|---|
| `start`, `end` | rally time span |
| `server_team` | `US` / `THEM` |
| `server_end` | `near` / `far` |
| `us_side` | which end we are on |
| `set` | set number |
| `winner` | `US` / `THEM` |
| `us`, `them` | score after this rally |

## `events.csv`, written by `events` and edited by people in `review`
| column | meaning |
|---|---|
| `number` | jersey number |
| `t`, `frame` | contact time |
| `auto` | automatic label: `serve`, `attack`, `block`, `set`, `reception`, `dig` |
| `subtype` | `spike`/`tip`, `two_hands`/`one_hand`, `jump_set`/`standing_set` |
| `conf` | rule confidence (0–1) |
| `label` | **the label that counts**. It starts as `auto`; fix it here |
| `result` | e.g. `kill`, `error`, `blocked`, `stuff`, `touch`, `tool`, `ace`, `in`, `out`, `net` |
| `note` | free text |
| `px`, `py` | take-off position in court metres |
| `one_foot` | took off from one foot (slide) |
| `land_x`, `land_y` | where the ball landed (court metres), when known |
| `set`, `score`, `server_team`, … | rally context added from `points.csv` |
| `claude_label`, `claude_conf` | from `verify`, if run |

## `opp_attacks.csv`, written by `events`
Opponent attacks: `t, tid, from_x, from_y, to_x, to_y, zone_from, zone_to`.

## `lineup.json`, written by hand (see `lineup.example.json`) or as `lineup_auto.json` by `formation`
Starting six per set in rotation order (position 1 = server), the libero, and substitutions with times.

## `stats.json` / `stats_players.csv`, written by `report`
Per player: serves (total, in %, aces, pressure), attacks (total, kills, errors, kill %, spike vs tip), blocks (stuff, touch,
tool, one-hand, timing), receptions, digs, sets. Plus the score of each set.

## Files of the automatic chain (`auto.py`)

- `people2fps.csv` — `t, conf, x1, y1, x2, y2, blue, black, white, yellow`: everyone near the court, twice a second (1080p pixels).
- `serves_auto.csv` — one row per rally: `set, rally, t, next_t` (serve and next serve, seconds), `server` (`us`/`them`), `side`
  (`near`/`far` end line), `near` (which team is near the camera), `us, them` (score *before* the rally), `won`, `p` (how sure).
- `actions_all.csv` — `rally, t, cls, conf, team, blue, x1, y1, x2, y2`: raw detections of the action model.
- `who/<id>.pkl` — one file per action or serve: `event`, `people` (box, 17 key points, colours, number probabilities, look) and `balls`.
  `s<i>` = our serves, `<id>c` = the closer second look at far-side jumps.
- `stats_auto.csv` — `rally, t, number, kind` (`attack`, `decoy`, `block`, `serve`), `result` (`us`/`them` = the rally ended there and who
  won it, `play` = the rally went on, `in`, `error?`, `ace?`), `where` along the net, `with` (block partners), `set, score_us, score_them`,
  `score` (evidence for the player's identity; below 0 = weak).
- `score_check.json` — with `--game`: `official` and `alone`, the set scores `[us, them]` of the association and of the program before it saw them.
- `log.txt` — everything the run printed.
- `eval/serve_train.npz` — what the serve reader learns from, made by `tools/serve_train.py`: `frames` (measurements of `auto_serves.FEATS` every half
  second) with `frame_y` (`n`/`f` = near/far side in serving formation, `x` = neither), `cands` with `cand_y` (1 = a real serve), and the set of each row.
- `eval/serves_gt.json`, `eval/rallies_gt.csv`, `eval/gt_player5_*.json` — hand-checked lists the results are measured against.
