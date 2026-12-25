# Fix loop: how the program is checked and corrected

The goal is that the stats for one player (#5, Noam) are right in all five sets of the 17/12/2026 match.
"Right" is measured, not assumed. The loop repeats until every check passes or a limit is documented.

## Ground truth (built by hand, independently of the program)
1. **Score:** for every rally, who served (from the frames before the serve) gives the winner of the previous rally.
   Stored in `data/rally_servers.csv` and checked by eye on the serve contact sheets.
2. **#5 actions:** for each rally where #5 is on court, a 4K zoom at the moment of each attack, block or serve gives
   the action, its result and the timestamp. These verdicts are stored in `browser_notes.md` and, from now on, in `eval/truth_5.csv`.

## Checks
| check | pass when |
|---|---|
| set scores from `points` | equal to the hand count for every set |
| #5 identified (`identify`) | #5 found in ≥ 90% of the rallies where he is on court (number or shoes) |
| #5 actions (`events`) | recall ≥ 80% and precision ≥ 80% against `truth_5.csv`, per action type |
| results (kill/error/stuff/touch, serve in/out) | ≥ 80% agree with the hand verdicts |

## Loop
1. Run the stage on a set and compare with the ground truth.
2. For every miss, find which stage caused it: tracking, identity, the action rule, or the ball.
3. Fix the cause in code, not the threshold for one example. Re-check on a *different* set so the fix isn't tuned to the case it was made for.
4. Commit with what was wrong and the before/after numbers, and push.
5. Repeat.

## Log
### 2026-12-19, set 1, player #5 (first automatic run vs 4K hand verdicts)
Result: 0 events detected for #5; the hand count has 4 block situations, 2 double blocks closed.
Root causes found:
1. **Jump thrown away when the arms go up** (fixed): the "same body size" check used the box height,
   which grows ~25% when a player raises his arms to block. Now uses the torso (shoulders to hips).
2. **Ball windows in the wrong frame rate** (fixed): with `track --stride 5` the ball exists every 5th
   video frame, but `events` looked for it in the next `fps/2` frames using the processed fps (6),
   i.e. 3 video frames, where there never is a ball. Windows now use the video frame rate.
3. **Players at the net disappear during blocks** (open): at 14:05 and 14:59 the two blocking players
   are not detected at all. Likely non-max suppression merging our blocker with the opponent hitter
   across the net, plus low confidence on jumping poses. Next: `--iou 0.8`, `--imgsz 1280` on rally
   windows only, and re-track.
4. **Generic ball detector sees the ball in 442 of ~7,700 frames** (open, known): attack/set/reception
   rules need the ball. Next: volleyball-specific detector (WASB / fine-tuned YOLO).
5. **Jersey OCR**: "13" stored as #3 on one track; libero #4 never assigned (white shirt fails the blue
   team test). Next: libero colour in the profile; vote on full two-digit reads first.
6. **Walking towards the net looks like a slow jump** (open): ankle rise against an 80th-percentile
   baseline over 2 s. Next: require a rise *and* a return within ~1 s.

### 2026-12-19, set winners (ground truth from Noam: Ramat Aviv won sets 2 and 4)
The automatic server scan gave the winner of all four sets 1-4 the wrong way round
(RA, N, RA, N instead of N, RA, N, RA). An error that systematic is not noise. Leading suspect: the
"near server" test (a person below the near end line 11-2 s before the rally) also fires for
receivers standing deep, and for the server's teammates walking back after the previous point,
so it picks up the receiving side too. Next: require a single isolated person behind the line,
standing still with the ball at hand height, and check against the hand-counted set 5 first half.

### 2026-12-19, zoom pass (`zoom.py`, `tools/zoom_tune.py`)
Ground truth: 5 net moments of set 1 checked by hand on 4K frames (`volley/eval/zoom_gt_set1.json`),
10 fps, CPU only (Intel, 12 threads, shared with a running `track` job, so times are ~2x pessimistic).

| setting | our jumpers found | their jumpers found | people in net band / frame | s / frame |
|---|---|---|---|---|
| old default: full frame, conf 0.25, iou 0.7 | 5/5 | 1/5 | 5.9 | 0.83 |
| full frame, conf 0.15, iou 0.85 | 5/5 | 3/5 | 6.9 | 0.84 |
| **full frame + 4K tiles 640, overlap 0.25, conf 0.15, iou 0.85, dup_kp 0.08** | 5/5 | **4/5** | 15.7 | 3.9 |
| full frame + 4K tiles 960 | 5/5 | 3/5 | 12.4 | 2.8 |

Ball (same windows): full-frame detector every frame 16.7% of frames, 0.83 s/frame;
4K window of 160 px around the predicted position 25.0%, 0.57 s/frame, path consistency 1.0.

Findings and open points:
- The "our jumpers" check is saturated: these 5 moments are easy for every setting. The set-1 losses
  of #5 came from tracking/identification, not from detection in these frames. Harder ground truth
  is needed (far-side jumpers, partly hidden players).
- 15.7 people per frame in the band is more than the real ~10-12 (6 far players, 3-4 near, referee):
  some tile duplicates survive the skeleton merge. Next: count duplicates directly and tune `dup_iou`.
- A jump at the net is not an attack: at 7:09.2 #5 jumped as a decoy and the ball's speed and direction
  did not change as it passed him (checked at 30 fps). Attack = ball changes direction within reach of
  the hand. To add to `events`.
- Defaults changed in `track`: `--conf 0.15 --iou 0.85` (were 0.25 / 0.7). `--zoom` is opt-in because
  it is ~4x slower on CPU; use it on rally windows only.

### 2026-12-24, volleyball action detector (VolleyVision YOLOv8m: block / defense / serve / set / spike)
Test: 10 hand-checked moments of set 1 (`volley/eval/actions_gt_set1.json`), 4K frames at 10 fps,
`tools/actions_test.py`, conf >= 0.10. Two views of the same frame: whole frame 1080p at imgsz 1280,
and the 4K net band at imgsz 1280 (players ~1.7x bigger).

| our action (hand check) | whole frame | net band |
|---|---|---|
| 5 attacks | 5/5 (0.71-0.90) | 5/5, two of them weak (0.10, 0.31) |
| 4 blocks | 3/4 (0.90-0.91) | 3/4 |
| decoy jump 7:09 (no ball contact) | reported as spike 0.55 | spike 0.63 |

- Missed block: #7 alone at 12:58, called "set" (0.91). One man with two hands up looks like a setter.
- Whole frame beats the enlarged band: the detector wants players at the size it was trained on
  (~90-130 px at the model input). So near-side scans use the 1080p court at 2/3 scale.
- Far side (Netanya here): 0 of the expected blocks and only weak spikes. Sets where Ramat Aviv is
  on the far side need another scale or another method.
- A decoy looks like a spike to a single-frame detector; ball contact must decide.
- Same #5 moments with the old rules (tracks + jump + arms): 0 of 7 actions in set 1.
- The weights are not in this repo (upstream licence is stated inconsistently: AGPL-3.0 in the
  sidebar, CC BY-NC-ND 4.0 in the README). Get them from github.com/shukkkur/VolleyVision,
  `Stage II - Players & Actions/actions/yV8_medium/weights/best.pt` -> `volley/models/vv_actions_yv8m.pt`.

`events` fixes: ffmpeg is taken from imageio-ffmpeg when not installed (runs died after finding the
events of sets 2 and 3); opponent attacks are written per output file, not one shared file.

### 2026-12-24, full scan of the near-side sets (1, 3, 5 until the switch)
`tools/action_scan.py --view near`, 123 rallies, 8 fps, OpenVINO on the integrated Intel GPU
(0.12-0.29 s/frame incl. decoding; CPU 0.9 s): 35 minutes. 199 spike/block events of our team with conf >= 0.4,
checked on 5 contact sheets. Player #5: 8 attacks, 9 decoys, 24 blocks -> `volley/eval/gt_player5_near.json`.

- The contact sheet solves identity: shirt number and shoes are readable at the peak of the jump, no tracking needed.
  The tracker-based chain (track -> identify -> events) had found 0 attacks and 0 blocks for #5 in set 1.
- 9 of 17 "spikes" of #5 were decoys. Ball contact decides; until the ball is tracked this stays a manual check.
- The model did not report any of #5's 4 serves (float serve from the left corner, cut by the frame edge).
- Rally winners must come from the next server, never from body language: teams huddle after every rally.
  This corrected five hand verdicts (5:53, 14:59, 63:04, 65:01, 72:40).
- Next: far side (sets 2, 4, end of 5) needs another magnification; number OCR on the event crops to automate identity.

### 2026-12-24, far side: magnification does not help
Net band of the 4K video at input widths 1024 / 1280 / 1600 px, 6 fps, rallies of set 2 between 25:00 and 28:20:
10 / 10 / 11 spike+block events, all of them by the near team (Netanya). The detector knows players seen from behind.
Decision: in sets where we are far, scan the near team and look across the net (their block = our attack,
their spike = our block). Misses attacks and decoys that drew no block.

### 2026-12-24, far side checked by hand (sets 2, 4, end of 5)
Looked across the net at every Netanya spike/block while #5 was front row, on 4K close-ups. Player #5: 5 attacks,
31 blocks, 9 serves -> `volley/eval/gt_player5_far.json`. With the near side: 13 attacks, 55 blocks, 13 serves.

- Pink shoes and the shirt number are readable on the far side in a 640x560 px crop of the 4K frame. Detection is the
  bottleneck there, not identity.
- A crop of the serving spot 1.3 s before each rally shows the server's number: all 9 serves of #5 were found this way,
  including the two service errors (34:47 long, 1:30:22 net). Good candidate for an automatic serve counter.
- The far-side attack count is a lower bound: an attack without a block jump by Netanya leaves no detection.
- `rallies.csv` splits some rallies and counts huddles as rallies (e.g. 50, 61, 65, 68, 88, 96). A rally with no server
  in the first second should be dropped before scores are counted.

### 2026-12-24, the program does it alone (`auto.py`)
Goal: everything that had been done by hand for player 5, without a person. What was learned:

- **Identity belongs to the moment of the jump, not to the track.** Bodies cross just before a block and the track changes its owner.
  Numbers read far from the jump now count less, and a second skeleton of the same body is removed.
- **Shoes beat numbers in the air.** The number is hidden behind the net or an arm, the shoes are not. `looks.py` learns every player's
  look from the moments his number is readable (89% right on unseen far-side tracks). Far-side blocks found: 21 -> 29 of 36.
- **The serving order is in the video.** It moves one place every time we win the serve back; trying all offsets between the sets gives the
  order, and with it who may block at all. The setter shows himself too: he jumps just before a team mate hits.
- **Legal scores repair the serve list.** A missed serve makes the score impossible.
- A changed server without a side-out is proof of a missed rally (set 1, 20:06). Not used by the program yet.
- An event with one hesitant frame on the far side is usually a celebration.
- The hand list was not perfect: eight real blocks were found by the program first.


### 2026-12-25, will it be right on another video?
Prepared for Ramat Aviv – Hapoel Bnei Shimon (22/12/2026: another hall, camera at an angle, dark blue opponents) before that video was available.

- **Draw what you calibrated.** The first page that drew the court over the picture showed at once that the far corners of the *reference* match
  were up to 1.8 m off. Every rule had been tuned on top of the mistake, so nothing had looked wrong.
- **Test the change you expect, not the data you have.** Moving everybody by 0.3 m, or hiding a tenth of the players, took the serve reader from
  189 right point winners to between 68 and 131. Measured in metres, without people who never move, and trained on simulated cameras: 183 to 194.
- **Leave the set out.** Reading a set after learning from it gave 3 exact set scores of 4; reading it without gave 2. The second number is the real one.
- **Ask for a second opinion.** The association publishes the set scores. The program counts first, then compares, then uses them.
- **One clue is not enough.** The setter was found by who jumps before a team mate hits: 13 against 11. With who hits little and who hits on which side
  the answer no longer depends on the camera.
- **The hand list is not sacred.** The official score showed two serves missing in it; the program had them, and was counted wrong for it.
- **Fill the team, not the player.** Player 10 was placed by a margin of 0.8; with other serve lists his place stayed empty and he vanished for three
  sets. Six places must belong to six players, so they are now assigned together.
- Next: the referee's whistle. It sounds before every serve in every hall, whatever the camera sees; `tools/whistle.py` finds it in artificial noise
  and waits for the sound of a real match (`auto.py --url` now downloads it).
- Not solved: white or black shirts; a camera beside the net; a hall in which players hide each other most of the time.
