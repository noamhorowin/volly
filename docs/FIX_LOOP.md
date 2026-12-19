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
