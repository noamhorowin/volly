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
