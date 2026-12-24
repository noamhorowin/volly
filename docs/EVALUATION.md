# Evaluation

The rule for every number in this file: **measure on matches that were not used to tune or train.**
A synthetic test once showed the classic ball tracker at 20/20. On real held-out footage it scored
about 1% precision. That is why the scripts in `volley/eval/` split by match.

## Data
- **Volleyball Dataset** (Ibrahim et al., CVPR 2016): 55 matches, with per-player action labels
  (spiking, blocking, setting, digging, …). Tracking annotations by Sendo & Ukita (MVA 2019) and ball annotations
  by Perez et al. (2022). The official train/val/test split is by match.
- `eval/fetch.py` reads only the frames it needs straight from the dataset's ZIP over HTTP range requests
  (`eval/remotezip.py`), so you don't have to download the full 62 GB.

## Current results (held-out test matches)

| what | method | result |
|---|---|---|
| action classes (spike / block / set / dig) | hand rules (`events` logic), tuned on train split | macro-F1 0.26 |
| same | gradient-boosted trees on pose features, model picked by cross-validation | macro-F1 0.50 (spike 0.54, block 0.76, set 0.56, dig 0.15) |
| ball (classic tracker) | `ball.py` | precision ≈ 0.01, recall ≈ 0.01: not usable on real halls |
| rotation from formation | `formation.py` on synthetic formations | 83% from shape alone, ~100% with the setter known. Synthetic data, so an optimistic upper bound |

## The automatic chain (`auto.py`) on Ramat Aviv – Maccabi Netanya, 17/12/2026

Five sets, 2 h 07 min, one camera behind the end line. `python tools/auto_eval.py` compares the program's list with lists that were
checked by eye. **Read this first:** the shirt-number network and the serve reader were trained on this same match and the rules were
written while looking at it, so these numbers are optimistic. The honest test is the next match.

| what | result |
|---|---|
| rallies: hand-checked serves found, right side serving | 205 of 210 (7 extra); winner of all five sets right, exact scores within a point or two |
| serving order, middle blockers, setter | learned from the video, all right; the substitutes at the end of set 1 only partly |
| player 5, all his actions (98 checked) | 88 found with the right kind (90%); 88 of 98 reported are right (90%) |
| … attacks / blocks / serves / decoys | 12 of 13 / 56 of 63 / 13 of 13 / 7 of 9 |
| … result of the action | right for 50 of 56 blocks and all 12 attacks |
| the other players, random sample of 57 moments (`eval/sample_others.json`) | 42 of 51 real actions with the right player and kind (82%) |

The sample of the other players was drawn from an earlier version (41 of its 57 reports were right) and its mistakes were then used to
fix the rules, so 82% is not a held-out number either. What the program is unsure about is marked (`sure = 0`, yellow in the report).
On the way it found eight blocks of player 5 that the hand list had missed; they were confirmed by eye and added to it.

**One set, from nothing.** Set 5 alone, cut from the 1080p video, no 4K, through `analyze_match.bat`: score 13:15 right, serving order and
middles right, 11 of the 12 hand-checked actions of player 5 with the right kind, one block invented. 22 minutes for 19 minutes of video.

Known gaps: receptions, digs and sets are not counted; far-side attacks without a block by the opponent leave no trace; the setter's
own attacks are the weakest class; the first serve of a set can be counted twice while the teams wait.

## Scripts
| script | what it measures |
|---|---|
| `eval/eval_actions.py` | the rule-based classifier; grid-searches thresholds on the train split, reports on test |
| `eval/eval_learned.py` | learned classifier, train vs test |
| `eval/cv_select.py` | model selection by GroupKFold cross-validation (no test leakage) |
| `eval/eval_ball_quick.py` | ball tracker against labelled ball positions |
| `tools/auto_eval.py` | the automatic statistics against hand-checked lists of a match |

## Adding a test
1. Put labels for a match that is **not** in any training set in `eval/` in the same format as the existing
   loaders. A good source is your own match after the `review` step, because `events.csv` with fixed labels is ground truth.
2. Report train and test numbers separately. If train is much higher than test, the method is overfitting.
3. Add the result to the table above in the same pull request.
