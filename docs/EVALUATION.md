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
| rallies: hand-checked serves found, right side serving | 209 of 212 (7 extra) |
| score of the five sets, against the official one (iva.org.il) | 18:25 25:23 23:25 25:23 13:15; official 17:25 25:22 23:25 25:21 13:15 |
| serving order, middle blockers, setter | learned from the video, all right; the substitutes at the end of set 1 only partly |
| player 5, all his actions (98 checked) | 87 found with the right kind (89%); 87 of 96 reported are right (91%) |
| … attacks / blocks / serves / decoys | 12 of 13 / 55 of 63 / 13 of 13 / 7 of 9 |
| … result of the action | right for 49 of 55 blocks and all 12 attacks |
| the other players, random sample of 57 moments (`eval/sample_others.json`) | 43 of 51 real actions with the right player and kind (84%) |

The sample of the other players was drawn from an earlier version (41 of its 57 reports were right) and its mistakes were then used to
fix the rules, so 84% is not a held-out number either. What the program is unsure about is marked (`sure = 0`, yellow in the report).
On the way it found eight blocks of player 5 that the hand list had missed; they were confirmed by eye and added to it.

### What to expect in a match it has not seen

`python tools/serve_train.py --check` reads every set with a model that never saw that set, as it was filmed and as cameras that do not exist
would have filmed it (random places behind the near half, players hidden behind others, detector noise, calibration by hand a few pixels off).

| serves of all five sets (212) | right | wrong | point winner right |
|---|---|---|---|
| as filmed | 203 | 9 | 201 |
| four simulated cameras | 194–199 | 7–10 | 186–195 |
| simulated camera, poor detector | 179 | 13 | 162 |
| as filmed, official set scores given | 204 | 7 | 202 |
| four simulated cameras, official set scores given | 199–203 | 8 | 191–201 |
| simulated camera, poor detector, official set scores given | 197 | 12 | 194 |

The version before this test existed read the filmed match just as well and fell to 153 right serves and 115 right winners in a simulated
camera. **A good number on the match you tuned on says nothing about the next hall.** Two causes: positions were compared in pixels of one
picture, and the far corners of the reference calibration were up to 1.8 m off, which the tuning had quietly absorbed.

The whole chain with serves read that way (action model, shirt numbers and rules still know the match):

| | player 5 found | player 5 reported right | other players |
|---|---|---|---|
| before | 80 of 98 | 80 of 95 | 37 of 51 |
| now, with or without the official set scores | 86 of 98 (88%) | 86 of 98 (88%) | 40 of 51 (78%) |

Those are the numbers to expect at best from a new match filmed about as well as this one. Another hall can still bring something
that no simulation contains, so every run with `--game` prints the program's own score next to the official one.

The official score also corrected the hand list: it had two serves too few in set 2. The program had "invented" exactly those two (26:41 and 38:08),
and the video shows that both were real. A third disagreement (12:57) was a wrong time in the hand list. Set 5 still has one serve too many in it.

**One set, from nothing.** Set 5 alone, cut from the 1080p video, no 4K, court clicked on the calibration page: serving order, middle blockers and
setter right; all 29 serves of the hand list found, three invented, so the program alone counted 17:15 instead of 13:15 (with `--game` or `--scores`
it is exact); 10 of the 12 hand-checked actions of player 5 with the right kind, one serve invented. 22 minutes on a laptop for 19 minutes of video.

**A real second camera, single pictures only.** Netanya filmed the same match from the other end line (1080p, another lens, closer to the court). The video itself has not been analysed yet;
these are pictures looked up at known moments of sets 2 and 4, where player 5 is on the far side of our own video:

| step | result on their pictures |
|---|---|
| action model, 12 attacks and blocks of player 5 that were checked by hand | 12 of 12 found, right kind, right team |
| shirt numbers of our players near the camera, one picture each | 13 of 13 read right (a 14th was not readable and was left open) |
| serves, our match filmed through that lens (simulated, sets never seen by the reader) | 202–206 of 212 right, 4–7 wrong |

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
| `tools/serve_train.py --check` | the serve reader on sets it has not learned from, as filmed and from simulated cameras |
| `tools/view_test.py` | a finished match moved into another camera's picture: do the statistics stay the same? |

## Adding a test
1. Put labels for a match that is **not** in any training set in `eval/` in the same format as the existing
   loaders. A good source is your own match after the `review` step, because `events.csv` with fixed labels is ground truth.
2. Report train and test numbers separately. If train is much higher than test, the method is overfitting.
3. Add the result to the table above in the same pull request.
