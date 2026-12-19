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

## Scripts
| script | what it measures |
|---|---|
| `eval/eval_actions.py` | the rule-based classifier; grid-searches thresholds on the train split, reports on test |
| `eval/eval_learned.py` | learned classifier, train vs test |
| `eval/cv_select.py` | model selection by GroupKFold cross-validation (no test leakage) |
| `eval/eval_ball_quick.py` | ball tracker against labelled ball positions |

## Adding a test
1. Put labels for a match that is **not** in any training set in `eval/` in the same format as the existing
   loaders. A good source is your own match after the `review` step, because `events.csv` with fixed labels is ground truth.
2. Report train and test numbers separately. If train is much higher than test, the method is overfitting.
3. Add the result to the table above in the same pull request.
