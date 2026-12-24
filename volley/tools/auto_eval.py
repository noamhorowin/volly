"""auto_eval.py - the automatic list (auto_stats.py) against the hand-checked list of one player.

    python tools/auto_eval.py --stats data/stats_auto.csv --player 5

Prints found / missed / extra for every kind of action, how often kind and result are right, and the totals per set.
"""
import argparse, glob, json, os, sys

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
import pandas as pd
from auto_stats import compare


def sample(A, E, show=False):
    """the other players: of the sampled moments, how many are reported correctly now, and how many old mistakes are gone."""
    A = A[A.kind != "serve"]; right = wrong = gone = missed = 0; bad = []
    for e in E:
        q = A[(A.t - e["t"]).abs() < .75]; q = q[q.number != 5]; hit = ((q.number == e["number"]) & (q.kind == e["kind"])).any(); same = ((q.number == e["said"][0]) & (q.kind == e["said"][1])).any()
        was = e["said"] == [e["number"], e["kind"]]; right += hit; wrong += not hit and (same or len(q) > 0 and not was); gone += not was and not hit and not same; missed += was and not hit
        if not hit:
            bad.append((e["t"], e["number"], e["kind"], [(int(n), k) for n, k in zip(q.number, q.kind)]))
    n = sum(e["number"] is not None for e in E); print(f"other players, {len(E)} sampled moments: {right} of {n} real actions reported with the right player and kind = {right / n:.0%}; at first {sum(e['said'] == [e['number'], e['kind']] for e in E)} of {len(E)} reports were right")
    if show:
        print("still not right:", *bad, sep="\n  ")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stats", default="data/stats_auto.csv"); ap.add_argument("--player", type=int, default=5)
    ap.add_argument("--gt", default=os.path.join(P, "eval", "gt_player{}_*.json")); ap.add_argument("--list", action="store_true", help="also list every difference"); a = ap.parse_args()
    A = pd.read_csv(a.stats, keep_default_na=False); C, X = compare(A, sorted(glob.glob(a.gt.format(a.player)), reverse=True), a.player); rows = []
    for far in (False, True):
        for k in ("attack", "decoy", "block", "serve"):
            q = C[(C.kind == k) & (C.far == far)]; f = q[q.auto_kind != "-"]; r = f[(f.kind == f.auto_kind)]
            rows.append(dict(side="far" if far else "near", kind=k, hand=len(q), found=len(f), right_kind=len(r), right_result=(r.result == r.auto_result).sum() if k != "decoy" else "", extra=sum(p["kind"] == k and bool(p["far"]) == far for p in X)))
    T = pd.DataFrame(rows); print(T.to_string(index=False)); n, h, x = T.right_kind.sum(), T.hand.sum(), T.extra.sum()
    print(f"\nall actions: {n} of {h} found with the right kind = {n / h:.0%}; {n} of {n + x + (T.found - T.right_kind).sum()} reported are right = {n / (n + x + (T.found - T.right_kind).sum()):.0%}")
    f = os.path.join(P, "eval", "sample_others.json")
    if a.player == 5 and os.path.exists(f):
        sample(A, json.load(open(f))["events"], a.list)
    if a.list:
        print("\ndifferences\n", C[(C.kind != C.auto_kind) | (C.result != C.auto_result) & (C.kind != "decoy")].to_string(), "\n\nextra\n", pd.DataFrame(X).to_string())


if __name__ == "__main__":
    main()
