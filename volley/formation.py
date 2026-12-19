"""Read our rotation from the serve-receive formation (5-1 system), and the starting line-up
and substitutions from it - no manual input.

5-1 = one setter (S), opposite (O) diagonal to him, two outside hitters (OH, 'קבלן') and two
middles (MB, 'קצרן'); the libero (L) replaces the back-row middle. Rotation k = setter in
position k. In serve receive:
  * 3 receivers (the two OH + L) stand in a line ~6.5 m from the net, ordered left/right by
    their rotational positions (overlap rule);
  * front-row non-receivers (MB, and O or S when front row) wait at the net;
  * a back-row setter hides near the net to run in; a back-row opposite hides deep.
Symmetry warning: with nobody identified, rotation k and k+3 have the same shape (setter and
opposite, the two OH and the two MB swap places). One known player - the setter, found as the
one who makes the second-ball sets - removes the ambiguity.
We build that template for each of the 6 rotations and match the 6 observed players to it
(Hungarian assignment, cost = distance in metres). The rotation with the lowest cost wins;
the gap to the runner-up is the confidence. If players' numbers are known, the matched slots
give the line-up (who is in position 1..6), and a new number on court = substitution.

Coordinates: our own half, x = 0 (zone-4 side / left) .. 9 (zone-2 side / right),
d = distance from the net, 0 .. 9.
"""
import numpy as np

ORDER_5_1 = ["S", "OH1", "MB1", "O", "OH2", "MB2"]       # positions 1..6 in rotation 1
X_BY_POS = {4: 1.5, 3: 4.5, 2: 7.5, 5: 1.5, 6: 4.5, 1: 7.5}
FRONT = {2, 3, 4}


def roles_in_rotation(rot):
    """{role: position} when the setter is in position `rot`."""
    # setter in position `rot`; the cyclic order S, OH1, MB1, O, OH2, MB2 follows him
    return {role: (i + rot - 1) % 6 + 1 for i, role in enumerate(ORDER_5_1)}


def template(rot):
    """expected serve-receive spot (x, d) for each role in rotation `rot` (5-1 + libero)."""
    rp = roles_in_rotation(rot)
    spots = {}
    back_mb = [r for r in ("MB1", "MB2") if rp[r] not in FRONT][0]
    receivers = ["OH1", "OH2", "L"]
    rec_pos = {"OH1": rp["OH1"], "OH2": rp["OH2"], "L": rp[back_mb]}
    # receivers spread over three lanes, keeping their left/right order (overlap rule)
    order = sorted(receivers, key=lambda r: (X_BY_POS[rec_pos[r]], rec_pos[r]))
    for r, x in zip(order, (1.5, 4.5, 7.5)):
        spots[r] = (x, 6.5)
    for role in ("S", "O", "MB1", "MB2"):
        if role == back_mb:
            continue                                       # libero is in for him
        p = rp[role]
        if p in FRONT:
            spots[role] = (X_BY_POS[p], 1.0)               # waits at the net
        elif role == "S":
            # overlap rule: a back-row player must stay deeper than the front-row player of his
            # column (1-2, 6-3, 5-4). If that front player drops back to receive, hide behind him.
            front_mate = {1: 2, 6: 3, 5: 4}[p]
            mate = [r for r, q in rp.items() if q == front_mate][0]
            if mate in receivers:
                spots[role] = (X_BY_POS[p], 8.5)
            else:
                spots[role] = (min(8.0, X_BY_POS[p] + 1.0), 3.0)   # hides close to the net, runs in
        else:
            spots[role] = (X_BY_POS[p], 8.5)               # back-row opposite hides deep
    return spots


def infer_rotation(points, libero_idx=None, known_roles=None):
    """points: list of 6 (x, d) court positions of our players at the serve (theirs).
    libero_idx: index of the libero in `points` if known (different shirt colour).
    known_roles: {point index: role} for players we recognised (e.g. our setter's number).
    Returns (rotation 1..6, {role: point index}, cost, confidence)."""
    from scipy.optimize import linear_sum_assignment
    P = np.asarray(points, float)
    best = []
    for rot in range(1, 7):
        T = template(rot)
        roles = list(T)
        C = np.array([[np.hypot(*(P[i] - np.array(T[r]))) for r in roles] for i in range(len(P))])
        if libero_idx is not None:
            C[libero_idx, :] += 50.0
            C[libero_idx, roles.index("L")] -= 50.0
        for i, role in (known_roles or {}).items():
            for j, r in enumerate(roles):
                same = r == role or (role == "OH" and r.startswith("OH")) or (role == "MB" and r.startswith("MB"))
                if not same:
                    C[i, j] += 50.0
        rows, cols = linear_sum_assignment(C)
        cost = float(C[rows, cols].sum())
        best.append((cost, rot, {roles[c]: int(r) for r, c in zip(rows, cols)}))
    best.sort()
    conf = (best[1][0] - best[0][0]) / max(best[1][0], 1e-6)
    return best[0][1], best[0][2], round(best[0][0], 2), round(conf, 3)


def lineup_from(rot, role_to_idx, numbers):
    """numbers[i] = jersey of observed player i ('' if unknown). -> positions 1..6 list."""
    rp = roles_in_rotation(rot)
    pos = {}
    for role, i in role_to_idx.items():
        if role == "L":
            continue
        pos[rp[role]] = numbers[i]
    return [pos.get(p, "") for p in range(1, 7)]


def substitutions(onc_by_rally):
    """onc_by_rally: list of (t, set of numbers on court). -> list of (t, out, in)."""
    subs = []
    for (t0, a), (t1, b) in zip(onc_by_rally, onc_by_rally[1:]):
        gone, new = a - b, b - a
        if len(gone) == 1 and len(new) == 1:
            subs.append((t1, next(iter(gone)), next(iter(new))))
    return subs


def rotation_costs(points, libero_idx=None, known_roles=None):
    """cost of every rotation 1..6 for one serve-receive snapshot."""
    from scipy.optimize import linear_sum_assignment
    P = np.asarray(points, float)
    out = {}
    for rot in range(1, 7):
        T = template(rot); roles = list(T)
        C = np.array([[np.hypot(*(P[i] - np.array(T[r]))) for r in roles] for i in range(len(P))])
        if libero_idx is not None:
            C[libero_idx, :] += 50.0; C[libero_idx, roles.index("L")] -= 50.0
        for i, role in (known_roles or {}).items():
            for j, r in enumerate(roles):
                if not (r == role or r.startswith(role)):
                    C[i, j] += 50.0
        rr, cc = linear_sum_assignment(C)
        out[rot] = float(C[rr, cc].sum())
    return out


def smooth_rotations(rallies):
    """Use the rules over a whole set. rallies: list of dicts with
         'sideout': True if WE won the previous rally while THEY served (we rotate before this rally)
         'costs':   {rot: cost} from a receive snapshot, or None if we served / no snapshot.
    Our rotation only changes at a sideout, by one step (setter 1 -> 6 -> 5 ...). So the whole
    set is fixed by its first rotation: try all 6 and keep the one that fits all snapshots best.
    Returns the rotation for every rally."""
    best = None
    for start in range(1, 7):
        rot, total, seq = start, 0.0, []
        for r in rallies:
            if r.get("sideout"):
                rot = 6 if rot == 1 else rot - 1
            seq.append(rot)
            if r.get("costs"):
                total += r["costs"][rot]
        if best is None or total < best[0]:
            best = (total, seq)
    return best[1]
