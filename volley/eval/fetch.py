"""Download a stratified subset of the Volleyball Dataset (Ibrahim et al., CVPR'16) frames
via HTTP range reads of the 62 GB zip. Splits follow the dataset's official video split,
so TUNE and TEST never share a match video."""
import os, random, sys, json
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import remotezip

URL = "https://drive.usercontent.google.com/download?id=17_uJgvxybtU-Pg0eh6PouYs0jSOOtpoq&export=download&confirm=t"
TRAIN = [1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54]
VAL = [0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51]
TEST = [4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47]
TRACK = "/tmp/ds/b/volleyball_tracking_annotation"
OUT = "/tmp/vd"
ACTIONS = ["spiking", "blocking", "setting", "digging"]


def seqs_with_actions(videos):
    out = []
    for v in videos:
        d = f"{TRACK}/{v}"
        if not os.path.isdir(d):
            continue
        for s in os.listdir(d):
            p = f"{d}/{s}/{s}.txt"
            if not os.path.exists(p):
                continue
            labs = set(l.split()[-1] for l in open(p) if l.strip())
            out.append((v, int(s), labs))
    return out


def pick(videos, n, seed):
    rng = random.Random(seed)
    all_ = seqs_with_actions(videos)
    by = defaultdict(list)
    for v, s, labs in all_:
        for a in ACTIONS:
            if a in labs:
                by[a].append((v, s))
    chosen = set()
    per = n // len(ACTIONS)
    for a in ACTIONS:                                   # balanced over the 4 actions
        rng.shuffle(by[a])
        for x in by[a]:
            if sum(1 for c in chosen if c in by[a]) >= per:
                break
            chosen.add(x)
    return sorted(chosen)


def main(n_tune=160, n_test=240, frames="action"):
    if frames == "ball":
        n_tune, n_test = 16, 28
    z = remotezip.RemoteZip(URL)
    plan = {"tune": pick(TRAIN + VAL, n_tune, 1), "test": pick(TEST, n_test, 2)}
    json.dump(plan, open(f"{OUT}_plan_{frames}.json", "w"))
    jobs = []
    for split, items in plan.items():
        for v, s in items:
            rng = range(s - 5, s + 5) if frames == "action" else range(s - 20, s + 21)
            for f in rng:
                name = f"videos/{v}/{s}/{f}.jpg"
                dst = f"{OUT}/{v}/{s}/{f}.jpg"
                if name in z.entries and not os.path.exists(dst):
                    jobs.append((name, dst))

    def get(job):
        name, dst = job
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        for _ in range(3):
            try:
                open(dst, "wb").write(z.read(name)); return 1
            except Exception:
                pass
        return 0
    with ThreadPoolExecutor(16) as ex:
        ok = sum(ex.map(get, jobs))
    print(frames, {k: len(v) for k, v in plan.items()}, "frames downloaded:", ok, "/", len(jobs))


if __name__ == "__main__":
    main(frames=sys.argv[1] if len(sys.argv) > 1 else "action")
