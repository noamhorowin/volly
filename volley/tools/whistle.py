"""whistle.py - when does the referee blow the whistle? He does before every serve and at the end of every rally, in every hall.

    python tools/whistle.py data/my_match_sound.m4a --out data/my_match/whistles.csv

Not used by auto.py yet: so far it has only been tested on artificial hall noise (every whistle at least as loud as the noise was found).

A whistle is a tone: for 0.15 to 2.5 s nearly all the energy between 2 and 5.5 kHz sits at one steady pitch. Shoes squeak in the same range
but glide and stop early, shouts and drums are spread over many pitches. A referee keeps his whistle for the whole match, so the pitch that
comes back most often among the long tones is looked for once more, and then weaker and shorter ones at that pitch count too.
"""
import argparse, os, subprocess, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RATE, WIN, HOP = 16000, 512, 160                 # 32 ms windows, a new one every 10 ms
LOW, HIGH = 2000, 5500


def sound(path):
    import vstats as V
    b = subprocess.run([V.ffmpeg_exe(), "-v", "error", "-i", path, "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"], stdout=subprocess.PIPE).stdout
    return np.frombuffer(b, np.int16).astype(np.float32) / 32768


def tones(x, block=6000):
    """per 10 ms: pitch of the strongest tone in the band (Hz), and how far it stands out of the band around it (dB)."""
    w = np.hanning(WIN).astype(np.float32); f = np.arange(WIN // 2 + 1) * RATE / WIN; band = np.flatnonzero((f >= LOW) & (f <= HIGH)); n = max(0, (len(x) - WIN) // HOP + 1); P, S = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for a in range(0, n, block):
        k = np.arange(a, min(n, a + block)); E = np.abs(np.fft.rfft(x[k[:, None] * HOP + np.arange(WIN)[None]] * w, axis=1)[:, band]) ** 2 + 1e-9; i = E.argmax(1); r = np.arange(len(k))
        near = sum(E[r, np.clip(i + d, 0, len(band) - 1)] for d in (-2, -1, 0, 1, 2)); mask = np.abs(np.arange(len(band))[None] - i[:, None]) > 6; rest = np.where(mask, E, np.nan); S[k] = 10 * np.log10(near / (np.nanmean(rest, 1) * 5)); P[k] = f[band][i]
    return P, S


def runs(ok, gap):
    """stretches of True, small holes closed."""
    i = np.flatnonzero(ok)
    if not len(i):
        return []
    cut = np.flatnonzero(np.diff(i) > gap + 1); return list(zip(i[np.r_[0, cut + 1]], i[np.r_[cut, len(i) - 1]]))


def find(P, S, strong=13., weak=9.):
    """[(start s, length s, pitch Hz, dB)], pitch of the referee's whistle or None."""
    def steady(level, shortest, pitch=None):
        ok = S > level
        if pitch is not None:
            ok &= np.abs(P - pitch) < 130
        T = []
        for a, b in runs(ok, 3):
            p, s = P[a:b + 1], S[a:b + 1]; m = np.median(p); keep = np.abs(p - m) < 100
            if keep.mean() > .7 and shortest <= (b - a + 1) * HOP / RATE <= 2.5:
                T.append((a * HOP / RATE, (b - a + 1) * HOP / RATE, float(m), float(np.median(s))))
        return T
    long = steady(strong, .2)
    if len(long) < 8:
        return long, None
    p = np.array([t[2] for t in long]); w = np.array([min(t[1], 1.) * t[3] for t in long]); grid = np.arange(LOW, HIGH, 25); h = np.array([w[np.abs(p - g) < 90].sum() for g in grid]); best = float(np.median(p[np.abs(p - grid[h.argmax()]) < 90]))
    if h.max() < .35 * w.sum():                  # no pitch comes back: keep only what is clear by itself
        return long, None
    T = steady(weak, .12, best); out = []
    for t in sorted(T):
        if out and t[0] - (out[-1][0] + out[-1][1]) < .25:
            a = out.pop(); t = (a[0], t[0] + t[1] - a[0], a[2], max(a[3], t[3]))
        out.append(t)
    return out, best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("sound"); ap.add_argument("--out", default=""); a = ap.parse_args(); T, pitch = find(*tones(sound(a.sound)))
    print(len(T), "whistles", f"at about {pitch:.0f} Hz" if pitch else "(no pitch of a referee's whistle found)")
    if a.out:
        import pandas as pd
        pd.DataFrame(T, columns=["t", "length", "pitch", "db"]).round(2).to_csv(a.out, index=False); print("->", a.out)


if __name__ == "__main__":
    main()
