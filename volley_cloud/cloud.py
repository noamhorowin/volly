"""cloud version: the heavy JUDGEMENT goes to Claude (API); heavy TRAINING goes to a cloud GPU.

What runs where and why
  local (your PC)  : reading every frame (30 fps), tracking, ball flight - cheap, needs the full video.
  Claude API       : judgement on short frame BURSTS the local code picked out -
                     action type and result (soft block vs stuff, tip vs spike), blurry jersey numbers,
                     rotation from a receive formation, and the coach-style written report.
                     Claude does NOT train or run models; it looks at images and decides.
  cloud GPU        : training (train_cloud.py) - e.g. a ball detector and an action classifier.

Why bursts and not single images: around each candidate moment we send ~10 frames over 0.5 s,
cropped around the player and enlarged, so the motion (jump, swing, touch) is visible.
Needs ANTHROPIC_API_KEY in the environment.
"""
import argparse, base64, json, os
import numpy as np

MODEL = os.environ.get("VSTATS_CLAUDE_MODEL", "claude-sonnet-5-5")


def burst(video, t, box=None, n=10, span=0.5, pad=1.6, size=448):
    """n frames over `span` seconds centred on t, cropped around `box` (x1,y1,x2,y2) and enlarged."""
    import cv2
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out = []
    for k in range(n):
        tt = t - span / 2 + span * k / max(1, n - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(tt * fps)); ok, f = cap.read()
        if not ok:
            continue
        if box is not None:
            x1, y1, x2, y2 = box; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            h = (y2 - y1) * pad; w = max(h * 1.2, (x2 - x1) * pad)
            f = f[max(0, int(cy - h)):int(cy + h * 0.6), max(0, int(cx - w)):int(cx + w)]
        s = size / max(f.shape[:2]); f = cv2.resize(f, None, fx=s, fy=s)
        out.append(base64.b64encode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode())
    return out


def ask(images, prompt, max_tokens=300):
    import anthropic
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}} for b in images]
    content.append({"type": "text", "text": prompt})
    msg = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=max_tokens,
                                                messages=[{"role": "user", "content": content}])
    txt = msg.content[0].text
    try:
        return json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
    except Exception:
        return {"raw": txt}


JUDGE = """{n} consecutive frames ({dt:.2f}s apart) from an indoor volleyball match, cropped around
player #{num} (blue shirt). The local detector thinks this is a "{auto}".
Decide what the player did and the outcome. Volleyball terms of this team: הנחתה = spike,
חור = tip, סרב = serve, קבלה = reception, הגנה = dig, מסירה = set, סופט = soft block (touch).
Answer ONLY JSON: {{"label":"attack|block|serve|reception|dig|set|none",
"subtype":"spike|tip|one_hand|two_hands|",
"result":"kill|error|blocked|in_play|stuff|touch|tool|ace|pressure|in|out|net|perfect|good|poor|unknown",
"confidence":0-1,"why":"<15 words"}}"""

ROTATION = """One frame of the receiving team (blue, libero in white) just before the opponent's serve,
5-1 system. Positions: 1 right-back, 2 right-front, 3 middle-front, 4 left-front, 5 left-back, 6 middle-back.
Using the overlap rule and where the setter #{setter} hides, which position is the setter in?
Answer ONLY JSON: {{"setter_position":1-6,"confidence":0-1,"why":"<15 words"}}"""


def cmd_judge(a):
    import pandas as pd
    E = pd.read_csv(a.events, dtype={"number": str}).fillna("")
    T = pd.read_csv(a.tracks) if os.path.exists(a.tracks) else None
    PT = pd.read_csv(a.player_tracks, dtype={"number": str}) if os.path.exists(a.player_tracks) else None
    for i, r in E.iterrows():
        if a.only_unsure and r.get("conf", 1) >= 0.8:
            continue
        box = None
        if T is not None and PT is not None:
            tids = PT[PT.number == r.number].tid
            b = T[(T.tid.isin(tids)) & (T.frame == r.frame)]
            if len(b):
                box = b.iloc[0][["x1", "y1", "x2", "y2"]].values
        imgs = burst(a.video, r.t, box, n=a.n, span=a.span)
        j = ask(imgs, JUDGE.format(n=len(imgs), dt=a.span / max(1, a.n - 1), num=r.number, auto=r.auto))
        for k in ("label", "subtype", "result", "confidence", "why"):
            E.at[i, f"claude_{k}"] = j.get(k, "")
        if float(j.get("confidence", 0) or 0) >= a.accept:
            E.at[i, "label"] = j.get("label", r.label); E.at[i, "result"] = j.get("result", r.result)
            if j.get("subtype"):
                E.at[i, "subtype"] = j["subtype"]
        E.to_csv(a.events, index=False)
        print(i, r.t, r.auto, "->", j.get("label"), j.get("result"), j.get("confidence"), flush=True)


def cmd_report(a):
    """coach-style report written by Claude from the computed numbers (no images)."""
    import anthropic
    stats = json.load(open(a.stats)); analysis = json.load(open(a.analysis)) if os.path.exists(a.analysis) else {}
    prompt = ("You are a volleyball analyst. Write a short report in Hebrew for player #" + a.number +
              " (middle blocker, Ramat Aviv) and the team, from these numbers ONLY - do not invent any number. "
              "What worked, what didn't, where the opponent scored, 3 concrete things to train.\n" +
              json.dumps(dict(stats=stats, analysis=analysis), ensure_ascii=False))
    msg = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=1500,
                                                messages=[{"role": "user", "content": prompt}])
    open(a.out, "w", encoding="utf-8").write(msg.content[0].text); print("->", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("judge"); s.add_argument("video"); s.add_argument("--events", default="events.csv")
    s.add_argument("--tracks", default="tracks.csv"); s.add_argument("--player-tracks", default="player_tracks.csv")
    s.add_argument("--n", type=int, default=10); s.add_argument("--span", type=float, default=0.5)
    s.add_argument("--accept", type=float, default=0.75); s.add_argument("--only-unsure", action="store_true")
    s.set_defaults(f=cmd_judge)
    s = sp.add_parser("report"); s.add_argument("--stats", default="stats.json"); s.add_argument("--analysis", default="report/analysis.json")
    s.add_argument("--number", default="5"); s.add_argument("--out", default="coach_report.md"); s.set_defaults(f=cmd_report)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
