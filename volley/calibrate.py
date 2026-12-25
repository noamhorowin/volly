"""calibrate.py - shows the program where the court is in the picture. Two minutes, once per camera position (usually once per match).

    python calibrate.py data/my_match.mp4 --out data/my_match/calib.json

Opens a page in your browser with a picture from the match and asks for clicks: the crossings of the court lines that can be seen
(four are enough, more is better), the net at both antennas, the shirts of three of our players and the side of the benches.
Then it draws the whole court over the picture, so that you see whether it fits before you save. auto.py opens this page by
itself when a match has no calibration yet. Nothing leaves the computer: the page is served by this program on 127.0.0.1.
"""
import argparse, http.server, json, os, sys, threading, webbrowser

import numpy as np

# court metres: u = 0 left .. 9 right for a player on the near side who looks at the net, v = 18 near end line .. 0 far end line
FLOOR = [("הפינה הקרובה, משמאל", "near left corner", 0, 18), ("הפינה הקרובה, מימין", "near right corner", 9, 18),
         ("קו 3 מטר הקרוב, בקו הצד השמאלי", "near attack line at the left side line", 0, 12), ("קו 3 מטר הקרוב, בקו הצד הימני", "near attack line at the right side line", 9, 12),
         ("קו האמצע (מתחת לרשת), בקו הצד השמאלי", "centre line at the left side line", 0, 9), ("קו האמצע (מתחת לרשת), בקו הצד הימני", "centre line at the right side line", 9, 9),
         ("קו 3 מטר הרחוק, בקו הצד השמאלי", "far attack line at the left side line", 0, 6), ("קו 3 מטר הרחוק, בקו הצד הימני", "far attack line at the right side line", 9, 6),
         ("הפינה הרחוקה, מימין", "far right corner", 9, 0), ("הפינה הרחוקה, משמאל", "far left corner", 0, 0)]
NET = [("הקצה העליון של הרשת, באנטנה השמאלית", "top of the net at the left antenna"), ("הקצה העליון של הרשת, באנטנה הימנית", "top of the net at the right antenna"),
       ("הקצה התחתון של הרשת, באנטנה הימנית", "bottom of the net at the right antenna"), ("הקצה התחתון של הרשת, באנטנה השמאלית", "bottom of the net at the left antenna")]
SHIRT = [(f"חולצה של שחקן שלנו, {n} מתוך 3 (אמצע הגב או החזה, לא על המספר)", f"shirt of one of our players, {n} of 3") for n in (1, 2, 3)]
LINES = [((0, 18), (9, 18)), ((9, 18), (9, 0)), ((9, 0), (0, 0)), ((0, 0), (0, 18)), ((0, 12), (9, 12)), ((0, 9), (9, 9)), ((0, 6), (9, 6))]


def solve(points, frame, bench):
    """points: {step number as text: [x, y] in the pixels of a 1920 wide picture}. Returns (calibration, worst error in pixels, step it belongs to)."""
    import cv2
    P = {int(k): v for k, v in points.items() if v}; f = [i for i in range(len(FLOOR)) if i in P]; n = len(FLOOR)
    px = np.float64([P[i] for i in f]); m = np.float64([FLOOR[i][2:] for i in f])
    if len(f) < 4 or np.linalg.matrix_rank(m - m.mean(0)) < 2 or any(n + i not in P for i in range(4)):
        raise ValueError("צריך לפחות 4 נקודות על קווי המגרש (לא כולן על אותו קו) ואת 4 הנקודות של הרשת")
    H, _ = cv2.findHomography(m, px, 0)
    if H is None:
        raise ValueError("הנקודות לא מתאימות למגרש, כדאי לבדוק אותן")
    at = lambda q: cv2.perspectiveTransform(np.float64([q]).reshape(1, -1, 2), H)[0]
    e = np.linalg.norm(at(m) - px, axis=1); corners = at([(0, 18), (9, 18), (9, 0), (0, 0)]); quad = [list(map(float, P[n + i])) for i in range(4)]; k = frame.shape[1] / 1920; hsv = []
    for i in range(3):
        if n + 4 + i in P:
            x, y = (int(v * k) for v in P[n + 4 + i]); r = max(2, int(5 * k)); c = frame[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            if c.size:
                hsv.append(np.median(cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3), 0))
    c = dict(court_corners=[[round(float(v), 1) for v in p] for p in corners], net_quad=[[round(v, 1) for v in p] for p in quad], bench=bench, frame_size=[1920, round(frame.shape[0] / k)],
             net_top=[quad[0], quad[1]], net_floor_left=[round(float(v), 1) for v in at([(0, 9)])[0]], near_baseline_y=round(float(corners[:2, 1].mean()), 1), far_baseline_y=round(float(corners[2:, 1].mean()), 1))
    if hsv:
        c["ours_hsv"] = shirt_range(np.array(hsv))
    x, y = min(quad[0][0], quad[1][0]) - 150, c["far_baseline_y"] - 250; c["far_roi"] = [round(max(0, x)), round(max(0, y)), round(abs(quad[1][0] - quad[0][0]) + 300), round(max(100, c["net_floor_left"][1] - max(0, y)))]      # vstats.py track
    return c, float(e.max()), f[int(e.argmax())], [at([a, b]).round(1).tolist() for a, b in LINES] + [[quad[i], quad[(i + 1) % 4]] for i in range(4)]


def shirt_range(hsv):
    """[hue from, hue to, least saturation, least brightness] around the clicked shirts; "from" is larger than "to" for reds, which lie on both ends of the scale."""
    a = np.angle(np.exp(1j * hsv[:, 0] * np.pi / 90).mean()); d = np.angle(np.exp(1j * (hsv[:, 0] * np.pi / 90 - a))) * 90 / np.pi; mid = a * 90 / np.pi
    return [int(round((mid + d.min() - 13) % 180)), int(round((mid + d.max() + 13) % 180)), int(max(60, .62 * hsv[:, 1].min())), int(max(30, .42 * hsv[:, 2].min()))]


PAGE = """<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8"><title>כיול המגרש</title><style>
body{font:17px/1.45 system-ui,Arial;margin:0;background:#12161c;color:#eef2f6}header{box-sizing:border-box;height:108px;overflow:hidden;padding:10px 18px;display:flex;gap:12px;align-items:center}
#ask{font-size:20px;line-height:1.3;font-weight:650;flex:1 1 0}#ask small{display:block;font-size:14px;font-weight:400;color:#9fb0c0}button{font:inherit;white-space:nowrap;padding:8px 16px;border:0;border-radius:8px;background:#2b3644;color:#fff;cursor:pointer}
button.go{background:#1f8f5f}button:disabled{opacity:.35;cursor:default}#w{position:relative;direction:ltr}#c{display:block;width:100%;cursor:crosshair}#z{position:absolute;width:210px;height:210px;border-radius:50%;border:2px solid #fff;pointer-events:none;display:none}
#msg{color:#ffd479;max-width:230px}#msg:empty{display:none}</style><header><div id="ask"></div><span id="msg"></span><button id="back">חזרה</button><button id="skip">לא רואים</button><button data-dt="-20">תמונה מוקדמת יותר</button><button data-dt="20">תמונה מאוחרת יותר</button><button id="save" class="go" hidden>שמירה</button></header>
<div id="w"><canvas id="c"></canvas><canvas id="z" width="210" height="210"></canvas></div><script>
const S=__STEPS__,nF=__NF__,W=1920;let t=__T__,i=0,P={},lines=null,bench=null,im=new Image(),c=document.getElementById('c'),g=c.getContext('2d'),z=document.getElementById('z'),q=z.getContext('2d'),$=n=>document.getElementById(n);
function load(){im.onload=()=>{c.width=W;c.height=Math.round(W*im.naturalHeight/im.naturalWidth);draw()};im.src='/frame?t='+t}
function dot(p,k){g.beginPath();g.arc(p[0],p[1],6,0,7);g.fillStyle=k<nF?'#ffd400':k<nF+4?'#35d0ff':'#ff6ad5';g.fill();g.lineWidth=2;g.strokeStyle='#000';g.stroke()}
function draw(){g.drawImage(im,0,0,c.width,c.height);if(lines)lines.forEach((l,k)=>{g.beginPath();g.moveTo(...l[0]);g.lineTo(...l[1]);g.lineWidth=3;g.strokeStyle=k<7?'#ffd400':'#35d0ff';g.stroke()});for(const k in P)if(P[k])dot(P[k],+k)}
function ask(){$('save').hidden=true;$('back').disabled=i==0;$('skip').hidden=!(i<nF||i>=nF+4&&i<S.length);
 if(i<S.length){lines=null;$('ask').innerHTML=(i+1)+' / '+(S.length+1)+' · '+S[i][0]+'<small>'+S[i][1]+(i<nF?' · הצד הקרוב = החצי של המגרש שקרוב למצלמה; שמאל וימין של שחקן בחצי הזה שמסתכל על הרשת':'')+'</small>';}
 else if(!bench){$('ask').innerHTML=(S.length+1)+' / '+(S.length+1)+' · באיזה צד של התמונה הספסלים?<small>on which side of the picture are the benches?</small> <button data-b="left">שמאל</button> <button data-b="right">ימין</button>';
  document.querySelectorAll('[data-b]').forEach(b=>b.onclick=()=>{bench=b.dataset.b;ask()})}
 else check();draw()}
async function post(u){const r=await fetch(u,{method:'POST',body:JSON.stringify({points:P,bench,t})});return r.json()}
async function check(){const r=await post('/check');if(r.error){$('ask').textContent=r.error;return}lines=r.lines;draw();
 $('ask').innerHTML='הקווים הצהובים יושבים על קווי המגרש, והתכולים על הרשת?<small>do the lines fit? largest error '+r.worst.toFixed(1)+' px</small>';$('msg').textContent=r.worst>8?'הנקודה הכי פחות מתאימה: '+S[r.step][0]:'';$('save').hidden=false}
c.onclick=e=>{if(i>=S.length)return;const b=c.getBoundingClientRect();P[i]=[(e.clientX-b.left)*W/b.width,(e.clientY-b.top)*W/b.width];i++;ask()};
c.onmousemove=e=>{const b=c.getBoundingClientRect(),x=(e.clientX-b.left)*W/b.width,y=(e.clientY-b.top)*W/b.width,k=im.naturalWidth/W,r=26;z.style.display=i<S.length?'block':'none';
 const L=e.clientX-b.left,T=e.clientY-b.top;z.style.left=(L>b.width-250?L-235:L+25)+'px';z.style.top=(T>250?T-235:T+25)+'px';q.imageSmoothingEnabled=false;q.fillStyle='#000';q.fillRect(0,0,210,210);q.drawImage(im,(x-r)*k,(y-r)*k,2*r*k,2*r*k,0,0,210,210);
 q.strokeStyle='#ff3b3b';q.beginPath();q.moveTo(105,75);q.lineTo(105,135);q.moveTo(75,105);q.lineTo(135,105);q.stroke()};
c.onmouseleave=()=>z.style.display='none';$('skip').onclick=()=>{P[i]=null;i++;ask()};$('back').onclick=()=>{$('msg').textContent='';if(bench&&i>=S.length){bench=null}else{i--;delete P[i]}ask()};
document.querySelectorAll('[data-dt]').forEach(b=>b.onclick=()=>{t=Math.max(0,t+ +b.dataset.dt);load()});
$('save').onclick=async()=>{const r=await post('/save');$('ask').textContent=r.error||'נשמר. אפשר לסגור את הלשונית ולחזור לחלון השחור.';$('msg').textContent='';document.querySelectorAll('button').forEach(b=>b.hidden=true)};
load();ask()</script></html>"""


def calibrate(video, out, at=None, open_page=True, port=0):
    """serves the page until the user saves; returns the calibration that was written to out."""
    import cv2
    cap = cv2.VideoCapture(video); length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1); lock = threading.Lock(); done = {}
    if length <= 0:
        sys.exit(f"cannot read {video}")

    def picture(t):
        with lock:
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * min(max(0., t), max(0., length - 1))); ok, f = cap.read()
        return f if ok else None

    class Page(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def answer(self, body, kind="application/json"):
            self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/frame"):
                f = picture(float(self.path.split("t=")[-1])); self.answer(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes() if f is not None else b"", "image/jpeg")
            elif self.path == "/":
                steps = [s[:2] for s in FLOOR + NET + SHIRT]
                self.answer(PAGE.replace("__STEPS__", json.dumps(steps, ensure_ascii=False)).replace("__NF__", str(len(FLOOR))).replace("__T__", str(round(at if at is not None else length / 3))).encode(), "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                c, worst, step, lines = solve(q["points"], picture(float(q["t"])), q["bench"])
            except ValueError as e:
                return self.answer(json.dumps(dict(error=str(e))).encode())
            if self.path == "/save":
                os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); json.dump(c, open(out, "w"), indent=1); done["calib"] = c
            self.answer(json.dumps(dict(worst=worst, step=step, lines=lines)).encode())
            if done:
                threading.Thread(target=server.shutdown).start()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Page); url = f"http://127.0.0.1:{server.server_port}/"
    print(f"calibration page: {url}   (if it did not open by itself, copy the address into your browser)", flush=True)
    if open_page:
        webbrowser.open(url)
    server.serve_forever(); server.server_close(); cap.release(); print("saved", out); return done["calib"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--out", default="calib.json"); ap.add_argument("--at", type=float, help="second of the video to show first (default: a third of the way)")
    ap.add_argument("--no-open", action="store_true", help="only print the address"); ap.add_argument("--port", type=int, default=0); a = ap.parse_args()
    calibrate(a.video, a.out, a.at, not a.no_open, a.port)
