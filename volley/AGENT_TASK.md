# Task for the Claude agent on Noam's computer

Folder: C:\Users\noamh\PycharmProjects\volley (code: vstats.py, see README.md)

Goal: Noam plays #5 (middle blocker, blue shirt, black shorts, pink/purple shoes) for Ramat Aviv.
We lost 2-3 to Maccabi Netanya on 17/12/2026. Produce (1) Noam's personal stats and (2) why we lost.
The arena scoreboard is broken: ignore it completely, the score is counted from the video.

1. Setup: Python 3.11 venv in this folder; `pip install -r requirements.txt`; make sure ffmpeg is on PATH
   (winget install Gyan.FFmpeg if missing). Use the GPU if there is one (torch CUDA build).
2. Download: `python vstats.py download https://www.youtube.com/watch?v=OiEK91Gyp_Q --out match.mp4`
   (1080p is enough).
3. Calibrate: extract a frame from mid-set 1 (ffmpeg -ss 1500), look at it, and write calib.json yourself:
   net_top (2 points), net_floor_left, our_side_point (side where the BLUE team is in set 1),
   near_baseline_y, far_baseline_y. Camera is behind one end line, so the net is ~horizontal.
4. Run: track -> identify (all numbers) -> points -> events -> verify/review -> report.
   Tune thresholds on 2-3 minutes first (jump_thr, net_px, colour ranges), check identify_preview/ images
   to confirm #5 is really Noam, then run the full match.
5. Review every event of #5 yourself by looking at frames/clips and set label/result in events.csv:
   serve: ace / pressure (forced bad pass, no quick attack for them) / in / out / net
   block: stuff / touch (soft block) / error;  attack: kill / error / blocked / in_play
6. Output (in Hebrew):
   - Noam's stats: serves in/out/net/ace/pressure, in %, blocks, soft blocks, attacks, kill %, efficiency.
   - Score of each set (counted from video) and a per-player table (stats_players.csv).
   - Why we lost: where our points were lost (serve errors, blocked attacks, their kills), which rotations,
     where Netanya's attacks come from and where they land.
   - What to do better to beat Netanya 3-0 in the rematch (18/03 at home).
   Be honest about anything uncertain.
