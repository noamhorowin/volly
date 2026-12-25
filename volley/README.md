# vstats — per-player volleyball stats from match video

Pick a team (by shirt colour) and a player (jersey number + look), get attack / block / reception stats from a single-camera match video.

## Pipeline
```
python vstats.py download <youtube-url> --out match.mp4
python vstats.py calibrate match.mp4            # click the court lines and the net on a page in the browser (once per video)
python vstats.py track match.mp4                # YOLO11-pose + ByteTrack + ball + jersey OCR
python vstats.py identify --video match.mp4             # every Ramat Aviv number (or --number 5)
python vstats.py points                         # count the score from the video (serve-side rule), no scoreboard needed
python vstats.py events match.mp4               # candidate attacks / blocks / receptions + clips
python vstats.py verify match.mp4               # optional: Claude vision labels (ANTHROPIC_API_KEY)
python vstats.py review                         # review.html; fix labels in events.csv
python vstats.py clips match.mp4 --number 5 --action attack --start 30:00 --end 55:00   # 5s before/after each, folder + index.html
python vstats.py clips match.mp4 -i              # interactive: asks player, action, time window
python vstats.py analyze                        # report/: rotations + sideout %, momentum, Netanya attack map, serve map, block timing
python vstats.py rotations                      # who stands where on each rally (needs lineup.json)
python vstats.py report                         # stats.json + stats_players.csv (per player + set scores)
```
Scoreboard is ignored completely: the score is counted from the video (the team that wins a rally serves next).

Player profile (shirt / shorts / shoe colours, number, height) is in `DEFAULT_PROFILE` or `--profile profile.json`.

## Far side of the net
- `track` runs a second detector/tracker on an enlarged crop of the far court (`far_roi` in calib.json, x2 by default),
  so far players are big enough for pose, colours and jersey OCR.
- `identify --reid` finds a player where the number is unreadable by appearance (shirt/shorts/shoe colours + deep features),
  with a gallery that grows from game to game.
- `rotation.py` + `lineup.json`: from who served each rally, every player's position 1-6 is known, so we know who is front row,
  and when a middle is off court (libero in). Events of players who are off court are dropped.
- `ball.py`: ball tracking by motion + trajectory (parabola) instead of a generic detector; touches = abrupt turns of the flight.

## Action types
attack (spike / tip = חור), block (two hands / one hand, timing vs their hitter), serve (ace / pressure / in / out / net),
reception, dig, set. Clips and filters accept Hebrew: הנחתה, חור, סרב, בלוק, יד אחת, קבלה, הגנה, מסירה.

## Status
Draft — not yet run on a real match. Thresholds (jump, net distance, colour ranges) will need tuning.

## Roadmap (fully local, no API)
- Volleyball-specific ball detector (fine-tuned YOLO / TrackNet-style)
- Re-ID model to keep the player's identity when the number isn't visible
- Pose-sequence action classifier trained on reviewed clips (replaces the Claude verify step)
- Second camera angle sync (opponent's upload) by audio/whistle alignment
