# VOLLY — volleyball stats from one match video

VOLLY turns a single-camera volleyball match video (for example a club's YouTube upload) into
**per-player statistics, rotation analysis and short clips of every action** — attacks, blocks,
serves, receptions, digs and sets — for a team you choose by shirt colour and a player you
choose by jersey number.

It was built for amateur and league teams that film from the stands or behind the end line, where the hall
scoreboard is often missing or broken. VOLLY counts the score itself from the video.

```
video ──► calibrate ──► track ──► identify ──► points ──► events ──► review ──► report / clips / analyze
          (court)      (people,   (who is #5)  (score    (attacks,   (fix        (stats, HTML clip pages,
                        pose,                  from the   blocks,     labels)     momentum, attack maps,
                        ball)                  serves)    serves…)                rotations)
```

| | |
|---|---|
| **Status** | Working prototype. Runs end-to-end on CPU; accuracy of automatic action labels is still being measured (see [docs/EVALUATION.md](docs/EVALUATION.md)). Treat numbers as candidates and confirm them with the review page. |
| **Language** | Python 3.10+ |
| **Runs on** | Windows, Linux, macOS. A GPU helps a lot but is not required. |
| **License** | Not chosen yet. Until the owner adds a `LICENSE` file, all rights are reserved. |

## Repository layout

```
volley/            the local pipeline (no cloud services needed)
  auto.py            one command from a video to the statistics of the whole team (runs the auto_*.py steps)
  season.py          all the matches of matches.json, one after the other (all_matches.bat: one double click)
  calibrate.py       browser page on which the court is clicked, once per match; view.py makes any camera position work
  official.py        reads the official set scores (iva.org.il) to check and correct a run
  numbers_net.py     shirt-number reader (weights/numbers.pt); looks.py learns shoes and build during the match
  vstats.py          command-line tool: every stage is a subcommand
  ball.py            classic ball tracker (motion + trajectory fitting)
  rotation.py        5-1 rotation bookkeeping (who is in which position each rally)
  formation.py       infers the rotation from the serve-receive formation
  tools/             helper scripts (whole-video motion scan, rally contact sheets)
  eval/              accuracy tests on public labelled datasets
  calib.json         example court calibration (17/12/2026 Ramat Aviv – Maccabi Netanya)
  lineup.example.json
volley_cloud/      optional: heavy judgement sent to the Claude API, model training
docs/              user guide, architecture, file formats, evaluation
CONTRIBUTING.md    how to set up, code style, how to submit changes
```

## Quick start: one command

```bash
cd volley
python auto.py --url "https://www.youtube.com/watch?v=..." --data data/my_match --roster auto     # from YouTube
python auto.py --video data/match.mp4 --data data/my_match --roster auto                         # from a file
```

or, on Windows, drag the video onto `analyze_match.bat`. A page opens once and asks you to click the court lines; everything after that runs alone. The result is a Hebrew report of every player of your team (`stats_auto.html`):
attacks, decoys, blocks and serves, with time, score and who won the rally. How it works:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#statistics-without-a-person-autopy); how often it is right: [docs/EVALUATION.md](docs/EVALUATION.md).

Several matches? List them in `volley/matches.json` and double-click `all_matches.bat` (or run `python season.py`): it downloads them all, analyses them
one after the other and goes on where it stopped when you start it again.

## Quick start: step by step, with a review

```bash
cd volley
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python vstats.py download "https://www.youtube.com/watch?v=..." --out data/match.mp4
python vstats.py calibrate data/match.mp4            # click the court lines once per video
python vstats.py track data/match.mp4 --stride 5     # CPU: every 5th frame
python vstats.py identify --video data/match.mp4     # find every player of your team
python vstats.py points                              # score, sets, who served each rally
python vstats.py events data/match.mp4 --number 5    # candidate actions for player #5
python vstats.py review                              # review.html: confirm / fix labels
python vstats.py report                              # stats.json + stats_players.csv
python vstats.py clips data/match.mp4 --number 5 --action block   # 5 s before/after each block
```

Full instructions for every command, with all options: **[docs/USAGE.md](docs/USAGE.md)**.

## Documentation

- [docs/USAGE.md](docs/USAGE.md): install, every command and its options, typical workflows, troubleshooting
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how each stage works and why, the algorithms, and the known weak points
- [docs/FILE_FORMATS.md](docs/FILE_FORMATS.md): the interfaces between stages (every CSV/JSON file and its columns)
- [docs/EVALUATION.md](docs/EVALUATION.md): how accuracy is measured, current numbers, how to add a test
- [CONTRIBUTING.md](CONTRIBUTING.md): how to help

## Contributing

Contributions are welcome, especially labelled match videos, better ball tracking, and better action
recognition. Start with [CONTRIBUTING.md](CONTRIBUTING.md); the open problems are listed in
[docs/ARCHITECTURE.md#known-weak-points](docs/ARCHITECTURE.md#known-weak-points).
