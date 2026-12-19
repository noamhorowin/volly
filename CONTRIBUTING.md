# Contributing to VOLLY

Thanks for helping. The most valuable contributions right now are:

1. **Labelled match video.** A match you filmed, plus a reviewed `events.csv` (see `review`). This is
   real ground truth for testing, and the project needs more of it.
2. **A better ball tracker** that writes `ball.csv` (see [docs/FILE_FORMATS.md](docs/FILE_FORMATS.md)).
3. **A better action model** that replaces the rules in `events` and is evaluated on held-out matches.
4. **Speed:** model export, batching, a smaller far-side pass.
5. **Docs and translations.** The tool already accepts Hebrew action names; more languages are welcome.

The open problems are explained in [docs/ARCHITECTURE.md#known-weak-points](docs/ARCHITECTURE.md#known-weak-points).

## Getting set up
```bash
git clone https://github.com/noamhorowin/volly.git
cd volly/volley
python -m venv .venv && .venv\Scripts\activate      # or: source .venv/bin/activate
pip install -r requirements.txt
python vstats.py --help
```
To try it without a full match, run `track` on a minute of any volleyball video with
`--start 60 --end 120 --stride 5`.

## Branches and pull requests
- `dev` is the working branch. Branch from it: `feature/<short-name>` or `fix/<short-name>`.
- Keep each pull request to one change, and say in the description:
  - **what** changed and **why**,
  - **how you tested it**, with numbers on a held-out match if it affects accuracy (see [docs/EVALUATION.md](docs/EVALUATION.md)),
  - whether any file format changed. If it did, update `docs/FILE_FORMATS.md` in the same PR.
- Don't commit videos, model weights, `.venv/`, generated CSVs or API keys. `.gitignore` already excludes them.

## Code style
- Python 3.10+, standard library plus the packages in `requirements.txt`. Ask in an issue before adding a heavy dependency.
- One stage = one `cmd_<name>(a)` function in `vstats.py` plus its `argparse` subparser. Put new algorithms in their own
  module (as with `ball.py` and `formation.py`) and keep `vstats.py` as the glue.
- Every threshold is a command-line option with a sensible default and a one-line `help=`.
- Comments explain *why* (the volleyball or vision reason), not what the line does.
- New outputs are files with documented columns, never only printouts.

## Reporting a bug
Open an issue with the command you ran, the full error, your OS and Python version, and (if you can) a link
to the video and the timestamp.

## Privacy
Match videos show real people. Share only videos that are already public or that you have the right to share,
and don't commit personal data about players beyond jersey numbers.

## License
The repository has no license file yet. The owner needs to choose one (for example MIT or Apache-2.0)
before outside contributions can be merged under clear terms.
