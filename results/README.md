# Results

Copied from `runs/` (git-ignored) on rcs-gpu2 so they can be pulled elsewhere.

- `vs-sim.txt`: match results against Quackle championship (`quackle-sim`), Macondo and MAGPIE, one line per run
  (win rate with 95% interval, point margin, games). `evidence.txt` and `confirm-fresh.txt`: the headline evidence runs.
  The other `*-quackle.txt` files are per-run checkpoint evaluations against Quackle's static player.
- `studies/midgame*.out`: mid-game disagreement / style study (td4 and warm start vs championship Quackle, 1,000 positions,
  `scripts/midgame_diagnose.py`); the `.jsonl` files hold the per-position records.
- `scripts/`: the exact shell commands used for every run (seeds, settings).
- `report.html`: the write-up (also at the claude.ai artifact link).

Checkpoints are not included (size); they stay on rcs-gpu2 under `runs/<run>/checkpoints/`.
