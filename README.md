# Undervisited Radar: Rank the Next Roblox Breakout

An offline program that reads one JSON snapshot of Roblox games and
writes a ranked shortlist of the eligible games (total visits < 25,000)
most likely to pass 100,000 visits within the following 30 days.

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, deadline 2026-12-06T20:00:00Z).

## Usage

The grader runs the program once per test case, with only that case's
input mounted:

```
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
```

Local runs:

```
python3 main.py examples/p01.in /tmp/p01.out
python3 main.py < snapshot.json        # stdin -> stdout (dev only)
```

The answer is JSON: `{"ranked": ["g123", "g45", ...]}` — at most 10 ids,
most likely breakout first; `[]` when the week looks like one where
nothing breaks out.

## How it works

A logistic regression (39 features, fitted on the 12 public practice
snapshots in the competition kit) scores every eligible game; a
platform-drift gate abstains on no-breakout weeks, and the output length
is chosen to maximise the expected DCG score for the estimated number of
breakouts that week. See `MODEL.md` for the features, the calibration,
and the honest limits (leave-one-week-out: mean score 0.690, P@5 0.489,
12/12 practice weeks pass the 0.4 bar).

## Files

- `main.py` — the entry (Python 3.13, standard library only)
- `MODEL.md` — model, features, validation
- `LICENSE` — MIT

## License

MIT — see `LICENSE`.
