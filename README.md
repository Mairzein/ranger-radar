# Undervisited Radar — Rank the Next Roblox Breakout

Built by RANGER.CO (Divisi Code). Entry 1 PROBE for the $500 make.fun
bounty "Undervisited Radar" (closes 7 Dec 03:00 WIB).

## What it does

Reads one snapshot from `/input/<id>.in` and writes a ranked list of at
most 10 eligible game ids (visits < 25,000) predicted to pass 100,000
visits within 30 days to `/output/<id>.out` as `{"ranked": [...]}`.

## Run

```sh
python3 main.py            # uses /input and /output (the grader's mounts)
python3 main.py <in> <out> # local run with your own directories
```

Python 3.13, standard library only. Deterministic: the same input bytes
always produce the same output bytes. Runs in ~0.01 s per case
(2 s cap per case).

## Model (E1 baseline ranker)

A logistic score over 12 features per game, fitted on the kit's 12 public
practice snapshots (2,325 eligible games, 68 breakouts):

- **Level**: mean of the last 3 daily visits, winsorised at 4x the game's
  median nonzero day, so a one-day spike that fades within days cannot
  inflate it.
- **Growth**: linear and log slopes over the last 7 / 14 days, trajectory
  (recent level vs the daily rate still needed to reach 100k), and
  consistency (share of recent days above the 14-day mean).
- **Staying power**: favorites/visits ratio and average session length —
  the kit's own signal for whether growth lasts.
- **Age / history**: log age and number of nonzero days (new launches
  with 2–3 days of history are mostly noise).

The week's kind is read from the platform itself: the median relative
slope of the established games (visits ≥ 25,000) separates viral /
normal / quiet / empty weeks, and sets the list length to 10 / 6 / 3 / 0.
An empty week is answered with an empty list, since any pick scores 0
there. Wrong picks are punished by the DCG score, so short lists are
used when few breakouts are expected.

## Local validation (kit checker, bar 0.4)

12 of 13 public examples pass — 92/100 dev points: ex1 1.0000,
p02–p09 0.47–0.80, p10–p12 (empty weeks) 1.0000. Only p01 misses
(0.2961). Leave-one-snapshot-out cross-validation: 11 of 12 practice
cases pass (88/96). E1 is a calibration probe; E2 will be the trained
model built from the round-1 reading.
