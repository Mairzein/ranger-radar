#!/usr/bin/env python3
"""Undervisited Radar -- RANGER.CO Divisi Code, Entry 1 PROBE.

Reads one snapshot from /input/<id>.in, writes a ranked list of at most 10
eligible game ids (visits < 25,000) predicted to pass 100,000 visits within
30 days to /output/<id>.out as {"ranked": [...]}.

Model (baseline ranker, fitted on the 12 public practice snapshots):
a logistic score over 12 features per game. What the kit's "How the
snapshots are made" says drives the features: games differ in growth rate
and duration; one-day spikes fade within days, so daily counts are
winsorised at 4x the game's median nonzero day before any level or slope
is taken; staying power shows in favorites share and session length;
new launches carry only a few days of history (few nonzero days), which
the fit weighs heavily. The week's kind is read from the platform itself:
the median relative slope of the established games (visits >= 25,000)
separates viral (+0.026) / normal (~0) / quiet (-0.01) / empty (-0.023)
weeks in the practice data, and sets the list length (10 / 6 / 3 / 0).
An empty week is answered with an empty list: any pick scores 0 there.

No hardcoded answers, no randomness, no network, no time dependence:
the same input bytes always produce the same output bytes.
Python 3.13, standard library only. Run: python3 main.py
(optionally: python3 main.py <input_dir> <output_dir>).
Built by RANGER.CO (Divisi Code).
"""

import json
import math
import os
import sys
from statistics import median

# Logistic weights fitted on the 12 public practice snapshots
# (2,325 eligible games, 68 breakouts). Leave-one-snapshot-out CV:
# 11 of 12 practice cases pass at bar 0.4 (88/96 points); end-to-end
# run of this file over all 13 public examples passes 12 of 13
# (92/100 points: ex1 1.0000, p01 0.2961 the only miss).
# Feature order: logL, logV, rel7, rel14, logr, traj, favr, sess,
# logage, spike, nz, cons. Last weight is the intercept.
W = [1.639489, 0.315408, 1.22114, 1.583109, 0.121658, -0.254839,
     0.423459, 0.275716, -0.209823, -0.901704, 2.231743, 0.432552]
MU = [4.649591, 8.060291, 0.085919, 0.076294, 0.06406, 0.083211,
      0.052467, 13.89871, 3.651685, 2.929106, 11.931613, 0.482089]
SD = [1.478157, 1.31499, 0.208177, 0.131363, 0.133499, 0.118144,
      0.029847, 7.748136, 1.480906, 4.701256, 4.02776, 0.274954]
BIAS = -5.691333

# Median relative slope of established games -> (kind, list length).
# Practice medians: viral +0.026, normal ~0.000, quiet -0.010, empty -0.023.
VIRAL_AT = 0.014
NORMAL_AT = -0.001
QUIET_AT = -0.018


def lin_slope(ys):
    """Least-squares slope of ys against 0..n-1; 0.0 for fewer than 2 points."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in enumerate(ys)) / den


def rel_slope(game):
    """Relative daily slope of a game's daily visits (slope / mean)."""
    d = game["daily_visits"]
    if not d:
        return 0.0
    m = sum(d) / len(d)
    if m <= 0:
        return 0.0
    return lin_slope(d) / m


def features(g):
    """The 12 fitted features for one game, in W order."""
    d = list(g["daily_visits"])
    visits = g["visits"]
    # Winsorise one-day spikes: cap each day at 4x the median nonzero day.
    nz_days = [x for x in d if x > 0]
    base = median(nz_days) if nz_days else 0.0
    cap = 4.0 * base if base > 0 else 0.0
    dc = [min(x, cap) for x in d] if cap > 0 else list(d)
    # Recent level: mean of the last 3 cleaned days.
    last3 = dc[-3:]
    level = sum(last3) / len(last3) if last3 else 0.0
    last7 = dc[-7:]
    m7 = sum(last7) / len(last7) if last7 else 0.0
    m14 = sum(dc) / len(dc) if dc else 0.0
    rel7 = lin_slope(last7) / m7 if m7 > 0 else 0.0
    rel14 = lin_slope(dc) / m14 if m14 > 0 else 0.0
    # Log-slope over the last 7 cleaned days (growth rate, capped).
    ys = [math.log(x + 1.0) for x in last7]
    logr = lin_slope(ys)
    logr = max(-0.1, min(0.3, logr))
    # Trajectory: recent level vs the daily rate the game still needs.
    need = (100000 - visits) / 30.0
    traj = level / need if need > 0 else 0.0
    favr = g["favorites"] / visits if visits > 0 else 0.0
    sess = g["avg_session_min"]
    logage = math.log1p(g["days_since_release"])
    med = median(d) if d else 0.0
    spike = (max(d) / med) if med > 0 else 0.0
    spike = min(spike, 20.0)
    nz = len(nz_days)
    # Consistency: share of the last 7 days above the 14-day mean.
    cons = (sum(1 for x in last7 if x > m14) / len(last7)) if last7 else 0.0
    return [math.log1p(level), math.log1p(visits), rel7, rel14, logr, traj,
            favr, sess, logage, spike, nz, cons]


def score(g):
    """Logistic score (logit) of a game breaking out."""
    f = features(g)
    return sum(w * (x - mu) / sd for w, x, mu, sd in zip(W, f, MU, SD)) + BIAS


def week_list_length(games):
    """List length from the week's kind, read off established games."""
    est = [g for g in games if g["visits"] >= 25000]
    if not est:
        return 6
    med = median([rel_slope(g) for g in est])
    if med >= VIRAL_AT:
        return 10
    if med >= NORMAL_AT:
        return 6
    if med >= QUIET_AT:
        return 3
    return 0


def rank_snapshot(snap):
    games = snap["games"]
    k = week_list_length(games)
    if k == 0:
        return []
    elig = [g for g in games if g["visits"] < 25000]
    scored = sorted(((score(g), g["id"]) for g in elig),
                    key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    case_ids = sorted(f[:-3] for f in os.listdir(in_dir)
                      if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for cid in case_ids:
        with open(os.path.join(in_dir, cid + ".in"), "r",
                  encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank_snapshot(snap)
        with open(os.path.join(out_dir, cid + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main(sys.argv)
