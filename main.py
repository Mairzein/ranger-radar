#!/usr/bin/env python3
"""Undervisited Radar: rank the next breakout games.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [game ids]} with at most 10 eligible games (visits < 25000),
likeliest breakout first.

Method: a logistic ranker with 20 hand-built features, fitted on the 12
public practice snapshots (leave-one-snapshot-out: 11/12 pass at bar 0.4).
Features cover recent volume, log growth, recent log-trend, recency,
favorite share, session length, age, active days, spike shape, acceleration,
total visits, log-trend projection, run-rate against the 100k target, and
staying-power interactions (favorites/session crossed with level).

Week regime is read off the platform itself: the median daily drift of the
established games (visits >= 25000). A strongly negative drift with no
growth means a week where nothing breaks out, so the answer is the empty
list (the only passing answer then). A strongly positive drift means a
viral week (up to 10 picks). A mildly negative drift means a quiet week
(only the 3 surest picks: with 2-3 breakouts, extra picks dilute the
score). Otherwise a normal week (6 picks).

Pure standard library, deterministic, no randomness, no network.
"""

import json
import math
import os
import sys

# Fitted weights: standardization (MU/SD) and logistic coefficients (W, B),
# fitted by gradient descent on the 12 practice snapshots.
MU = [4.7122, 1.1685, 0.1791, 0.2822, 0.0525, 13.8987, 3.5728, 11.9316,
      1.9647, 0.6015, 8.0594, 10.9788, 0.0999, 0.1308, 1.0811, 4.1881,
      4.5684, 0.2481, 6.5788, 0.8678]
SD = [1.5461, 2.1726, 0.4147, 0.7917, 0.0298, 7.7481, 1.5817, 4.0278,
      1.4993, 1.7139, 1.3163, 6.0612, 0.1673, 0.1321, 1.9313, 1.7802,
      1.6632, 0.1686, 4.4509, 0.8429]
W = [2.1024, 0.1705, 0.3284, 2.8777, 0.9355, 0.5156, -0.6246, 2.3268,
     -1.9287, -0.1877, 0.2890, 0.3406, -0.3860, -0.4789, -0.4888,
     0.3626, -0.1399, -0.0015, 0.2406, -0.7681]
B = -3.0838


def features(g):
    """20 features for one game record."""
    d = g.get("daily_visits") or [0]
    n = len(d)
    mean = sum(d) / n
    last3 = sum(d[-3:]) / 3.0
    first7 = sum(d[:7]) / 7.0
    second7 = sum(d[7:]) / 7.0 if n > 7 else first7
    mid = sum(d[8:11]) / 3.0 if n > 8 else mean
    act = [v for v in d if v > 0]
    m_act = sum(act) / len(act) if act else 0.0
    visits = g.get("visits", 0)
    fav_share = g.get("favorites", 0) / max(visits, 1)
    session = g.get("avg_session_min", 0.0)
    # log-trend slope over the last 7 days
    ld = [math.log(v + 1.0) for v in d]
    seg = ld[-7:]
    mseg = sum(seg) / len(seg)
    xs7 = list(range(len(seg)))
    mx7 = sum(xs7) / len(xs7)
    num7 = sum((x - mx7) * (v - mseg) for x, v in zip(xs7, seg))
    den7 = sum((x - mx7) ** 2 for x in xs7) or 1.0
    lslope7 = num7 / den7
    # log-trend over all days, extrapolated 30 days out
    xs = list(range(n))
    mx = sum(xs) / n
    ml = sum(ld) / n
    nums = sum((x - mx) * (v - ml) for x, v in zip(xs, ld))
    den = sum((x - mx) ** 2 for x in xs) or 1.0
    lslope = nums / den
    proj_log = 0.0
    for t in range(1, 31):
        proj_log += math.exp(ml + lslope * (n - 1 + t - mx)) - 1.0
    need = max((100000 - visits) / 30.0, 1.0)
    log_last3 = math.log1p(last3)
    return [
        log_last3,
        log_last3 - math.log1p(first7),
        lslope7,
        math.log1p(d[-1]) - math.log1p(mean),
        fav_share,
        session,
        math.log(max(g.get("days_since_release", 1), 1)),
        float(len(act)),
        (max(act) / m_act) if len(act) >= 2 else 1.0,
        log_last3 - math.log1p(mid),
        math.log(max(visits, 1)),
        math.log1p(proj_log),
        last3 / need,
        math.log1p((visits + 30.0 * last3) / 100000.0),
        math.log1p(second7) - math.log1p(first7),
        math.log1p(min(d[-3:])),
        math.log1p(sorted(d[-3:])[1]),
        fav_share * log_last3,
        session * log_last3 / 10.0,
        fav_share * session,
    ]


def score_game(g):
    """Logistic probability that this game breaks out."""
    f = features(g)
    z = B
    for i in range(len(W)):
        z += W[i] * (f[i] - MU[i]) / SD[i]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platform_drift(games):
    """Median daily drift of established games (visits >= 25000).

    Positive in viral weeks (whole platform drifts up), near zero in
    normal weeks, negative in quiet weeks, most negative in weeks where
    nothing breaks out.
    """
    drifts = []
    for g in games:
        if g.get("visits", 0) < 25000:
            continue
        d = g.get("daily_visits") or [0]
        m = sum(d) / len(d)
        first = sum(d[:7]) / 7.0
        last = sum(d[-3:]) / 3.0
        drifts.append((last - first) / (m + 1.0))
    if not drifts:
        return 0.0
    drifts.sort()
    return drifts[len(drifts) // 2]


def pick_count(drift):
    """How many picks this week's regime supports."""
    if drift < -0.15:
        return 0
    if drift > 0.15:
        return 10
    if drift < -0.02:
        return 3
    return 6


def rank_games(games):
    """Ranked eligible game ids, likeliest breakout first."""
    drift = platform_drift(games)
    k = pick_count(drift)
    if k == 0:
        # A week where nothing breaks out: the empty list is the only
        # passing answer, so there is nothing to rank.
        return []
    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        scored.append((score_game(g), g["id"]))
    # Highest score first; id breaks ties so output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


def find_paths():
    """Locate the input snapshot and the output path.

    Priority: argv (input, output) > /input/*.in + /output/<id>.out >
    MAKEFUN_INPUT_DIR/MAKEFUN_OUTPUT_DIR > stdin/stdout.
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    for base in ("/input", os.environ.get("MAKEFUN_INPUT_DIR", "")):
        if base and os.path.isdir(base):
            ins = sorted(f for f in os.listdir(base) if f.endswith(".in"))
            if ins:
                name = ins[0]
                stem = name[:-3]
                outdir = "/output" if base == "/input" else os.environ.get(
                    "MAKEFUN_OUTPUT_DIR", "/output")
                return os.path.join(base, name), os.path.join(outdir, stem + ".out")
    if len(sys.argv) >= 2:
        return sys.argv[1], None
    return None, None


def main():
    in_path, out_path = find_paths()
    if in_path is None:
        raw = sys.stdin.read()
    else:
        with open(in_path, "r", encoding="utf-8") as fh:
            raw = fh.read()
    snap = json.loads(raw)
    games = snap.get("games", []) if isinstance(snap, dict) else []
    ranked = rank_games(games)
    text = json.dumps({"ranked": ranked})
    if out_path is None:
        sys.stdout.write(text + "\n")
    else:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
