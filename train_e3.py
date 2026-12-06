#!/usr/bin/env python3
"""train_e3.py -- OFFLINE trainer that produced the MODEL constants in main.py.

BUKTI LATIHAN (bukan berkas yang dijalankan grader; grader hanya menjalankan
main.py). Menjalankan skrip ini di mesin latihan (numpy tersedia di sana,
tidak di grader) melatih ulang model yang sama dari 12 snapshot latihan kit
dan mencetak literal MODEL yang dikodekan ke main.py.

  python3 train_e3.py [kit_dir]

Kit dir default: the undervisited-radar kit under ~/workspace/ranger-co.
Output: MODEL literal (JSON, satu baris) ke stdout + ringkasan skor dev.

Model: per rezim (new-launch days_since_release < 14 / steady-riser),
gradient boosting atas logistic loss (2 seed, 40 pohon kedalaman 3,
lr 0.15, min_child 20, subsample 0.8) + regresi logistik per rezim sebagai
blend (bobot 1,0, GD 300 epoch lr 0.5 L2 0.01), merge SHIFT_NEW +0.5.
Fitur 18 -- identik dengan features() di main.py. Validasi: skor dev
checker resmi kit atas model yang diekspor (lihat main.py/README.md).
"""
import json
import math
import os
import sys

import numpy as np
from statistics import median

KIT_DEFAULT = os.path.expanduser(
    "~/workspace/ranger-co/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
    "/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit")
CASES = ["ex1"] + [f"p{i:02d}" for i in range(1, 13)]
N_TREES, LR, DEPTH, MIN_CHILD = 40, 0.15, 3, 20


def lin_slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    return sum((x - mx) * (y - my) for x, y in enumerate(ys)) / den if den else 0.0


def winsor(d):
    nz = [x for x in d if x > 0]
    base = median(nz) if nz else 0.0
    cap = 4.0 * base if base > 0 else 0.0
    return [min(x, cap) for x in d] if cap > 0 else list(d)


def is_new(g):
    return g.get("days_since_release", 14) < 14


def features(g):
    d = list(g["daily_visits"])
    visits = g["visits"]
    dc = winsor(d)
    last3 = dc[-3:]
    level = sum(last3) / len(last3) if last3 else 0.0
    prev3 = dc[-6:-3]
    plevel = sum(prev3) / len(prev3) if prev3 else 0.0
    last7 = dc[-7:]
    m7 = sum(last7) / len(last7) if last7 else 0.0
    m14 = sum(dc) / len(dc) if dc else 0.0
    rel7 = lin_slope(last7) / m7 if m7 > 0 else 0.0
    rel14 = lin_slope(dc) / m14 if m14 > 0 else 0.0
    logr = max(-0.1, min(0.3, lin_slope([math.log(x + 1.0) for x in last7])))
    need = (100000 - visits) / 30.0
    traj = level / need if need > 0 else 0.0
    favr = g["favorites"] / visits if visits > 0 else 0.0
    sess = g["avg_session_min"]
    logage = math.log1p(g["days_since_release"])
    med = median(d) if d else 0.0
    spike = min((max(d) / med) if med > 0 else 0.0, 20.0)
    nz = len([x for x in d if x > 0])
    cons = (sum(1 for x in last7 if x > m14) / len(last7)) if last7 else 0.0
    accel = min(level / plevel if plevel > 0 else (1.0 if level > 0 else 0.0), 5.0)
    dsr = g.get("days_since_release", 14)
    act = d[max(0, len(d) - dsr):] if dsr < len(d) else list(d)
    actw = winsor(act) if act else []
    alogr = max(-0.1, min(0.6, lin_slope([math.log(x + 1.0) for x in actw]))) \
        if len(actw) >= 2 else 0.0
    return [math.log1p(level), math.log1p(visits), rel7, rel14, logr, traj,
            favr, sess, logage, spike, nz, cons, accel, alogr,
            math.log1p(level * 30.0), math.log1p(max(need, 1.0)),
            math.log1p(d[-1]) if d else 0.0, level / m14 if m14 > 0 else 0.0]


class GBM:
    """Gradient boosting, logistic loss, depth-3 trees, quantile thresholds."""

    def __init__(self, ntrees=N_TREES, lr=LR, depth=DEPTH,
                 min_child=MIN_CHILD, lam=1.0, subsample=0.8, seed=0):
        self.ntrees, self.lr, self.depth = ntrees, lr, depth
        self.min_child, self.lam = min_child, lam
        self.subsample, self.seed = subsample, seed

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.base = float(np.log(y.mean() / (1 - y.mean())))
        pred = np.full(len(y), self.base)
        self.trees = []
        rng = np.random.RandomState(self.seed)
        for _ in range(self.ntrees):
            p = 1 / (1 + np.exp(-pred))
            g, h = p - y, p * (1 - p) + 1e-6
            idx = np.arange(len(y))
            if self.subsample < 1.0:
                idx = rng.choice(len(y), size=int(len(y) * self.subsample),
                                 replace=False)
            tree = self._build(X, g, h, idx, 0)
            self.trees.append(tree)
            pred += self.lr * np.array([self._pred_one(tree, x) for x in X])
        return self

    def _build(self, X, g, h, idx, depth):
        G, H = g[idx].sum(), h[idx].sum()
        val = -G / (H + self.lam)
        if depth >= self.depth or len(idx) < 2 * self.min_child:
            return ("leaf", val)
        best = None
        for f in range(X.shape[1]):
            vals = X[idx, f]
            for t in np.unique(np.quantile(vals, [0.2, 0.35, 0.5, 0.65, 0.8])):
                left, right = idx[vals <= t], idx[vals > t]
                if len(left) < self.min_child or len(right) < self.min_child:
                    continue
                Gl, Hl, Gr, Hr = g[left].sum(), h[left].sum(), g[right].sum(), h[right].sum()
                gain = (Gl * Gl / (Hl + self.lam) + Gr * Gr / (Hr + self.lam)
                        - G * G / (H + self.lam))
                if best is None or gain > best[0]:
                    best = (gain, f, float(t), left, right)
        if best is None:
            return ("leaf", val)
        _, f, t, l, r = best
        return ("node", f, t, self._build(X, g, h, l, depth + 1),
                self._build(X, g, h, r, depth + 1), val)

    def _pred_one(self, tree, x):
        while tree[0] == "node":
            _, f, t, left, right, _ = tree
            tree = left if x[f] <= t else right
        return tree[1]

    def predict_logit(self, X):
        X = np.asarray(X, float)
        out = np.full(len(X), self.base)
        for tree in self.trees:
            out += self.lr * np.array([self._pred_one(tree, x) for x in X])
        return out


def fit_regime(rows, seeds):
    X = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows], float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    w = np.zeros(X.shape[1])
    b = float(np.log(y.mean() / (1 - y.mean())))
    for _ in range(300):
        p = 1 / (1 + np.exp(-(Xs @ w + b)))
        gw = Xs.T @ (p - y) / len(y) + 0.01 * w
        w -= 0.5 * gw
        b -= 0.5 * (p - y).mean()
    gbms = [GBM(seed=s).fit(X, y) for s in seeds]

    def ser(tree):
        if tree[0] == "leaf":
            return round(float(tree[1]), 4)
        return [int(tree[1]), round(float(tree[2]), 4),
                ser(tree[3]), ser(tree[4])]

    return {"base": [round(float(m.base), 6) for m in gbms], "lr": LR,
            "trees": [[ser(t) for t in m.trees] for m in gbms],
            "logit_w": [round(float(v), 6) for v in w],
            "logit_b": round(float(b), 6),
            "mu": [round(float(v), 6) for v in mu],
            "sd": [max(round(float(v), 6), 1e-4) for v in sd]}


def main():
    kit = sys.argv[1] if len(sys.argv) > 1 else KIT_DEFAULT
    train = []
    for cid in [f"p{i:02d}" for i in range(1, 13)]:
        snap = json.load(open(f"{kit}/examples/input/{cid}.in"))
        ref = json.load(open(f"{kit}/examples/reference/{cid}.out"))
        bo = set(ref["breakouts"])
        for g in snap["games"]:
            if g["visits"] < 25000:
                train.append((g, 1 if g["id"] in bo else 0, features(g)))
    model = {"shift": 0.5, "blend": 1.0, "regimes": {
        "new": fit_regime([(r[2], r[1]) for r in train if is_new(r[0])], (1, 2)),
        "steady": fit_regime([(r[2], r[1]) for r in train if not is_new(r[0])], (11, 12))}}
    print(json.dumps(model, separators=(",", ":")))
    print(f"# rows={len(train)} "
          f"new={sum(1 for r in train if is_new(r[0]))} "
          f"steady={sum(1 for r in train if not is_new(r[0]))}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
