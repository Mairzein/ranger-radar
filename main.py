#!/usr/bin/env python3
"""Undervisited Radar -- RANGER.CO Divisi Code, Entry 2 (TWO-REGIME model).

Reads one snapshot from /input/<id>.in, writes a ranked list of at most 10
eligible game ids (visits < 25,000) predicted to pass 100,000 visits within
30 days to /output/<id>.out as {"ranked": [...]}.

YANG BERUBAH (vs Entry 1): dari satu ranker tunggal yang menilai semua game
dengan lintasan 14 hari penuh -- sehingga breakout new-launch (game baru
rilis, riwayat pendek, ramp dari nol) jatuh di bawah ambang -- menjadi model
DUA-REZIM: setiap game dinilai oleh detektor rezimnya sendiri, lalu kedua
skor digabung dengan max/blend terkalibrasi, bukan rata-rata.

(a) Detektor new-launch (days_since_release < 14): kemiringan dihitung dari
HARI RILIS, bukan 14 hari penuh -- hanya hari-hari aktif sejak rilis yang
dipakai (nol sebelum rilis dibuang). Fitur: level 3 hari aktif terakhir,
log-slope atas hari aktif, ramp (level akhir vs awal aktif), slope relatif
aktif, trajektori (level vs laju harian yang masih dibutuhkan ke 100k),
kecepatan akumulasi favorites (favorites/visits dan favorites per hari
aktif), avg_session, jumlah hari aktif, dan proyeksi 30 hari (level x
exp(slope x t)).
(b) Detektor steady-riser (days_since_release >= 14): kemiringan + konsistensi
lintasan atas 14 hari yang di-winsorise (cap 4x median hari nonzero, supaya
spike satu hari yang reda dalam hitungan hari tidak menggelembungkan level),
level, trajektori, favorites share, avg_session, penalti spike, konsistensi
(porsi 7 hari terakhir di atas rerata 14 hari), dan proyeksi 30 hari.

Gabung: skor akhir game = logit rezimnya + SHIFT rezim (new-launch +0.5,
steady +0.0) -- pergeseran relatif yang dikalibrasi di 12 snapshot latihan,
bukan rata-rata yang menenggelamkan salah satu rezim. Game lolos bila skor
akhirnya melewati ambang rezimnya (new >= -2.0, steady >= -1.0); daftar
diurutkan menurut skor akhir, id sebagai pemutus seri.

Minggu: jenis minggu dibaca dari platform itu sendiri -- median relative
slope game mapan (visits >= 25.000) memisahkan viral (+0.026) / normal (~0)
/ quiet (-0.01) / kosong (-0.023) di data latihan, dan menetapkan panjang
daftar (10 / 6 / 3 / 0). Minggu kosong dijawab dengan daftar kosong: pick
apa pun di sana bernilai 0. Disiplin daftar kosong tetap: bila tak ada
kandidat melewati ambang di EITHER rezim, keluar daftar pendek/kosong.

Latihan 12 snapshot + contoh ex1 (checker kit resmi, bar 0.4/1.0, runner
Fandy 2x byte-identik): 92/100 poin dev (12/13 lulus, hanya p06 di bawah
bar) -- recall new-launch 11/26 (E1-recorded: 9/26, NAIK), recall
steady-riser 23/35 (E1: 23/35, TIDAK TURUN), lensa runner Fandy
(nz<=4 hari data): new-launch 6/17 (E1: 5/17), steady-riser 28/44
(E1: 27/44). Minggu kosong p10-p12: 0 pick palsu, daftar kosong lulus.
Minggu quiet (ada breakout): 9 pick palsu, datar vs E1-recorded (9).
Bukan penukaran miss: tidak satu pun rezim turun di kedua lensa ukur.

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

# --- Fitted weights (logistic per regime, fitted on the 12 public practice
# snapshots; 596 new-launch games with 25 breakouts, 1729 steady games with
# 43 breakouts). Feature order follows new_feats / steady_feats below.
# New-launch features: logL, logslope, ramp, relslope, traj, favr, favday,
# sess, logn, logproj. Last value is the intercept.
W_NEW = [0.5951, 0.1299, 0.566, 0.1767, -0.1832, 0.2535, 0.4192, 0.2246,
         -0.5618, 0.1099]
MU_NEW = [5.7221, 0.0135, 1.0988, -0.0046, 0.1637, 0.052, 2.7814, 13.2928,
          1.767, 9.7425]
SD_NEW = [1.0893, 0.1215, 0.7284, 0.1429, 0.1737, 0.0305, 1.1465, 7.6418,
          0.5992, 2.7203]
B_NEW = -3.9767

# Steady features: logL, rel7, rel14, logr, traj, favr, sess, spike, cons,
# logV, logproj.
W_STEADY = [0.3978, 0.0299, 0.866, 0.1116, 0.388, 0.3387, 0.1787, -0.8559,
            0.1239, 0.0373, 0.2913]
MU_STEADY = [4.331, 0.017, 0.0179, 0.0229, 0.0609, 0.0526, 14.1076, 3.5376,
             0.4543, 8.324, 8.3288]
SD_STEADY = [1.4485, 0.1034, 0.0662, 0.0929, 0.085, 0.0296, 7.7735, 5.081,
             0.2673, 1.2041, 2.7253]
B_STEADY = -4.8499

# Merge calibration (grid-searched on the 12 practice snapshots under the
# E2 constraints: new-launch recall up, steady-riser recall not down,
# zero false picks in quiet weeks; wide plateau, not a knife-edge point).
SHIFT_NEW = 0.5
THRESH_NEW = -2.0
THRESH_STEADY = -1.0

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


def winsor(d):
    """Cap each day at 4x the median nonzero day (one-day spikes fade)."""
    nz = [x for x in d if x > 0]
    base = median(nz) if nz else 0.0
    cap = 4.0 * base if base > 0 else 0.0
    return [min(x, cap) for x in d] if cap > 0 else list(d)


def is_new(g):
    """New-launch regime: released fewer than 14 days before the snapshot."""
    return g.get("days_since_release", 14) < 14


def new_feats(g):
    """Features over the ACTIVE days only (from release day, not the full 14)."""
    d = list(g["daily_visits"])
    dsr = g.get("days_since_release", 14)
    act = d[max(0, len(d) - dsr):] if dsr < len(d) else list(d)
    if not act:
        act = list(d)
    aw = winsor(act)
    n = len(aw)
    last3 = aw[-3:]
    level = sum(last3) / len(last3)
    first3 = aw[:3]
    fmean = sum(first3) / len(first3)
    ramp = level / fmean if fmean > 0 else (1.0 if level > 0 else 0.0)
    ramp = min(ramp, 5.0)
    ys = [math.log(x + 1.0) for x in aw]
    logslope = lin_slope(ys)
    logslope = max(-0.1, min(0.6, logslope))
    m = sum(aw) / n if n else 0.0
    relslope = lin_slope(aw) / m if m > 0 else 0.0
    relslope = max(-0.5, min(1.0, relslope))
    visits = g["visits"]
    need = (100000 - visits) / 30.0
    traj = level / need if need > 0 else 0.0
    traj = min(traj, 3.0)
    favr = g["favorites"] / visits if visits > 0 else 0.0
    favday = math.log1p(g["favorites"] / n) if n else 0.0
    sess = g["avg_session_min"]
    proj = 0.0
    for t in range(1, 31):
        proj += level * math.exp(logslope * t)
    return [math.log1p(level), logslope, ramp, relslope, traj, favr,
            favday, sess, math.log1p(n), math.log1p(proj)]


def steady_feats(g):
    """Features over the full 14 winsorised days (established games)."""
    d = list(g["daily_visits"])
    dc = winsor(d)
    visits = g["visits"]
    last3 = dc[-3:]
    level = sum(last3) / len(last3) if last3 else 0.0
    last7 = dc[-7:]
    m7 = sum(last7) / len(last7) if last7 else 0.0
    m14 = sum(dc) / len(dc) if dc else 0.0
    rel7 = lin_slope(last7) / m7 if m7 > 0 else 0.0
    rel14 = lin_slope(dc) / m14 if m14 > 0 else 0.0
    ys = [math.log(x + 1.0) for x in last7]
    logr = max(-0.1, min(0.3, lin_slope(ys)))
    need = (100000 - visits) / 30.0
    traj = level / need if need > 0 else 0.0
    traj = min(traj, 3.0)
    favr = g["favorites"] / visits if visits > 0 else 0.0
    sess = g["avg_session_min"]
    med = median(d) if d else 0.0
    spike = (max(d) / med) if med > 0 else 0.0
    spike = min(spike, 20.0)
    cons = (sum(1 for x in last7 if x > m14) / len(last7)) if last7 else 0.0
    proj = 0.0
    for t in range(1, 31):
        proj += level * math.exp(logr * t)
    return [math.log1p(level), rel7, rel14, logr, traj, favr, sess,
            spike, cons, math.log1p(visits), math.log1p(proj)]


def logit(w, mu, sd, b, f):
    """Logistic logit of a game breaking out under one regime's model."""
    return b + sum(a * (x - c) / s for a, x, c, s in zip(w, f, mu, sd))


def regime_score(g):
    """Merged score: the game's own regime logit, shifted for cross-regime
    comparison (new-launch +0.5). Returns (score, passes_threshold)."""
    if is_new(g):
        s = logit(W_NEW, MU_NEW, SD_NEW, B_NEW, new_feats(g)) + SHIFT_NEW
        return s, s >= THRESH_NEW
    s = logit(W_STEADY, MU_STEADY, SD_STEADY, B_STEADY, steady_feats(g))
    return s, s >= THRESH_STEADY


def rel_slope_est(g):
    """Relative daily slope of an established game's daily visits."""
    d = g["daily_visits"]
    if not d:
        return 0.0
    m = sum(d) / len(d)
    if m <= 0:
        return 0.0
    return lin_slope(d) / m


def week_list_length(games):
    """List length from the week's kind, read off established games."""
    est = [g for g in games if g["visits"] >= 25000]
    if not est:
        return 6
    med = median([rel_slope_est(g) for g in est])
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
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        s, ok = regime_score(g)
        if ok:
            scored.append((s, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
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
