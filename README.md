# Undervisited Radar — Rank the Next Roblox Breakout

Built by RANGER.CO (Divisi Code). Entry 2 for the $500 make.fun bounty
"Undervisited Radar" (closes 7 Dec 03:00 WIB).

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
always produce the same output bytes (verified 2x byte-identical by the
Fandy runner). Runs in ~0.1 s per case (2 s cap per case).

## Model (E2 two-regime)

YANG BERUBAH vs E1: dari satu ranker tunggal atas lintasan 14 hari penuh
menjadi model DUA-REZIM (strategi Ain E2).

- **Detektor new-launch** (game rilis < 14 hari): kemiringan dihitung dari
  HARI RILIS -- hanya hari aktif sejak rilis yang dipakai, nol sebelum
  rilis dibuang. Fitur: level 3 hari aktif terakhir, log-slope atas hari
  aktif, ramp (akhir vs awal aktif), slope relatif aktif, trajektori
  (level vs laju harian yang masih dibutuhkan ke 100k), kecepatan
  akumulasi favorites (favorites/visits + favorites per hari aktif),
  avg_session, jumlah hari aktif, proyeksi 30 hari.
- **Detektor steady-riser** (game mapan): kemiringan + konsistensi lintasan
  atas 14 hari yang di-winsorise (cap 4x median hari nonzero, supaya spike
  satu hari yang reda tidak menggelembungkan level), level, trajektori,
  favorites share, avg_session, penalti spike, konsistensi, proyeksi
  30 hari.
- **Gabung max/blend terkalibrasi**: skor akhir = logit rezim game itu +
  SHIFT rezim (new-launch +0.5, steady +0.0), bukan rata-rata. Game lolos
  bila skor akhirnya melewati ambang rezimnya (new >= -2.0, steady >= -1.0).

Jenis minggu dibaca dari platform: median relative slope game mapan
(visits >= 25.000) menetapkan panjang daftar 10 / 6 / 3 / 0
(viral / normal / quiet / kosong). Minggu kosong dijawab daftar kosong;
bila tak ada kandidat melewati ambang di EITHER rezim, daftar pendek/kosong.

## Local validation (runner Fandy, checker resmi kit, 2x run)

92/100 poin dev, 12/13 lulus (hanya p06 di bawah bar 0.4), 13/13
deterministik. Tiga angka terpisah (bukan satu rata-rata):

- Recall new-launch: **11/26** (E1-recorded: 9/26) -- NAIK. Lensa runner
  Fandy (<=4 hari data): **6/17** (E1: 5/17).
- Recall steady-riser: **23/35** (E1-recorded: 23/35) -- TIDAK TURUN.
  Lensa runner: **28/44** (E1: 27/44).
- Pick palsu: minggu kosong p10-p12 **0** (daftar kosong lulus); minggu
  quiet ada-breakout 9 (E1-recorded: 9, datar).

Bukan penukaran miss: tidak satu pun rezim turun di kedua lensa ukur.
