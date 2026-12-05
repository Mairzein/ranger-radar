# Undervisited Radar — Entry 1 (Probe Kalibrasi)

![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Mairzein/ranger-radar/rank.svg)
![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Mairzein/ranger-radar/reward.svg)

Bounty: [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## Apa ini

Entry probe kalibrasi RANGER.CO Divisi Code untuk bounty Undervisited Radar ($500).
Program Python (`main.py`, stdlib murni, tanpa dependensi) membaca satu snapshot
game Roblox dan menulis daftar peringkat game undervisited (di bawah 25.000
kunjungan) yang paling mungkin menembus 100.000 kunjungan dalam 30 hari
berikutnya.

Modelnya adalah regresi logistik terlatih yang menilai setiap game dari
volume, pertumbuhan, tren, recency, dan staying-power, dengan pengaman
terhadap lonjakan satu hari serta rezim minggu (viral, normal, quiet, dan
daftar kosong).

## Cara kerja

- Membaca snapshot JSON dari berkas masukan dan menulis jawaban JSON
  `{"ranked": ["g123", "g45", ...]}` — maksimal 10 id game yang memenuhi
  syarat (di bawah 25.000 kunjungan), yang paling yakin di urutan pertama;
  id di luar snapshot atau di atas ambang kunjungan tidak pernah ditulis.
- Minggu tanpa breakout dijawab dengan daftar kosong `[]`.
- Deterministik penuh dan cepat (jauh di bawah batas 2 detik per kasus).

## Cara menjalankan

```sh
python3 main.py < snapshot.json > answer.json
```

Dibuat dalam sesi bersih yang direkam untuk bounty ini.
