"""Structure-utility tables from per-shower analytical-fit results (ana_fit_hits.py --ps): markdown.

Per layout, over ALL showers of the set (a shower without >= 3 hits or without a valid fit counts as 180 deg):
  1. trigger share (>= 3 hits), median error of the triggered showers, share within 0.25 / 0.3 / 0.5 / 1 deg with bootstrap
     errors, and the paired difference to the grid at 0.5 deg (same showers, same bootstrap resamples);
  2. per energy bin (3 equal bins in log10 E, bins with < MIN_BIN showers dropped): trigger share, share within 0.5 deg;
  3. the sig utility relative to the grid (rank): per bin S = sum(ok q) / sum(ok)^alpha / n^(1 - alpha),
     q = d / sqrt(a^2 + d^2), geometric mean over the bins.

    python scripts/paper2/sig_ps_table.py <ps dir> <loge.npy> [title]
"""
import glob, os, re, sys
import numpy as np

D, LE = sys.argv[1], np.load(sys.argv[2])
TITLE = sys.argv[3] if len(sys.argv) > 3 else D
MIN_BIN, NBOOT, THR = 200, 500, (0.25, 0.3, 0.5, 1.0)
EDGES = np.linspace(5.0, 7.0, 4)
BIN = np.clip(np.digitize(LE, EDGES[1:-1]), 0, 2)
BN = ("low E", "mid E", "high E")
LAB = dict(grid="grid", ugrid="uniform grid", centre="centre blob", disk_r400="disk 400 m", disk_r300="disk 300 m",
           disk_r200="disk 200 m", disk_r150="disk 150 m", disk_r100="disk 100 m", tri33_r25="triplets r 25 m",
           tri33_r10="triplets r 10 m", tri33disk_R150_r25="triplets in disk 150 m", r21_grid="run 21 (grid start)",
           r21_center="run 21 (centre start)", opt_swgotrig_l0p3_k3_a2_lr10_grid_b2048="run 20 (grid start)",
           opt_swgotrig_l0p3_k3_a2_lr10_center_b2048="run 20 (centre start)")
HYB = ((r"core(\d+)_(\d+)_grid(\d+)", "core {0} m ({1}) + grid ({2})"), (r"core(\d+)_(\d+)_disk(\d+)", "core {0} m ({1}) + disk {2} m"),
       (r"graded_R(\d+)", "graded spiral {0} m"), (r"clu(\d+)x(\d+)_r(\d+)_grid(\d+)", "{0} clusters of {1}, r {2} m + grid ({3})"),
       (r"clu(\d+)x(\d+)_r(\d+)", "{0} clusters of {1}, r {2} m"))          # make_hybrids.py names
R = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(f"{D}/*.npz"))}
for k in R:
    for pat, lab in HYB:
        mm = re.fullmatch(pat, k)
        if mm and k not in LAB:
            LAB[k] = lab.format(*mm.groups())
R = {k: v for k, v in R.items() if k in LAB or not k.startswith("opt_")}
assert "grid" in R, "no grid"
N = len(LE)
assert all(len(v["a"]) == N for v in R.values()), "shower count mismatch"
use = [i for i in range(3) if (BIN == i).sum() >= MIN_BIN]
idx = np.random.default_rng(0).integers(0, N, (NBOOT, N))
names = [k for k in LAB if k in R] + sorted(k for k in R if k not in LAB)   # fixed, run 20 / 21, then hybrids


def share(w):
    return 100 * w.mean(), 100 * w[idx].mean(1).std()


def sig(a, ok, al, d):
    q = d / np.sqrt(a.astype(np.float64) ** 2 + d * d)
    S = [(ok[BIN == i] * q[BIN == i]).sum() / max(ok[BIN == i].sum(), 1e-9) ** al / (BIN == i).sum() ** (1 - al) for i in use]
    return float(np.exp(np.mean(np.log(np.maximum(S, 1e-12)))))


g = R["grid"]; wg = (g["a"] < 0.5).astype(float)
print(f"\n#### {TITLE} ({N} showers; per energy bin {np.bincount(BIN, minlength=3).tolist()}; bins used: "
      f"{', '.join(BN[i] for i in use)})\n")
print("| Layout | Trig. [%] | Median, trig. [°] | " + " | ".join(f"≤ {t:g}° [%]" for t in THR) + " | ≤ 0.5° minus grid [points] |")
print("|---" * (len(THR) + 4) + "|")
best = {t: max(names, key=lambda k: (R[k]["a"] < t).mean()) for t in THR}
for k in names:
    a, ok = R[k]["a"], R[k]["ok"].astype(bool)
    cells = []
    for t in THR:
        s, e = share((a < t).astype(float)); c = f"{s:.1f} ± {e:.1f}"
        cells.append(f"**{c}**" if best[t] == k else c)
    dlt = (a < 0.5).astype(float) - wg
    dm, de = 100 * dlt.mean(), 100 * dlt[idx].mean(1).std()
    med = f"{np.median(a[ok]):.2f}" if ok.any() else "n/a"
    print(f"| {LAB.get(k, k)} | {100 * ok.mean():.1f} | {med} | " + " | ".join(cells)
          + (" | 0 |" if k == "grid" else f" | {dm:+.1f} ± {de:.1f} |"))
print(f"\nPer energy bin ({' / '.join(BN[i] for i in use)}): trigger share and share within 0.5° of all showers [%]:\n")
print("| Layout | Trigger share | ≤ 0.5° |\n|---|---|---|")
for k in names:
    a, ok = R[k]["a"], R[k]["ok"].astype(bool)
    print(f"| {LAB.get(k, k)} | " + " / ".join(f"{100 * ok[BIN == i].mean():.0f}" for i in use) + " | "
          + " / ".join(f"{100 * (a[BIN == i] < 0.5).mean():.1f}" for i in use) + " |")
COLS = [(al, d) for d in (1.0, 0.3) for al in (0.0, 0.25, 0.5, 1.0)]
print("\nsig utility relative to the grid [%] (rank):\n")
print("| Layout | " + " | ".join(f"α {al:g}, δ {d:g}°" for al, d in COLS) + " |")
print("|---" * (len(COLS) + 1) + "|")
V = {k: [sig(R[k]["a"], R[k]["ok"].astype(float), al, d) for al, d in COLS] for k in names}
for k in names:
    cells = []
    for j in range(len(COLS)):
        rk = 1 + sum(V[o][j] > V[k][j] for o in names)
        c = f"{100 * V[k][j] / V['grid'][j]:.0f} ({rk})"
        cells.append(f"**{c}**" if rk == 1 else c)
    print(f"| {LAB.get(k, k)} | " + " | ".join(cells) + " |")
