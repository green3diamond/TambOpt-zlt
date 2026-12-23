"""LlhamaFit v1 on the CORSIKA 8 showers with noise (llhama_landscape.py nfit): llhama.npz (no noise), llhama_noise.npz
-> llhama_noise_summary.md (figure and table of the write-up: plot_key.py).   python scripts/paper3/plot_llhama_noise.py [data folder] [output folder]"""
import os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/run22/landscape"
OUT = sys.argv[2] if len(sys.argv) > 2 else H
A, B = np.load(f"{D}/llhama.npz"), np.load(f"{D}/llhama_noise.npz")
SN = {"ugrid": "Start: uniform grid", "center": "Start: centre"}
MD = {"none": ("No noise", "0.35", "o"), "poisson": ("Poisson counts", "#257de0", "s"), "bg1us": ("Poisson + 1 µs background", "#f47230", "^")}
u, w1 = {}, {}
for m in MD:
    Z = A if m == "none" else B; nm = Z["names"].tolist(); q = Z["u" if m == "none" else f"{m}_u"].astype(float)
    v = ((A["nh"] >= 3) & (A["a"] < 1)).astype(float) if m == "none" else B[f"{m}_w1"].astype(float)
    u[m], w1[m] = ({k: x[i] for i, k in enumerate(nm)} for x in (q, v))
ms = lambda x: (x.mean(), x.std(ddof=1) / len(x) ** 0.5)
sh = np.arange(-60, 61, 20); rad = np.hypot(*np.meshgrid(sh, sh)); ax4 = lambda r: [(3 + a, 3 + b) for a, b in ((r, 0), (-r, 0), (0, r), (0, -r))]
SETS = (("20 m", ax4(1)), ("60 m", ax4(3)), ("all 48", [(i, j) for i in range(7) for j in range(7) if (i, j) != (3, 3)]))
sm = ["Shift all, change of U (and of the share within 1 deg, points of all showers)", "", "| Start | Noise | U | 20 m | 60 m | all 48 | all 48 [%] | within 1 deg [%] | all 48 [points] |", "|---|---|---|---|---|---|---|---|---|"]
rm = ["", "Removal, change of U [%] at 80 / 60 / 40 / 20 detectors, errors in brackets", "", "| Start | Noise | least | random | most |", "|---|---|---|---|---|"]
r1 = ["", "Removal, change of the share within 1 deg [%], likewise", "", "| Start | Noise | least | random | most |", "|---|---|---|---|---|"]
xs = [100, 80, 60, 40, 20]
for c, s in enumerate(SN):
    for i, (m, (lab, col, mk)) in enumerate(MD.items()):
        o = u[m][f"{s}_opt"]; U = o.mean(); d = {n: ms(np.mean([u[m][f"{s}_shift_{a}{b}"] for a, b in ij], 0) - o) for n, ij in SETS}
        g = w1[m][f"{s}_opt"]; e1 = ms(np.mean([w1[m][f"{s}_shift_{a}{b}"] for a, b in SETS[2][1]], 0) - g)
        sm.append(f"| {s} | {lab} | {U:.3f} ± {ms(o)[1]:.3f} | " + " | ".join(f"{x:+.3f} ± {e:.3f}" for x, e in d.values()) + f" | {100 * d['all 48'][0] / U:+.0f} ± {100 * d['all 48'][1] / U:.0f} | {100 * g.mean():.2f} | {100 * e1[0]:+.2f} ± {100 * e1[1]:.2f} |")
        for T, src in ((rm, u), (r1, w1)):
            cell = []
            for q, ls in (("least", "--"), ("random", "-"), ("most", ":")):
                nm = [f"random{r}" for r in range(5)] if q == "random" else [q]; b = src[m][f"{s}_opt"]
                y = [ms(np.mean([src[m][f"{s}_{k}_{n}"] for k in nm], 0) - b) for n in xs[1:]]
                cell.append(" / ".join(f"{100 * a / b.mean():.0f} (± {100 * e / b.mean():.0f})" for a, e in y))
            T.append(f"| {s} | {lab} | " + " | ".join(cell) + " |")
md = "\n".join(sm + rm + r1) + "\n"; open(f"{OUT}/llhama_noise_summary.md", "w").write(md); print(md)
