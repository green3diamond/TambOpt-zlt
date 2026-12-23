"""Shift-all and removal tests with noise (noise_landscape.py): noise_*.npz -> figures/fig10_noise.pdf, noise_summary.md.
    python scripts/paper3/plot_noise.py [data folder] [output folder]"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/run22/landscape"
OUT = sys.argv[2] if len(sys.argv) > 2 else H
SN = {"ugrid": "Start: uniform grid", "center": "Start: centre"}
MD = {"none": ("No noise", "0.35", "o"), "poisson": ("Poisson counts", "#257de0", "s"), "bg1us": ("Poisson + 1 µs background", "#f47230", "^")}
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})
ms = lambda x: (x.mean(), x.std(ddof=1) / len(x) ** 0.5)
fig, ax = plt.subplots(2, 2, figsize=(6.2, 4.4), layout="constrained")
fr = ["Shift all, 30,720 fresh symbolic showers (mean over the four shifts of a size)", "", "| Start | Noise | U | dU 20 m | [%] | dU 60 m | [%] |", "|---|---|---|---|---|---|---|"]
sc = ["", "Shift all, scoring showers, mean of all 48 shifts", "", "| Start | Noise | U | dU | [%] | shifts with dU < 0 |", "|---|---|---|---|---|---|"]
rm = ["", "Removal, change of U [%] at 80 / 60 / 40 / 20 detectors; error of the 80-detector value in brackets", "", "| Start | Noise | least | random | most |", "|---|---|---|---|---|"]
for c, s in enumerate(SN):
    F = [np.load(f"{D}/noise_fresh_{s}_{k}.npz") for k in range(3)]; Z = np.load(f"{D}/noise_{s}.npz"); nm = Z["names"].tolist(); n = 100 - Z["steps"]
    for i, (m, (lab, col, mk)) in enumerate(MD.items()):
        u = np.concatenate([f[m] for f in F], 1).astype(float); U = u[0].mean()
        q = [ms(u[a:b].mean(0) - u[0]) for a, b in ((1, 5), (5, 9))]
        fr.append(f"| {s} | {lab} | {U:.3f} ± {ms(u[0])[1]:.3f} | " + " | ".join(f"{d:+.3f} ± {e:.3f} | {100 * d / U:+.1f} ± {100 * e / U:.1f}" for d, e in q) + " |")
        ax[0, c].errorbar(np.array([0, 20, 60]) + 1.2 * (i - 1), [0] + [100 * d / U for d, _ in q], [0] + [100 * e / U for _, e in q], fmt=mk + "-", ms=3.5, lw=0.9, color=col, label=lab)
        v = Z[f"shift_{m}"].astype(float); d, e = ms(v[1:][np.arange(49) != 24].mean(0) - v[0]); w = v[1:].mean(1) - v[0].mean()
        sc.append(f"| {s} | {lab} | {v[0].mean():.3f} | {d:+.3f} ± {e:.3f} | {100 * d / v[0].mean():+.1f} | {(np.delete(w, 24) < 0).sum()} of 48 |")
        r = Z[f"removal_{m}"].astype(float); cell = []
        for o, ls in (("least", "--"), ("random", "-"), ("most", ":")):
            y = r[[j for j, x in enumerate(nm) if x.startswith(o)]]; b = y[0, 0].mean(); p = 100 * y.mean(-1).mean(0) / b
            ax[1, c].plot(n, p, ls, color=col, lw=1.1); e = ms(y[:, 4].mean(0) - y[0, 0])[1]
            cell.append(" / ".join(f"{p[k] - 100:.0f}" for k in (4, 8, 12, 16)) + f" (± {100 * e / b:.1f})")
        rm.append(f"| {s} | {lab} | " + " | ".join(cell) + " |")
    ax[0, c].axhline(0, color="0.7", lw=0.5); ax[0, c].set_title(SN[s]); ax[0, c].set_xticks([0, 20, 60]); ax[0, c].set_xlabel("Shift of every detector [m]")
    ax[1, c].set_xlim(102, 18); ax[1, c].set_ylim(0, 103); ax[1, c].set_xlabel("Detectors left")
ax[0, 1].sharey(ax[0, 0]); ax[0, 0].set_ylabel("Change of utility [%]"); ax[1, 0].set_ylabel("Utility [% of the full layout]")
for o, ls in (("random order", "-"), ("least important first", "--"), ("most important first", ":")):
    ax[1, 0].plot([], [], ls, color="0.2", lw=1.1, label=o)
ax[1, 0].legend(frameon=False, fontsize=6); fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
os.makedirs(f"{OUT}/figures", exist_ok=True); fig.savefig(f"{OUT}/figures/fig10_noise.pdf", bbox_inches="tight")
md = "\n".join(fr + sc + rm) + "\n"; open(f"{OUT}/noise_summary.md", "w").write(md); print(md)
