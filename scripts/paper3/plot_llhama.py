"""LlhamaFit v1 against reconstruction B on the CORSIKA 8 showers: llhama.npz, eval_<start>.npz -> figures/fig9_llhama.pdf,
llhama_summary.md.   python scripts/paper3/plot_llhama.py [data folder] [output folder]"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
H = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/run22/landscape"
OUT = sys.argv[2] if len(sys.argv) > 2 else H
z = np.load(f"{D}/llhama.npz"); I = {k: i for i, k in enumerate(z["names"].tolist())}; u, a, nh = z["u"], z["a"], z["nh"]
SN = {"ugrid": "Start: uniform grid", "center": "Start: centre"}; sh = np.arange(-60, 61, 20); rad = np.hypot(*np.meshgrid(sh, sh))
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})
se = lambda d: d.std() / len(d) ** 0.5
md = ["Optimum: LlhamaFit v1 utility, triggered, within 0.25 / 1 deg [% of all], median of the triggered [deg]", ""]
fig, ax = plt.subplots(2, 2, figsize=(6.2, 4.8), layout="constrained", height_ratios=(1.25, 1)); ims = []
S = {s: np.array([[0.0 if (i, j) == (3, 3) else (u[I[f"{s}_shift_{i}{j}"]] - u[I[f"{s}_opt"]]).mean() for j in range(7)] for i in range(7)]) for s in SN}
lim = max(np.abs(v).max() for v in S.values()); shift, rem = [], []
for c, s in enumerate(SN):
    o = I[f"{s}_opt"]; tr = nh[o] >= 3; E = np.load(f"{D}/eval_{s}.npz"); K = {k: i for i, k in enumerate(E["keys"].tolist())}
    md.append(f"- {s}: U {u[o].mean():.3f} ± {se(u[o]):.3f}, {100 * tr.mean():.1f}, {100 * (tr & (a[o] < .25)).mean():.2f} / {100 * (tr & (a[o] < 1)).mean():.2f}, {np.median(a[o][tr]):.2f}")
    x = ax[0, c]; im = x.pcolormesh(sh, sh, S[s], cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), shading="nearest", rasterized=True)
    x.plot(0, 0, "*", ms=9, color="gold", mec="k", mew=0.5); x.set_aspect("equal"); x.set_title(SN[s]); x.set_xlabel("α [m]")
    for i, b in enumerate(sh):
        for j, al in enumerate(sh):
            if al or b:
                x.text(al, b, f"{S[s][i, j]:+.2f}", ha="center", va="center", fontsize=4.8, color="w" if abs(S[s][i, j]) > 0.6 * lim else "0.15")
    for nm, lo, hi in (("20 m", 19, 21), ("60 m", 59, 61), ("all 48", 1, 99)):
        ij = [(i, j) for i in range(7) for j in range(7) if lo < rad[i, j] < hi and (nm != "60 m" or i == 3 or j == 3)]
        d = np.mean([u[I[f"{s}_shift_{i}{j}"]] for i, j in ij], 0) - u[o]
        b = np.mean([E["c8_shift"][i, j, K["dU"]] for i, j in ij]); shift.append((s, nm, d.mean(), se(d), 100 * d.mean() / u[o].mean(), b, 100 * b / E["c8_base"][K["U"]]))
    x = ax[1, c]; n = 100 - np.arange(81); xs = [100, 80, 60, 40, 20]
    for q, col, ls in (("random", "0.35", "-"), ("least", "#257de0", "-"), ("most", "#f47230", "--")):
        names = [f"random{r}" for r in range(5)] if q == "random" else [q]
        y = np.array([[u[o].mean()] + [u[I[f"{s}_{k}_{m}"]].mean() for m in xs[1:]] for k in names]) / u[o].mean() * 100
        yb = np.mean([E[f"c8_removal_B_{k}"][:, K["U"]] for k in names], 0); x.plot(n, 100 * yb / yb[0], ls, color=col, lw=0.9, alpha=0.45)
        x.errorbar(xs, y.mean(0), y.std(0, ddof=1) if len(y) > 1 else None, fmt="o", ms=3.5, color=col, lw=0.8, label="random" if q == "random" else f"{q} important first")
        rem.append((s, q, *(y.mean(0)[1:] - 100), *(100 * yb[[20, 40, 60, 80]] / yb[0] - 100)))
    x.set_xlim(103, 17); x.set_xlabel("Detectors left"); x.axhline(0, color="0.7", lw=0.5)
ax[0, 0].set_ylabel("β [m]"); ax[1, 0].set_ylabel("Utility [% of the full layout]")
fig.colorbar(im, ax=ax[0], label="ΔU", shrink=0.8); fig.legend(*ax[1, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
fig.savefig(f"{OUT}/figures/fig9_llhama.pdf", bbox_inches="tight", dpi=250)
md += ["", "Shift all, mean over the shifts of a size (20 and 60 m: the four along one direction)", "", "| Start | Shift | dU LlhamaFit | [%] | dU reco B | [%] |", "|---|---|---|---|---|---|"]
md += [f"| {s} | {n} | {d:+.3f} ± {e:.3f} | {p:+.0f} | {b:+.3f} | {q:+.0f} |" for s, n, d, e, p, b, q in shift]
md += ["", "Removal, change of U [%] at 80 / 60 / 40 / 20 detectors", "", "| Start | Order | LlhamaFit v1 | reco B |", "|---|---|---|---|"]
md += [f"| {r[0]} | {r[1]} | " + " / ".join(f"{v:.0f}" for v in r[2:6]) + " | " + " / ".join(f"{v:.0f}" for v in r[6:]) + " |" for r in rem]
md += ["", "Standard error of one removal difference [% of U], 80 left, least important first: " + ", ".join(f"{s} {100 * se(u[I[f'{s}_least_80']] - u[I[f'{s}_opt']]) / u[I[f'{s}_opt']].mean():.0f}" for s in SN)]
open(f"{OUT}/llhama_summary.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
