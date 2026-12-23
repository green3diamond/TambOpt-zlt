"""Figure and table of landscape.tex: shift of all detectors and random removal, without noise, with Poisson counts and with
Poisson counts + 1 us background; symbolic showers + reconstruction B (noise_*.npz), CORSIKA 8 + LlhamaFit v1 (llhama*.npz)
-> figures/key_results.pdf, key_table.tex.    python scripts/paper3/plot_key.py [data folder] [output folder]"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/run22/landscape"
OUT = sys.argv[2] if len(sys.argv) > 2 else H
SN = {"ugrid": "uniform grid", "center": "centre"}
MD = {"none": ("No noise", "0.35", "o", "none"), "poisson": ("Poisson counts", "#257de0", "s", "Poisson"), "bg1us": ("Poisson + 1 µs background", "#f47230", "^", r"Poisson + background")}
ms = lambda x: (x.mean(), x.std(ddof=1) / len(x) ** 0.5)
pct = lambda d, b: tuple(100 * v / b.mean() for v in ms(d))
A, B = np.load(f"{D}/llhama.npz"), np.load(f"{D}/llhama_noise.npz")


def symbolic(s, m):
    u = np.concatenate([np.load(f"{D}/noise_fresh_{s}_{k}.npz")[m] for k in range(3)], 1).astype(float); Z = np.load(f"{D}/noise_{s}.npz")
    r = Z[f"removal_{m}"].astype(float)[[i for i, n in enumerate(Z["names"]) if n.startswith("random")]].mean(0); st = Z["steps"].tolist()
    return u[0], [pct(u[a:b].mean(0) - u[0], u[0]) for a, b in ((1, 5), (5, 9))], [pct(r[st.index(k)] - r[0], r[0]) for k in (20, 40, 60, 80)]


def corsika(s, m):
    Z = A if m == "none" else B; q = Z["u" if m == "none" else f"{m}_u"].astype(float); u = {k: q[i] for i, k in enumerate(Z["names"].tolist())}; o = u[f"{s}_opt"]
    sh = [np.mean([u[f"{s}_shift_{3 + a}{3 + b}"] for a, b in ((r, 0), (-r, 0), (0, r), (0, -r))], 0) for r in (1, 3)]
    return o, [pct(x - o, o) for x in sh], [pct(np.mean([u[f"{s}_random{r}_{n}"] for r in range(5)], 0) - o, o) for n in (80, 60, 40, 20)]


plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.6})
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.6), layout="constrained", sharex="col"); T = []
for r, (nm, tx, f) in enumerate((("Symbolic\nreconstruction B", "Symbolic, B", symbolic), ("CORSIKA 8\nLlhamaFit v1", "CORSIKA~8, LlhamaFit", corsika))):
    T.append(r"\midrule")
    for c, s in enumerate(SN):
        for i, (m, (lab, col, mk, tl)) in enumerate(MD.items()):
            o, a, b = f(s, m)
            for x, xs, y, dx in ((ax[r, c], [0, 20, 60], a, 1.3), (ax[r, 2 + c], [100, 80, 60, 40, 20], b, -1.0)):
                x.errorbar(np.array(xs) + dx * (i - 1), [0] + [v for v, _ in y], [0] + [e for _, e in y], fmt=mk + "-", ms=3, lw=0.9, color=col, label=lab)
            T.append(f"{tx} & {SN[s]} & {tl} & ${o.mean():.2f}\\pm{ms(o)[1]:.2f}$ & " + " & ".join(f"${v:+.0f}\\pm{e:.0f}$" for v, e in (*a, *b[:2])) + r"\\")
        for x, t in ((ax[r, c], "Shift all"), (ax[r, 2 + c], "Remove at random")):
            x.axhline(0, color="0.7", lw=0.5)
            if r == 0:
                x.set_title(f"{t}\nstart: {SN[s]}")
        ax[r, c].set_ylim(-26, 28); ax[r, c].set_xticks([0, 20, 60]); ax[r, 2 + c].set_ylim(-100, 5); ax[r, 2 + c].set_xlim(104, 16); ax[r, 2 + c].set_xticks([100, 80, 60, 40, 20])
    ax[r, 0].set_ylabel(f"{nm}\nchange of U [%]")
for c in range(4):
    ax[1, c].set_xlabel("Shift [m]" if c < 2 else "Detectors left")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
fig.savefig(f"{OUT}/figures/key_results.pdf", bbox_inches="tight")
open(f"{OUT}/key_table.tex", "w").write("\\begin{tabular}{lllrrrrr}\\toprule\n&&&& \\multicolumn{2}{c}{Shift all [\\%]} & \\multicolumn{2}{c}{Remove at random [\\%]}\\\\\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
    "Showers, reconstruction & Start & Noise & $U$ & 20\\,m & 60\\,m & 20 & 40\\\\\n" + "\n".join(T) + "\n\\bottomrule\\end{tabular}%\n"); print("\n".join(T))
