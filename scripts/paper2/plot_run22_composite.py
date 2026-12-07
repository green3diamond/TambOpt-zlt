"""Run 22: composite bar charts of the layout scores in docs/10_recon-decision-run22.md, one figure for the noiseless
tests, one for the noisy ones (Poisson counts; Poisson + cosmic background) and one comparing the step-200 layouts with
the same runs after CORSIKA 8 fine-tuning (noisy symbolic reco B and CORSIKA LlhamaFit v1). One subfigure per test (shower set,
reconstruction, noise); in each, one group of bars per quantity (utility; triggered; share of all showers within
0.1 ... 5 deg); colour = layout; the L-BFGS layout of a run (where scored) is the hatched bar next to the run's.
Numbers are parsed from the doc's angle tables (bold removed, "value [share of triggered]" -> value).

    python plot_run22_composite.py [doc] [out dir]
"""
import os, re, shutil, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOC = sys.argv[1] if len(sys.argv) > 1 else f"{R}/docs/10_recon-decision-run22.md"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/run22"

# angle tables in doc order -> (figure, subfigure title, showers)
TESTS = [("noiseless", "Symbolic, reconstruction B", 10240), ("noiseless", "CORSIKA 8, reconstruction B", 2798),
         ("noiseless", "CORSIKA 8, LlhamaFit v1", 2798), ("noiseless", "CORSIKA 8, plane fit", 2798),
         ("noisy", "Poisson: symbolic, reconstruction B", 10240), ("noisy", "Poisson: CORSIKA 8, reconstruction B", 2798),
         ("noisy", "Poisson: CORSIKA 8, LlhamaFit v1", 2798), ("noisy", "Poisson: CORSIKA 8, plane fit", 2798),
         ("noisy", "Poisson + background 1 µs: symbolic, reconstruction B", 10240),
         ("noisy", "Poisson + background 10 µs: symbolic, reconstruction B", 10240),
         ("noisy", "Poisson + background 1 µs: CORSIKA 8, LlhamaFit v1", 2798),
         ("noisy", "Poisson + background 10 µs: CORSIKA 8, LlhamaFit v1", 2798)]
# layouts: (row name in the doc, legend label, colour, L-BFGS row name or None); reference palette slots 1-6
LAY = [("Cluster start, step 200 best", "Step-50 cluster start", "#257de0", "Cluster start, after L-BFGS"),
       ("Centre start, step 200 best", "Centre start", "#f47230", "Centre start, after L-BFGS"),
       ("Grid start, step 200 best", "Grid start", "#00b894", "Grid start, after L-BFGS"),
       ("Uniform grid start, step 200 best", "Uniform grid start", "#f2a600", "Uniform grid start, after L-BFGS"),
       ("Uniform grid", "Uniform grid (fixed)", "#ee7fac", None),
       ("Disk 400 m", "Disk 400 m (fixed)", "#008a17", None)]
FT = {"Cluster start, step 200 best": "Cluster start, after CORSIKA fine-tuning", "Centre start, step 200 best": "Centre start, after CORSIKA fine-tuning",
      "Grid start, step 200 best": "Grid start, after CORSIKA fine-tuning", "Uniform grid start, step 200 best": "Uniform grid start, after CORSIKA fine-tuning"}
QTY = ["Triggered", "≤ 0.1°", "≤ 0.25°", "≤ 0.5°", "≤ 1°", "≤ 2°", "≤ 5°"]


def num(c):
    m = re.match(r"^([-\d.]+)", c.replace("**", "").strip())
    return float(m.group(1))


tables, L = [], open(DOC).read().split("\n")
for i, l in enumerate(L):
    if l.startswith("| Layout | rms radius [m] | Utility |"):
        rows, j = {}, i + 2
        while j < len(L) and L[j].startswith("|"):
            c = [x.strip() for x in L[j].strip().strip("|").split("|")]
            rows[c[0].replace("*", "")] = [num(x) for x in c[2:10]]     # utility, triggered, 6 angle shares
            j += 1
        tables.append(rows)
assert len(tables) == len(TESTS), f"{len(tables)} angle tables in the doc, expected {len(TESTS)}"


def draw(fig_name, idx=None, var="lbfgs"):
    idx = idx if idx is not None else [k for k, t in enumerate(TESTS) if t[0] == fig_name]
    nc = 2; nr = (len(idx) + 1) // 2
    fig = plt.figure(figsize=(19, 4.6 * nr + 1.2))
    sub = fig.subfigures(nr, nc, hspace=0.04, wspace=0.03)
    sub = np.atleast_1d(sub).ravel()
    any_h = False
    for s, k in zip(sub, idx):
        _, title, N = TESTS[k]; rows = tables[k]
        split = fig_name != "noiseless"                                   # noisy: triggered on its own axis
        if split:
            ax_u, ax_t, ax_p = s.subplots(1, 3, gridspec_kw=dict(width_ratios=[1.3, 1.3, 6], wspace=0.45))
        else:
            ax_u, ax_p = s.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.3, 7])); ax_t = None
        bars = []                                                         # (value row, colour, hatched)
        for name, lab, col, lb in LAY:
            bars.append((rows[name], col, False, lb is None))       # lb None = a fixed layout
            alt = lb if var == "lbfgs" else FT.get(name)
            if alt and alt in rows:
                bars.append((rows[alt], col, True, False)); any_h = True
        nb = len(bars); w = 0.84 / nb; off = (np.arange(nb) - (nb - 1) / 2) * w
        for (v, col, h, fixed), o in zip(bars, off):
            kw = dict(facecolor="white", edgecolor=col, hatch=HATCH[var], linestyle="--", linewidth=1.0) if h else \
                dict(facecolor=col, edgecolor="black" if fixed else "white", linewidth=1.0 if fixed else 0.6)
            ax_u.bar(o, v[0], w, **kw)
            p = np.array(v[1:]) / 100.0; err = 100 * np.sqrt(p * (1 - p) / N)
            ek = dict(elinewidth=0.6, capsize=0, ecolor="#666666")
            if split:
                ax_t.bar(o, v[1], w, yerr=err[0], error_kw=ek, **kw)
                ax_p.bar(np.arange(len(QTY) - 1) + o, v[2:], w, yerr=err[1:], error_kw=ek, **kw)
            else:
                ax_p.bar(np.arange(len(QTY)) + o, v[1:], w, yerr=err, error_kw=ek, **kw)
        print(f"[{fig_name}] {title}: " + ", ".join(f"{LAY[i][1]} U={rows[LAY[i][0]][0]:.3f}" for i in range(len(LAY))))
        ax_u.set_xticks([0]); ax_u.set_xticklabels(["Utility"]); ax_u.set_xlim(-0.5, 0.5)
        q = QTY[1:] if split else QTY
        ax_p.set_xticks(np.arange(len(q))); ax_p.set_xticklabels(q)
        ax_p.set_ylabel("Share of all showers [%]", color="#666666"); ax_u.set_ylabel("Utility", color="#666666")
        if split:
            ax_t.set_xticks([0]); ax_t.set_xticklabels(["Triggered"]); ax_t.set_xlim(-0.5, 0.5)
            ax_t.set_ylabel("Triggered, of all showers [%]", color="#666666")
            ax_p.set_ylabel("Triggered and within θ, of all showers [%]", color="#666666")
        for a in [x for x in (ax_u, ax_t, ax_p) if x is not None]:
            a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e5e5e5", lw=0.6); a.set_axisbelow(True)
            a.tick_params(colors="#444444", labelsize=9)
        s.suptitle(f"{title}  ({N:,} showers)", fontsize=12, x=0.02, ha="left", color="#191919")
    for s in sub[len(idx):]:
        s.set_visible(False)
    hand = [Patch(facecolor=c, edgecolor="white" if lb else "black", label=l) for _, l, c, lb in LAY] + \
        ([] if not any_h else [Patch(facecolor="white", edgecolor="#666666", hatch=HATCH[var], linestyle="--",
               label="same run after L-BFGS (where scored)" if var == "lbfgs" else "same run after 100 steps on CORSIKA 8 training showers")])
    fig.legend(handles=hand, loc="upper center", ncol=7, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.045))
    fig.suptitle("Run 22 layouts, " + {"noiseless": "noiseless (expected counts, hit = expected count ≥ 1)",
                                        "noisy": "noisy (Poisson counts; + cosmic background with kNN 2-of-3 gate)",
                                        "c8ft": "step 200 against CORSIKA 8 fine-tuning, noisy (Poisson counts; + cosmic background)"}[fig_name] +
                 "; error bars: binomial", y=1.075, fontsize=13)
    out = f"{OUT}/composite_{fig_name}.png"
    fig.savefig(out, dpi=100, bbox_inches="tight"); plt.close(fig)
    shutil.copy(out, f"{R}/docs/figures/run22_composite_{fig_name}.png"); print("wrote", out)


HATCH = {"lbfgs": "////", "c8ft": "xxxx"}
draw("noiseless", idx=[0, 1, 2])                       # the tests of the note's tables: no plane fit
draw("noisy", idx=[4, 6, 8, 10, 9, 11])                 # symbolic reco B and CORSIKA LlhamaFit v1 only
if any("after CORSIKA fine-tuning" in k for t in tables for k in t):
    draw("c8ft", idx=[4, 6, 8, 10, 9, 11], var="c8ft")
