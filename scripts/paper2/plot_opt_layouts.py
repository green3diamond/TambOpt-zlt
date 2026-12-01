"""Paper 1 optimizer figure: row 0 = start layouts; rows 1-4 = Adam + L-BFGS and SGD, each on the kernel and the
surrogate response; columns = plane / Malata x centre / uniform-grid start. Red border = run still training (best
layout so far, step in the panel). A subtitle under each row.
Ported from tmp_rings/optres/plot_p1_grid.py (P1_PREFIX=p1m5k); the row caption sits below the row's x labels.

    P1_PREFIX=p1m5k python scripts/paper2/plot_opt_layouts.py <out dir>   -> <out dir>/opt_layouts.pdf"""
import json, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import os, sys
OUT = sys.argv[1]
O = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/"
P = os.environ.get("P1_PREFIX", "p1")          # p1m5k: the rerun optimizations
SITES = (("12 km plane", "plane", 1e3, "km"), ("Malata", "malata", 1.0, "m"))
COLS = [(s, st) for s in SITES for st in ("center", "ugrid")]
ROWS = (("(a) Start layouts", None, None),
        ("(b) Adam + L-BFGS, kernel response", "kernel", "adam"), ("(c) SGD, kernel response", "kernel", "sgd"),
        ("(d) Adam + L-BFGS, surrogate response", "surrogate", "adam"), ("(e) SGD, surrogate response", "surrogate", "sgd"))
plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
data = {}
for name, site, sc, u in SITES:
    S = json.load(open(O + f"optres/{P}_scores_{site}.json"))
    steps = {l.split()[0]: (l.split()[1], int(l.split()[2])) for l in open(O + f"optres/{P}_steps_{site}.txt") if l.strip()}
    tris = np.load(O + f"sites/{site}.npz")["tris"]
    data[site] = (S, steps, tris[:, :, 0].mean(1) / sc, tris[:, :, 1].mean(1) / sc)
fig = plt.figure(figsize=(12.5, 16.5), layout="constrained")
subs = fig.subfigures(len(ROWS), 1, hspace=0.01)
unfinished = []
for ri, (sub, (rlab, resp, opt)) in enumerate(zip(subs, ROWS)):
    ax = sub.subplots(1, 4, gridspec_kw={"width_ratios": [1.4, 1.4, 1, 1]})
    for ci, ((name, site, sc, u), start) in enumerate(COLS):
        a = ax[ci]; S, steps, cE, cN = data[site]
        if site == "plane" and resp == "surrogate":   # not run: the 12 km showers are too sparse for the learned response
            a.axis("off")
            continue
        key = f"{start}_start" if resp is None else f"{start}_{resp}_{opt}"
        partial = resp is not None and key not in S
        if partial: key += "_partial"
        r = S[key]; L = torch.load(r["path"], map_location="cpu")
        a.scatter(cE, cN, s=(0.3 if sc > 1 else 4), color=("0.85" if sc > 1 else "0.72"), lw=0, rasterized=True)
        a.scatter(np.asarray(L["x"]) / sc, np.asarray(L["y"]) / sc, s=9, color=("0.2" if resp is None else "tab:blue"), lw=0)
        a.set_aspect("equal"); a.set_xlim(cE.min(), cE.max()); a.set_ylim(cN.min(), cN.max())
        a.xaxis.set_major_locator(MaxNLocator(3)); a.yaxis.set_major_locator(MaxNLocator(3))
        if ri == len(ROWS) - 1 or ri == 2: a.set_xlabel(f"East [{u}]")
        if ci in (0, 2): a.set_ylabel(f"North [{u}]")
        t2 = f"median {r['ang_med']:.1f}°"
        if partial:
            kind, n = steps[f"{start}_{resp}_{opt}"]; note = f"L-BFGS {n}/20" if kind == "lbfgs" else f"step {n:,}"
            t2 += f"  ({note})"; unfinished.append(f"{name}, {start}, {resp}, {opt}: {note}")
            for sp in a.spines.values(): sp.set_color("red"); sp.set_linewidth(2.6)
        head = (f"{name}, {'centre' if start == 'center' else 'uniform grid'} start\n" if ri == 0 else "")
        a.set_title(f"{head}1°: {100*r['all_1']:.1f}%  5°: {100*r['all_5']:.1f}%\n{t2}")
    sub.supxlabel(rlab, fontsize=13, fontweight="bold")
fig.savefig(f"{OUT}/opt_layouts.pdf", dpi=170); fig.savefig(f"{OUT}/opt_layouts.png", dpi=90)
print(len(unfinished), "unfinished"); print("\n".join(unfinished))
