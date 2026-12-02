"""Decay locations (top + side view) for Malata (run 20) and the 12 km plane (run 19): figures/results/decay_locations.pdf.
Ported from tmp_rings/optres/plot_sites.py (decay part), larger fonts.

    python scripts/paper2/plot_decay_locations.py <out dir>
"""
import matplotlib.ticker, os, sys
OUT = sys.argv[1]
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
D = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/sites/"
sites = (("Malata", np.load(D + "malata.npz"), 1e3, "km"), ("12 km plane", np.load(D + "plane.npz"), 1e3, "km"))
plt.rcParams.update({"font.size": 16, "axes.labelsize": 18, "axes.titlesize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15})
rng = np.random.default_rng(0)

# decay locations: one row, Malata top | side, 12 km plane top | side
fig, axs = plt.subplots(1, 4, figsize=(20, 5.6), constrained_layout=True)
for r, (name, Z, sc, u) in enumerate(sites):
    pos, d, tris = Z["pos"], Z["d"], Z["tris"]
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    L = 4000.0 if name == "Malata" else np.percentile(np.abs(pos[:, :2]), 99.5)
    idx = np.flatnonzero((np.abs(pos[:, 0]) <= L) & (np.abs(pos[:, 1]) <= L))
    pts = rng.choice(idx, min(3000, idx.size), replace=False); arr = rng.choice(idx, min(250, idx.size), replace=False)
    for c, (i, j, xl, yl, t) in enumerate(((0, 1, "East", "North", "top view"), (1, 2, "North", "Up", "side view"))):
        a = axs[2 * r + c]; X, Y = pos[:, i] / sc, pos[:, j] / sc
        a.scatter(X[pts], Y[pts], s=2, color="0.6", alpha=0.3, lw=0, label="decay points", rasterized=True)
        h = np.hypot(d[arr, i], d[arr, j]) + 1e-9
        a.quiver(X[arr], Y[arr], d[arr, i] / h, d[arr, j] / h, color="tab:blue", scale=40, width=0.003, headwidth=4,
                 label="tau direction")
        a.add_patch(Rectangle((lo[i] / sc, lo[j] / sc), (hi[i] - lo[i]) / sc, (hi[j] - lo[j]) / sc, fill=False,
                              edgecolor="r", lw=1.6, label="detector region"))
        a.set_xlabel(f"{xl} [{u}]"); a.set_ylabel(f"{yl} [{u}]"); a.set_title(f"{name}, {t}")
        xs = np.r_[X[pts], lo[i] / sc, hi[i] / sc]; ys = np.r_[Y[pts], lo[j] / sc, hi[j] / sc]
        px, py = 0.04 * np.ptp(xs), 0.04 * np.ptp(ys)
        a.set_xlim(xs.min() - px, xs.max() + px); a.set_ylim(ys.min() - py, ys.max() + py)
        if c == 0: a.set_aspect("equal")
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
from matplotlib.lines import Line2D
h, l = axs[0].get_legend_handles_labels()
h[0] = Line2D([], [], marker="o", ls="", color="0.55", markersize=7)
fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=16, frameon=False)
fig.savefig(f"{OUT}/decay_locations.pdf"); fig.savefig(f"{OUT}/decay_locations.png", dpi=150); print("ok")

