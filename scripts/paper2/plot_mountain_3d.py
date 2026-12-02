"""3-D detector regions with the uniform grid layout (100 detectors), Malata (left) and the 12 km plane (right):
figures/results/mountain_3d.pdf. Mesh coloured by height (terrain); detectors in the purple of the pipeline schematic
(TikZ detpurple B026FF, edge 4B0A73) so they stand apart from the mesh.
Inputs: tmp_rings/sites/{malata,plane,ugrid_malata,ugrid_plane}.npz (from tmp_rings/optres/plot_mountain.py).

    python scripts/paper2/plot_mountain_3d.py --out <overleaf clone>
"""
import argparse, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--sites", default="/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/sites/")
A = ap.parse_args()
D = A.sites
DET = dict(s=26, color="#b026ff", edgecolors="#4b0a73", linewidths=0.5, marker="^", depthshade=False)
sites = (("Malata", np.load(D + "malata.npz")["tris"], np.load(D + "ugrid_malata.npz"), 1e3, "km"),
         ("12 km plane", np.load(D + "plane.npz")["tris"], np.load(D + "ugrid_plane.npz"), 1e3, "km"))
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13})
fig = plt.figure(figsize=(12.5, 5.6))
fig.subplots_adjust(left=0.0, right=0.955, top=0.93, bottom=0.09, wspace=0.14)
for k, (name, tris, G, sc, u) in enumerate(sites):
    a = fig.add_subplot(1, 2, k + 1, projection="3d", computed_zorder=False)
    tris = tris / sc; up = tris[:, :, 2].mean(1)
    nrm = matplotlib.colors.Normalize(up.min(), up.max())
    pc = Poly3DCollection(tris, facecolors=matplotlib.cm.terrain(nrm(up)), edgecolors="0.6" if len(tris) < 2000 else "none",
                          linewidths=0.12, alpha=0.55, zorder=1)
    pc.set_rasterized(len(tris) >= 2000); a.add_collection3d(pc)
    a.scatter(G["gE"] / sc, G["gN"] / sc, G["gU"] / sc + 5 / sc, label="uniform grid layout", zorder=5, **DET)
    a.set_xlim(tris[..., 0].min(), tris[..., 0].max()); a.set_ylim(tris[..., 1].min(), tris[..., 1].max())
    a.set_zlim(tris[..., 2].min(), tris[..., 2].max())
    a.set_box_aspect((np.ptp(tris[..., 0]), np.ptp(tris[..., 1]), np.ptp(tris[..., 2])))
    for ax_ in (a.xaxis, a.yaxis, a.zaxis): ax_.set_major_locator(MaxNLocator(4))
    a.tick_params(axis="both", labelsize=10.5, pad=2)
    a.set_xlabel(f"East [{u}]", labelpad=14); a.set_ylabel(f"North [{u}]", labelpad=16)
    a.set_zlabel(f"Up [{u}]", labelpad=(12 if k == 0 else 6))
    a.set_title(name); a.view_init(elev=28, azim=-60)
    if k == 0: handle = a.get_legend_handles_labels()
fig.legend(*handle, loc="lower center", ncol=1, fontsize=12, markerscale=1.4, frameon=False)
os.makedirs(f"{A.out}/figures/results", exist_ok=True)
fig.savefig(f"{A.out}/figures/results/mountain_3d.pdf", dpi=200); fig.savefig(f"{A.out}/figures/results/mountain_3d.png", dpi=150); print("ok")
