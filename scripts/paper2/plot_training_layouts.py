"""Training layout samples (detector response and reconstruction training), 12 km plane and Malata side by side:
3 rows x 4 columns, each row two strategies, each as (12 km plane | Malata). Detectors in the purple of the pipeline
schematic (TikZ detpurple B026FF, edge 4B0A73); mesh points grey.
Inputs: tmp_rings/zoo/zoo_{plane,malata}.npz (dump_zoo.py; Malata disk from regen_disk.py).

    python scripts/paper2/plot_training_layouts.py <out.pdf> [zoo dir]
"""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

Z = sys.argv[2] if len(sys.argv) > 2 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/zoo"
P, M = np.load(f"{Z}/zoo_plane.npz"), np.load(f"{Z}/zoo_malata.npz")
LAY = [("center_gauss800", "centre Gaussian, $\\sigma$ = {s}"), ("uniform_random_a", "uniform random"),
       ("latin_hypercube_a", "Latin hypercube"), ("clusters_a", "clusters"), ("disk_a", "disk"),
       ("grid_patch_a", "grid patch")]
SITES = ((P, 1e3, "km", "12 km plane"), (M, 1.0, "m", "Malata"))
plt.rcParams.update({"font.size": 11, "axes.titlesize": 10.5, "axes.labelsize": 11})
fig, ax = plt.subplots(3, 4, figsize=(13.2, 7.6), constrained_layout=True,
                       gridspec_kw={"width_ratios": [1.4, 1, 1.4, 1]})
for k, (name, lab) in enumerate(LAY):
    r = k // 2
    for c, (D, sc, unit, site) in enumerate(SITES):
        a = ax[r, 2 * (k % 2) + c]
        a.scatter(D["mE"] / sc, D["mN"] / sc, s=(1.2 if c == 0 else 5), color=("0.6" if c == 0 else "0.55"), lw=0,
                  zorder=0, rasterized=True)
        a.scatter(D[name][0] / sc, D[name][1] / sc, s=11, color="#b026ff", edgecolors="#4b0a73", linewidths=0.3,
                  zorder=2)
        a.set_aspect("equal"); a.set_xlim(D["mE"].min() / sc, D["mE"].max() / sc)
        a.set_ylim(D["mN"].min() / sc, D["mN"].max() / sc)
        s = float(D[name + "_sigma"]); a.set_title(f"{site}: " + lab.format(s=f"{s:.0f} m"))
        if r == 2: a.set_xlabel(f"East [{unit}]")
        a.set_ylabel(f"North [{unit}]")
fig.savefig(sys.argv[1], dpi=300); fig.savefig(sys.argv[1].replace(".pdf", ".png"), dpi=150); print("wrote", sys.argv[1])
