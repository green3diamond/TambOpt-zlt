"""Run 22b tests: start, best and last layout of the four 200-step runs and the best after the L-BFGS stage (_lbfgs folders)
on the optimizer's allowed region -> b200_layouts.png; saves the best layouts as b200_<start>.pt and lbfgs_<start>.pt"""
import sys, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/n/home05/zdimitrov/tambo/TambOpt"; sys.path.insert(0, R)
import modules.constants as C
from modules.geometry.mountain import load_tr_mountain
from modules.geometry import placement as P
O = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/"
F = O + "detector_optimization_v6/21_malata_symbolic/test_v6_run_04_optimize_lbfgs_kernel_run22b_bnd20_revert_clip75_lr10_%s_b5120/opt_state.pt"
S = {"best": O + "tmp_rings/run22/center_best50.pt", "grid": O + "tmp_rings/optres/malata_start_grid.pt", "center": O + "tmp_rings/optres/malata_start_center.pt", "ugrid": O + "detector_optimization_v6/21_malata_symbolic/diagnostics/paper1/ugrid.pt"}
NAME = {"best": "Step-50 cluster start", "grid": "Grid start", "center": "Centre start", "ugrid": "Uniform grid start"}
m = load_tr_mountain(C.GEOMETRY_PATH_RESOLVED, C.GEOMETRY_GROUP, C.DET_KEY, east_entry=C.EAST_ENTRY, layer_east_dx=C.LAYER_EAST_DX, n_planes=C.N_PLANES)
cen = np.asarray(m.centroids_ENU); cE, cN = cen[:, 0], cen[:, 1]; gap = float(P._ne_max_gap(m))
gx, gy = np.meshgrid(np.arange(cE.min() - 120, cE.max() + 120, 5.0), np.arange(cN.min() - 120, cN.max() + 120, 5.0))
dist = np.sqrt(((gx[..., None] - cE) ** 2 + (gy[..., None] - cN) ** 2).min(-1))
rms = lambda x, y: np.sqrt(((x - x.mean()) ** 2 + (y - y.mean()) ** 2).mean())
fig, ax = plt.subplots(4, 4, figsize=(21, 22), layout="constrained")
for r, st in enumerate(("best", "center", "grid", "ugrid")):
    s = torch.load(F % st, map_location="cpu", weights_only=False); f0 = torch.load(S[st], map_location="cpu")
    sl = s["score_log"]; ub = max(sl, key=lambda d: d["U_score"]); ul = sl[-1]
    cur = [np.asarray(v.detach() if hasattr(v, "detach") else v, float).ravel() for v in s["xy"].values()]
    L = ((f"start (U = {sl[0]['U_score']:.2f})", np.asarray(f0["x"], float), np.asarray(f0["y"], float), "0.15"),
         (f"best, step {ub['epoch']} (U = {ub['U_score']:.2f})", np.asarray(s["best_x"], float), np.asarray(s["best_y"], float), "tab:blue"),
         (f"last, step {s['epoch']} (U = {ul['U_score']:.2f})", cur[0], cur[1], "tab:red"))
    lb = torch.load(F.replace("_b5120/opt_state.pt", "_b5120_lbfgs/lbfgs_state.pt") % st, map_location="cpu", weights_only=False)
    L = L + ((f"after L-BFGS (U = {float(lb['best_u']):.2f})", np.asarray(lb["best_x"], float), np.asarray(lb["best_y"], float), "tab:green"),)
    torch.save(dict(x=torch.tensor(L[3][1]).float(), y=torch.tensor(L[3][2]).float()), O + f"tmp_rings/run22/lbfgs_{st}.pt")
    torch.save(dict(x=torch.tensor(L[1][1]).float(), y=torch.tensor(L[1][2]).float()), O + f"tmp_rings/run22/b200_{st}.pt")
    for c, (t, x, y, col) in enumerate(L):
        a = ax[r, c]
        a.contourf(gx, gy, dist, levels=[0, gap], colors=["0.93"], zorder=0); a.contour(gx, gy, dist, levels=[gap], colors="0.5", linewidths=0.8)
        a.scatter(cE, cN, s=3, color="0.7", lw=0, rasterized=True); a.scatter(x, y, s=16, color=col, lw=0, zorder=3)
        a.set_title(f"{NAME[st]}: {t}\nrms radius {rms(x, y):.0f} m", fontsize=11); a.set_aspect("equal")
        a.set_xlim(gx.min(), gx.max()); a.set_ylim(gy.min(), gy.max()); a.set_xlabel("East [m]"); a.set_ylabel("North [m]")
fig.suptitle("Run 22 with revert-to-best and hit-boundary term (b = 20 m), 200 steps; first, best and last layout, and best after 10 L-BFGS chunks; grey: region the optimizer allows", fontsize=13)
fig.savefig(O + "tmp_rings/run22/b200_layouts.png", dpi=100); print("ok")
