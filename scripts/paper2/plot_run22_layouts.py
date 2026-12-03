"""Run 22: start, best and current layout of the grid and the centre run, from opt_state.pt -> layouts_now.png"""
import numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/"
R = O + "detector_optimization_v6/21_malata_symbolic/test_v6_run_04_optimize_lbfgs_kernel_run22_reconB_hit3_th0p25_nearsoft5_clip75_lr10_%s_b5120/opt_state.pt"
tris = np.load(O + "tmp_rings/sites/malata.npz")["tris"]; cE, cN = tris[:, :, 0].mean(1), tris[:, :, 1].mean(1)
fig, ax = plt.subplots(2, 3, figsize=(15, 9.5), layout="constrained")
for r, st in enumerate(("grid", "center")):
    s = torch.load(R % st, map_location="cpu", weights_only=False)
    sn = s["snaps"]; sl = s["score_log"]
    print(st, "epoch", s["epoch"], "best", s["best_u"], "snaps", type(sn), (list(sn.keys())[:5] if isinstance(sn, dict) else len(sn)),
          "score_log", sl[:3] if isinstance(sl, list) else type(sl), "xy keys", list(s["xy"].keys()))
    cur = [np.asarray(v) for v in s["xy"].values()]
    f0 = torch.load(O + f"tmp_rings/optres/malata_start_{st}.pt", map_location="cpu"); fx, fy = np.asarray(f0["x"]), np.asarray(f0["y"])
    for c, (t, x, y) in enumerate((("start", fx, fy), (f"best so far (U = {float(s['best_u']):.2f})", np.asarray(s["best_x"]), np.asarray(s["best_y"])),
                                   (f"current (step {s['epoch']})", cur[0], cur[1]))):
        a = ax[r, c]; a.scatter(cE, cN, s=4, color="0.75", lw=0, rasterized=True)
        a.scatter(x, y, s=14, color="tab:blue" if c else "0.2", lw=0); a.set_aspect("equal")
        a.set_title(f"{'Grid' if st == 'grid' else 'Centre'} start: {t}"); a.set_xlabel("East [m]"); a.set_ylabel("North [m]")
fig.savefig(O + "tmp_rings/run22/layouts_now.png", dpi=110)
