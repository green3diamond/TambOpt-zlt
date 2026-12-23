"""Run 22: does the gradient at a layout push the detectors outwards? Per-shower gradients of grad_per_shower.py
(g = d(-U)/d positions, so the step direction is -g). Variants: unclipped mean, per-shower clip at the p-th percentile
of the active showers (U > 1e-6; the optimizer's --clip-shower-pct), trigger-only batch gradient.
Columns: |g|; cos(A, B); expansion cosine = (-g) . R / (|g| |R|), R = detector positions relative to the layout's
centroid (+1 = pure scaling up, -1 = pure contraction); share of detectors whose step points outwards;
mean outward step per unit learning rate [m].
    python outward.py <layout.pt> <prefix of _A.npz/_B.npz>"""
import sys, numpy as np, torch
L = torch.load(sys.argv[1], map_location="cpu"); x, y = np.asarray(L["x"], float), np.asarray(L["y"], float)
R = np.stack([x - x.mean(), y - y.mean()], 1); rn = np.linalg.norm(R, axis=1); Rh = R / rn[:, None]
Z = [dict(np.load(f"{sys.argv[2]}_{k}.npz")) for k in "AB"]
print(f"layout: rms radius {np.sqrt((rn ** 2).mean()):.0f} m; showers {[len(z['U']) for z in Z]}; mean U {[round(float(z['U'].mean()), 3) for z in Z]}; "
      f"active {[round(100 * float((z['U'] > 1e-6).mean()), 1) for z in Z]} %")


def clipped(z, p):
    g = np.nan_to_num(z["g_full"].astype(np.float64)); n = np.linalg.norm(g, axis=1); act = z["U"] > 1e-6
    if p is None: return g.mean(0)
    ref = np.percentile(n[act], p); s = np.minimum(1, ref / np.maximum(n, 1e-300)); return (g * s[:, None]).mean(0)


def row(name, ga, gb):
    out = []
    for g in (ga, gb):
        S = -g.reshape(2, -1).T; rad = (S * Rh).sum(1)
        out.append((np.linalg.norm(g), float((S * R).sum() / (np.linalg.norm(S) * np.linalg.norm(R))), 100 * float((rad > 0).mean()), float(rad.mean())))
    c = float(ga @ gb / (np.linalg.norm(ga) * np.linalg.norm(gb)))
    print(f"| {name} | {out[0][0]:.3g} / {out[1][0]:.3g} | {c:.2f} | {out[0][1]:+.2f} / {out[1][1]:+.2f} | {out[0][2]:.0f} / {out[1][2]:.0f} | {out[0][3]:+.2g} / {out[1][3]:+.2g} |")


print("\n| Gradient | \\|g\\| A / B | cos(A, B) | expansion cosine A / B | detectors stepping outwards [%] | mean outward step per unit lr |\n|---|---|---|---|---|---|")
row("trigger only", *[z["g_trig"].astype(np.float64) for z in Z])
row("unclipped", *[clipped(z, None) for z in Z])
for p in (50, 75, 90, 99):
    row(f"clipped at {p} % of active", *[clipped(z, p) for z in Z])
gs = [clipped(z, 75) for z in Z]; gt = [z["g_trig"].astype(np.float64) for z in Z]
print("\ncos(clipped 75, trigger only):", [round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 2) for a, b in zip(gs, gt)])
