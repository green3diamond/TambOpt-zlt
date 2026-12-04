"""Run 22: the angle table of score_layouts_angles.py from hit dumps (score_all.py RECO=dump) and per-shower fit angles
(<method dir>/<layout>.npz with a, as ana_fit_hits.py / score_variant_hits.py --ps): utility (run 22's swgo_trigger,
step trigger on the dumped expected counts, lambda 0), trigger share (>= 3 hits: count >= 1 and timed) and the share of
all showers that trigger and are reconstructed within theta; per method one table, plus the share of triggered.

    python anac8_table.py <hits dir> <layout,...> label=<method dir> ... [--poisson <seed>]
The trigger column uses the fit's own hit count when its npz has one (ana_fit_hits.py nhit, e.g. with --bg).
--poisson <seed>: hits from Poisson counts (the draws of ana_fit_hits.py --poisson <seed>); the trigger term of the
utility stays on the expected counts (as Stage 4).
"""
import os, sys
import numpy as np, torch

HD, LAY = sys.argv[1], sys.argv[2].split(",")
POIS = int(sys.argv[sys.argv.index("--poisson") + 1]) if "--poisson" in sys.argv else None
MET = [a.split("=", 1) for a in sys.argv[3:] if "=" in a]
TH = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
SC, THETA, WIDTH, SLOPE, MU0, KSTEP = 30.0, 0.25, 0.1, 10.0, 1.0, 2.5
sig = lambda x: 1.0 / (1.0 + np.exp(-x))
D = {}
for k in LAY:
    H = torch.load(f"{HD}/{k}.pt", map_location="cpu", weights_only=False)
    mu = H["n"].double().numpy(); hit = H["hit"].numpy().astype(bool)
    if POIS is not None:
        g = torch.Generator().manual_seed(POIS)
        hit = ((torch.poisson(H["n"].clamp(min=0).double(), generator=g) >= 1) & (H["t"] > 0)).numpy()
    X = H["X"].numpy(); x, y = X[:, 0], X[:, 1]
    D[k] = dict(rb=sig(5.0 * (sig(SLOPE * (mu - MU0)).sum(1) - KSTEP)), nh=hit.sum(1),
                rms=float(np.sqrt(((x - x.mean()) ** 2 + (y - y.mean()) ** 2).mean())))
for lab, d in MET:
    rows = []
    for k in LAY:
        z = np.load(f"{d}/{k}.npz"); a = z["a"].astype(np.float64); r = D[k]
        tr = (z["nhit"] >= 3) if "nhit" in z else (r["nh"] >= 3)     # the fit's own hits (ana_fit_hits.py, e.g. with background)
        a = np.where(np.isfinite(a), a, 180.0)
        U = SC * np.mean(r["rb"] * sig((THETA - a) / WIDTH))
        rows.append((k, r["rms"], U, tr, a))
    N = len(rows[0][4])
    print(f"\n### {lab}: utility and reconstructability, {N} CORSIKA showers, hits from {'Poisson' if POIS is not None else 'expected'} counts\n")
    print("| Layout | rms radius [m] | Utility | Triggered [%] | " + " | ".join(f"Within {t:g} deg [%]" for t in TH) + " | Median angle of triggered [deg] |")
    print("|---|---|---|---|" + "---|" * len(TH) + "---|")
    for k, rms, U, tr, a in rows:
        print(f"| {k} | {rms:.0f} | {U:.3f} | {100 * tr.mean():.1f} | " + " | ".join(f"{100 * (tr & (a < t)).mean():.2f}" for t in TH)
              + f" | {np.median(a[tr]):.2f} |")
    print(f"\n{lab}, as share of the triggered showers [%]:\n")
    print("| Layout | " + " | ".join(f"{t:g} deg" for t in TH) + " |"); print("|---|" + "---|" * len(TH))
    for k, rms, U, tr, a in rows:
        print(f"| {k} | " + " | ".join(f"{100 * (tr & (a < t)).sum() / max(tr.sum(), 1):.1f}" for t in TH) + " |")
