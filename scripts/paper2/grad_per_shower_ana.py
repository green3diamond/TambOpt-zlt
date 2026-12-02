"""Evaluate two remedies for noisy layout gradients from the per-shower gradients of grad_per_shower.py (markdown).

Per start layout, two disjoint batches A and B of showers. The batch gradient is the mean of the per-shower gradients;
a usable gradient is one the two batches agree on. Variants:
  base        the gradient as it is
  clip s k    each shower's gradient clipped to k x the median per-shower norm
  clip c k    each sub-batch of 8 showers (their mean) clipped to k x the median sub-batch norm
  clip p q    each shower's gradient clipped to the q-th percentile of the per-shower norms; clip cp q: per sub-batch
  cut <rule>  showers whose seed fit matches the rule take the gradient with the seed detached
              (rv_plane_seed.SEED_CUT): disc < t (0 < disc), cond < t, mid < t, nuse <= 3, all
Columns: gradient norm of A and B, cosine between them, share of coordinates with the same sign, median per-detector
cosine, share of showers changed, and against the trigger-only gradient of A: cosine and the norm ratio.

    python grad_per_shower_ana.py <dir with ps_<start>_{A,B}.npz> [start ...]
"""
import os, sys
import numpy as np

D = sys.argv[1]; STARTS = sys.argv[2:] or ["grid", "center"]


def load(f):
    z = dict(np.load(f)); bad = ~(np.isfinite(z["g_full"]).all(1) & np.isfinite(z["g_cut"]).all(1))
    z["g_full"] = np.where(bad[:, None], 0.0, z["g_full"]).astype(np.float64)
    z["g_cut"] = np.where(bad[:, None], 0.0, z["g_cut"]).astype(np.float64); z["bad"] = bad
    return z


def cmp(x, y):
    nd = len(x) // 2; X, Y = x.reshape(2, nd).T, y.reshape(2, nd).T
    nx, ny = np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1); ok = (nx > 0) & (ny > 0)
    pd = (X[ok] * Y[ok]).sum(1) / (nx[ok] * ny[ok])
    return (float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-300)), float(np.mean(np.sign(x) == np.sign(y))),
            float(np.median(pd)) if len(pd) else float("nan"))


def clip_rows(g, k):
    n = np.linalg.norm(g, axis=1); ref = np.median(n[n > 0]) if (n > 0).any() else 1.0
    s = np.minimum(1.0, k * ref / np.maximum(n, 1e-300))
    return g * s[:, None], float(np.mean(s < 1))


def clip_pct(g, q):
    """each row clipped to the q-th percentile of the row norms"""
    n = np.linalg.norm(g, axis=1); ref = max(np.percentile(n, q), 1e-300)
    s = np.minimum(1.0, ref / np.maximum(n, 1e-300))
    return g * s[:, None], float(np.mean(s < 1))


def chunks(g, m=8):
    n = (len(g) // m) * m
    return g[:n].reshape(-1, m, g.shape[1]).mean(1)


def flag(z, rule):
    if rule == "all":
        return np.ones(len(z["a"]), bool)
    k, t = rule.split("<")
    if k == "disc":
        return (z["disc"] > 0) & (z["disc"] < float(t))
    if k == "nuse":
        return z["nuse"] <= float(t.lstrip("="))
    return z[k] < float(t)


def variant(z, spec):
    """(batch gradient, share of showers changed)"""
    g, ch = z["g_full"], 0.0
    for part in spec.split(" + "):
        w = part.split()
        if w[0] == "cut":
            f = flag(z, w[1]); g = np.where(f[:, None], z["g_cut"], g); ch = max(ch, float(f.mean()))
        elif w[0] == "clip" and w[1] == "s":
            g, c = clip_rows(g, float(w[2])); ch = max(ch, c)
        elif w[0] == "clip" and w[1] == "p":
            g, c = clip_pct(g, float(w[2])); ch = max(ch, c)
        elif w[0] == "clip" and w[1] == "cp":
            g, c = clip_pct(chunks(g), float(w[2])); ch = max(ch, c)
        elif w[0] == "clip" and w[1] == "c":
            g, c = clip_rows(chunks(g), float(w[2])); ch = max(ch, c)
    return g.mean(0), ch


SPECS = ["base", "clip p 80", "clip p 90", "clip p 95", "clip p 99", "clip p 99.9", "clip cp 80", "clip cp 90", "clip cp 95",
         "clip cp 99", "cut disc<0.05 + clip p 95", "cut disc<0.05 + clip p 99", "cut disc<0.2 + clip p 99",
         "clip s 3", "clip s 10", "clip s 30", "clip s 100", "clip c 3", "clip c 10", "clip c 30",
         "cut all", "cut disc<0.01", "cut disc<0.05", "cut disc<0.2", "cut cond<1e-6", "cut cond<1e-5", "cut cond<1e-4",
         "cut cond<1e-3", "cut mid<1e-3", "cut mid<1e-2", "cut mid<1e-1", "cut nuse<=3",
         "cut disc<0.05 + clip s 10", "cut cond<1e-4 + clip s 10", "cut all + clip s 10"]
for st in STARTS:
    PRE = os.environ.get("PS_PREFIX", "ps"); fa, fb = f"{D}/{PRE}_{st}_A.npz", f"{D}/{PRE}_{st}_B.npz"
    if not (os.path.exists(fa) and os.path.exists(fb)):
        print(f"\n({st}: files missing)"); continue
    A, B = load(fa), load(fb); gt = A.get("g_trig")
    n = np.linalg.norm(A["g_full"], axis=1); o = np.argsort(-n); top = o[:max(len(n) // 100, 1)]
    print(f"\n### Start {st}: {len(n)} + {len(B['a'])} showers, triggered {100 * A['trig'].mean():.1f} %, "
          f"non-finite {int(A['bad'].sum())} + {int(B['bad'].sum())}\n")
    print(f"- Per-shower gradient norm: median {np.median(n):.3g}, 99 % {np.percentile(n, 99):.3g}, max {n.max():.3g}; "
          f"the top 1 % of showers carry {100 * (n[top] ** 2).sum() / (n ** 2).sum():.1f} % of the summed squared norm, "
          f"the top 10 showers {100 * (n[o[:10]] ** 2).sum() / (n ** 2).sum():.1f} %. Percentiles 50 / 80 / 90 / 95 / 99 / 99.9: "
          + " / ".join(f"{np.percentile(n, q):.2g}" for q in (50, 80, 90, 95, 99, 99.9)) + f"; share with norm > 1e-6: {100 * np.mean(n > 1e-6):.1f} %.")
    tr = A["trig"]
    for k in ("disc", "cond", "mid", "nuse", "a", "rb"):
        print(f"- {k}: median of the top 1 % {np.median(A[k][top]):.3g}; of all triggered {np.median(A[k][tr]):.3g}; "
              f"of all {np.median(A[k]):.3g}")
    print(f"- Top 1 %: triggered {100 * tr[top].mean():.0f} %, 0 < disc < 0.05 {100 * ((A['disc'][top] > 0) & (A['disc'][top] < 0.05)).mean():.0f} %, "
          f"cond < 1e-4 {100 * (A['cond'][top] < 1e-4).mean():.0f} %, nuse <= 3 {100 * (A['nuse'][top] <= 3).mean():.0f} %")
    print("\n| Variant | \\|g\\| A | \\|g\\| B | cos(A, B) | same sign [%] | per-detector cos | showers changed [%] | cos to trigger-only | \\|trigger-only\\| / \\|g\\| |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sp in SPECS:
        (ga, ca), (gb, _) = variant(A, sp), variant(B, sp)
        c, s, p = cmp(ga, gb)
        tc = f"{cmp(ga, gt.astype(np.float64))[0]:.2f} | {np.linalg.norm(gt) / max(np.linalg.norm(ga), 1e-300):.2g}" if gt is not None else "n/a | n/a"
        print(f"| {sp} | {np.linalg.norm(ga):.3g} | {np.linalg.norm(gb):.3g} | {c:.2f} | {100 * s:.0f} | {p:.2f} | {100 * ca:.1f} | {tc} |")
