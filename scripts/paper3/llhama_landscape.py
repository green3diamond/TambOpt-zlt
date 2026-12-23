"""LlhamaFit v1 (modules/optimize/analytic_reco.py, TAMBOPT_ANA_MODEL=llhama) on the CORSIKA 8 table of landscape.py: the
"shift all" and "remove detectors" tests with the analytical reconstruction. Same hits (>= 1 expected particle and a
time), local plane, batches of 32 and utility as scripts/paper2/ana_fit_hits.py + anac8_table.py. On CPU.

    llhama_landscape.py fit <i/n>      layouts i, i + n, ... -> llhama/<name>.npz (finished ones are skipped)
    llhama_landscape.py collect        check against doc 10, then llhama.npz with the scores of all layouts
    llhama_landscape.py nfit <i/n>     the same layouts with Poisson counts, without and with 1 us of cosmic background and
                                       the kNN 2-of-3 gate -> llhama_noise/<mode>_<name>_<draw>.npz; noise as ana_fit_hits.py
                                       --poisson 7 --bg 1000 (draw 0 = its seeds), hits and counts as drawn, trigger term expected
    llhama_landscape.py ncollect       hits and scores of draw 0 against the run 22 files, then llhama_noise.npz
"""
import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import landscape as L
from modules.optimize import analytic_reco as AR
assert AR.LL, "set TAMBOPT_ANA_MODEL=llhama"
D = f"{L.OUT}/llhama"; os.makedirs(D, exist_ok=True)
# The fit (float32, L-BFGS line search shared by 32 showers) is not reproducible below about 0.05 in U: on the run 22 hit files
# themselves, changing the times by 1e-7 .. 3e-7 (relative) moves U from 0.762 to 0.710 (ugrid) and 1.130 to 1.173 (center).
TOL = 0.06
DOC10 = dict(b200_ugrid=0.764, b200_center=1.126)
LEFT = (80, 60, 40, 20)


def layouts():
    P = L.load_positions(); Q = {f"b200_{s}": L.cols(P, f"b200_{s}") for s in L.STARTS}
    for s in L.STARTS:
        lay = L.cols(P, f"lay_{s}"); Q[f"{s}_opt"] = lay; S = L.cols(P, f"shift_{s}").reshape(7, 7, -1)
        Q.update({f"{s}_shift_{i}{j}": S[i, j] for i in range(7) for j in range(7) if (i, j) != (3, 3)})
        z = np.load(f"{L.OUT}/eval_{s}.npz")
        for o in ("least", "most", *(f"random{r}" for r in range(5))):
            Q.update({f"{s}_{o}_{n}": np.setdiff1d(lay, lay[z[f"order_{o}"][:100 - n]]) for n in LEFT})
    return P, Q


class Showers:
    """the CORSIKA 8 table, and the fit of one layout on given hits"""
    def __init__(self, P):
        L.check_settings("c8", False); self.P = P
        self.B = [np.load(f"{L.OUT}/c8/b{b:03d}.npy", mmap_mode="r") for b in range(-(-len(P["xy"]) // L.BLOCK))]
        self.d0 = torch.nn.functional.normalize(torch.as_tensor(np.load(f"{L.OUT}/c8/prim.npy"))[:, :3], dim=-1)

    def signal(self, c):
        """time [us] and expected count of the columns c"""
        T, mu = (torch.as_tensor(np.stack([self.B[q // L.BLOCK][ch][:, q % L.BLOCK] for q in c], 1)) for ch in (3, 4))
        return torch.expm1(T.clamp(min=0)), mu

    def fit(self, c, t, n, hit, mu):
        """angle [deg] (180: no fit) and utility per shower; n: the counts the fit reads, mu: those of the trigger term"""
        srf = L.surface; h = 5.0; x, y = torch.as_tensor(self.P["xy"][c]).to(L.dev).T
        dE = (srf(y, x + h) - srf(y, x - h)) / (2 * h); dN = (srf(y + h, x) - srf(y - h, x)) / (2 * h)
        nrm = torch.nn.functional.normalize(torch.stack([-dE, -dN, torch.ones_like(dE)], -1), dim=-1).cpu()
        X = torch.stack([x, y, srf(y, x)], -1).cpu(); a = []
        for lo in range(0, len(t), 32):
            s = slice(lo, lo + 32); m = len(t[s])
            r = AR.RUNS["v1"](X[None].expand(m, -1, -1), t[s], n[s], hit[s], AR.local_plane_normal(nrm[None].expand(m, -1, -1), hit[s]))
            g = torch.rad2deg(torch.arccos((r["dir"] * self.d0[s]).sum(-1).clamp(-1, 1)))
            a.append(torch.where(r["valid"], g, torch.full_like(g, 180.0)))
        a = torch.nan_to_num(torch.cat(a), nan=180.0).double()
        rb = torch.sigmoid(5 * (torch.sigmoid(10 * (mu.double() - 1)).sum(1) - 2.5)); return a, 30 * rb * torch.sigmoid((0.25 - a) / 0.1)


def save(f, **k):
    tmp = f"{os.path.dirname(f)}/tmp_{os.path.basename(f)}"; np.savez(tmp, **k); os.replace(tmp, f)


def fit(i, n):
    P, Q = layouts(); todo = [k for k in list(Q)[i::n] if not os.path.exists(f"{D}/{k}.npz")]
    if not todo:
        return
    S = Showers(P)
    for k in todo:
        t0 = time.time(); t, mu = S.signal(Q[k]); hit = (mu >= 1) & (t > 0); a, u = S.fit(Q[k], t, mu, hit, mu)
        save(f"{D}/{k}.npz", a=a.numpy(), u=u.numpy(), nh=hit.sum(1).numpy()); L.log(f"{k}: U {float(u.mean()):.3f}, {time.time() - t0:.0f}s")


# ── with noise ───────────────────────────────────────────────────────────────
DN = f"{L.OUT}/llhama_noise"; W = 1000.0
T22 = L.T22
REF = dict(poisson=f"{T22}/anac8lb/llhama_v1_poisson", bg1us=f"{T22}/bg/llhama_bg1000")
DOC10N = dict(poisson=dict(ugrid=0.259, center=0.346), bg1us=dict(ugrid=0.239, center=0.341))


def jobs(Q):
    """(mode, layout, draw): 16 draws of the optimum (every difference uses it), 2 per shift and random order, 4 per ranked order"""
    nd = lambda k: 16 if k.endswith("_opt") else 2 if "_shift_" in k or "_random" in k else 4
    return [(m, k, d) for d in range(16) for m in REF for k in Q if not k.startswith("b200") and d < nd(k)]


def noisy_hits(t, mu, keep, xy, mode, d):
    """times, counts, hits of the detectors keep (columns of the 100-detector layout: a detector has the same draw in all
    removal steps), after the noise of ana_fit_hits.py"""
    from modules.optimize.background import RATE_PER_M2_NS, AREA_M2, knn_pairs
    g = torch.Generator().manual_seed(7 + 100 * d); n = torch.poisson(mu.clamp(min=0).double(), generator=g)
    g = torch.Generator().manual_seed(11 + 100 * d)
    Nb = torch.poisson(torch.full(t.shape, AREA_M2 * RATE_PER_M2_NS * W, dtype=torch.float64), generator=g)
    u = torch.rand(t.shape, generator=g, dtype=torch.float64)
    t, n, Nb, u = (v[:, keep] for v in (t.double(), n, Nb, u)); hit = (n >= 1) & (t > 0)
    if mode == "bg1us":
        tf = torch.where(hit, t, torch.full_like(t, float("inf"))).min(1).values
        tf = torch.where(torch.isfinite(tf), tf, torch.full_like(tf, 27.7))[:, None]
        tb = (tf - W / 2000 + W / 1000 * (1 - u.pow(1 / Nb.clamp(min=1)))).clamp(min=1e-6); hb = Nb > 0
        t = torch.where(hb, torch.where(hit, torch.minimum(t, tb), tb), torch.where(hit, t, torch.zeros_like(t))); n = n + Nb; hit = hit | hb
        nn = knn_pairs(xy[:, 0].double(), xy[:, 1].double()); h = hit.double(); ok = (h + h[:, nn[:, 0]] + h[:, nn[:, 1]]) >= 2
        hit = hit & ok; t = torch.where(ok, t, torch.zeros_like(t))
    return t.float(), n.float(), hit


def nfit(i, n):
    os.makedirs(DN, exist_ok=True); P, Q = layouts()
    todo = [j for j in jobs(Q)[i::n] if not os.path.exists("{}/{}_{}_{}.npz".format(DN, *j))]
    if not todo:
        return
    S = Showers(P)
    for m, k, d in todo:
        t0 = time.time(); c = Q[k]; full = c if len(c) == 100 else Q[k.split("_")[0] + "_opt"]; keep = torch.as_tensor(np.searchsorted(full, c))
        t, mu = S.signal(full); tn, nn, hit = noisy_hits(t, mu, keep, torch.as_tensor(P["xy"][c]), m, d)
        a, u = S.fit(c, tn, nn, hit, mu[:, keep])
        save(f"{DN}/{m}_{k}_{d}.npz", a=a.float().numpy(), u=u.float().numpy(), nh=hit.sum(1).numpy()); L.log(f"{m} {k} draw {d}: U {float(u.mean()):.3f}, {time.time() - t0:.0f}s")


def ncollect():
    _, Q = layouts(); J = jobs(Q); R = {j: np.load("{}/{}_{}_{}.npz".format(DN, *j)) for j in J}; ok = True
    for m in REF:
        for s in L.STARTS:
            r = R[m, f"{s}_opt", 0]; z = np.load(f"{REF[m]}/{s}_lbfgs.npz"); bad = int((r["nh"] != z["nhit"]).sum()); U = float(r["u"].mean())
            us = [float(R[m, f"{s}_opt", d]["u"].mean()) for d in range(16)]; ok &= bad <= 2 and abs(U - DOC10N[m][s]) < TOL
            print(f"{m} {s}: showers with other hits than the run 22 file {bad} of {len(z['nhit'])}, U {U:.3f} (doc 10 {DOC10N[m][s]}), 16 draws {np.mean(us):.3f}, scatter {np.std(us, ddof=1):.3f}")
    assert ok, "does not reproduce doc 10"
    names = [k for k in Q if not k.startswith("b200")]; dr = {(m, k): [d for (a, b, d) in J if (a, b) == (m, k)] for m in REF for k in names}
    np.savez(f"{L.OUT}/llhama_noise.npz", names=np.array(names), **{f"{m}_{q}": np.stack([np.mean([f(R[m, k, d]) for d in dr[m, k]], 0) for k in names]).astype(np.float32)
             for m in REF for q, f in (("u", lambda r: r["u"]), ("trig", lambda r: r["nh"] >= 3), ("w1", lambda r: (r["nh"] >= 3) & (r["a"] < 1)))})
    print("saved")


def collect():
    _, Q = layouts(); R = {k: np.load(f"{D}/{k}.npz") for k in Q}; ok = True
    for k, v in DOC10.items():
        U = R[k]["u"].mean(); ok &= abs(U - v) < TOL; print(f"{k}: U {U:.4f}, doc 10 {v}")
    assert ok, "does not reproduce doc 10"
    np.savez(f"{L.OUT}/llhama.npz", names=np.array(list(Q)), **{k: np.stack([R[q][k] for q in Q]) for k in ("a", "u", "nh")})
    print("saved")


if __name__ == "__main__":
    cmd = dict(fit=fit, nfit=nfit, collect=collect, ncollect=ncollect)[sys.argv[1]]
    cmd(*(map(int, sys.argv[2].split("/")) if len(sys.argv) > 2 else ()))
