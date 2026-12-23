"""LlhamaFit v1 (modules/optimize/analytic_reco.py, TAMBOPT_ANA_MODEL=llhama) on the CORSIKA 8 table of landscape.py: the
"shift all" and "remove detectors" tests with the analytical reconstruction. Same hits (>= 1 expected particle and a
time), local plane, batches of 32 and utility as scripts/paper2/ana_fit_hits.py + anac8_table.py. On CPU.

    llhama_landscape.py fit <i/n>      layouts i, i + n, ... -> llhama/<name>.npz (finished ones are skipped)
    llhama_landscape.py collect        check against doc 10, then llhama.npz with the scores of all layouts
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


def fit(i, n):
    P, Q = layouts(); todo = [k for k in list(Q)[i::n] if not os.path.exists(f"{D}/{k}.npz")]
    if not todo:
        return
    L.check_settings("c8", False)
    nb = -(-len(P["xy"]) // L.BLOCK); B = [np.load(f"{L.OUT}/c8/b{b:03d}.npy", mmap_mode="r") for b in range(nb)]
    d0 = torch.nn.functional.normalize(torch.as_tensor(np.load(f"{L.OUT}/c8/prim.npy"))[:, :3], dim=-1); srf = L.surface; h = 5.0
    for k in todo:
        t0 = time.time(); c = Q[k]
        T, mu = (torch.as_tensor(np.stack([B[q // L.BLOCK][ch][:, q % L.BLOCK] for q in c], 1)) for ch in (3, 4))
        t = torch.expm1(T.clamp(min=0)); hit = (mu >= 1) & (t > 0); x, y = torch.as_tensor(P["xy"][c]).to(L.dev).T
        dE = (srf(y, x + h) - srf(y, x - h)) / (2 * h); dN = (srf(y + h, x) - srf(y - h, x)) / (2 * h)
        nrm = torch.nn.functional.normalize(torch.stack([-dE, -dN, torch.ones_like(dE)], -1), dim=-1).cpu()
        X = torch.stack([x, y, srf(y, x)], -1).cpu(); a = []
        for lo in range(0, len(t), 32):
            s = slice(lo, lo + 32); m = len(t[s])
            r = AR.RUNS["v1"](X[None].expand(m, -1, -1), t[s], mu[s], hit[s], AR.local_plane_normal(nrm[None].expand(m, -1, -1), hit[s]))
            g = torch.rad2deg(torch.arccos((r["dir"] * d0[s]).sum(-1).clamp(-1, 1)))
            a.append(torch.where(r["valid"], g, torch.full_like(g, 180.0)))
        a = torch.nan_to_num(torch.cat(a), nan=180.0).double()
        rb = torch.sigmoid(5 * (torch.sigmoid(10 * (mu.double() - 1)).sum(1) - 2.5)); u = 30 * rb * torch.sigmoid((0.25 - a) / 0.1)
        np.savez(f"{D}/tmp_{k}.npz", a=a.numpy(), u=u.numpy(), nh=hit.sum(1).numpy()); os.replace(f"{D}/tmp_{k}.npz", f"{D}/{k}.npz")
        L.log(f"{k}: U {float(u.mean()):.3f}, {time.time() - t0:.0f}s")


def collect():
    _, Q = layouts(); R = {k: np.load(f"{D}/{k}.npz") for k in Q}; ok = True
    for k, v in DOC10.items():
        U = R[k]["u"].mean(); ok &= abs(U - v) < TOL; print(f"{k}: U {U:.4f}, doc 10 {v}")
    assert ok, "does not reproduce doc 10"
    np.savez(f"{L.OUT}/llhama.npz", names=np.array(list(Q)), **{k: np.stack([R[q][k] for q in Q]) for k in ("a", "u", "nh")})
    print("saved")


if __name__ == "__main__":
    fit(*map(int, sys.argv[2].split("/"))) if sys.argv[1] == "fit" else collect()
