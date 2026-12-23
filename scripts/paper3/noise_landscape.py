"""Shift-all and removal tests of landscape.py with noise: Poisson counts, and Poisson counts + cosmic background in a
1 us window with the kNN 2-of-3 gate (the noise of doc 10, "with Poisson counts" / "and cosmic background"). Symbolic
showers, reconstruction B. The kernel table is reused: it holds E per species and, with the "mean" time model, one arrival
time for all species, so counts are drawn on top. As in doc 10 the utility's trigger term and the hit flags of B use the
expected counts. DRAWS noise draws per layout; a detector keeps its draw in all removal steps, and its background in all shifts.

    PY=noise_landscape.py landscape.sh run table <ugrid|center>       check against doc 10 (exit 1 if not), 49 shifts, removal
    PY=noise_landscape.py landscape.sh run fresh <ugrid|center> <k>   9 shifts on 10,240 training-pool showers (as landscape.py fresh)
"""
import sys
import numpy as np, torch
import landscape as LS
from modules.optimize.background import (AREA_M2, KERNEL_AREA_M2, RATE_PER_M2_NS, BG_UNITS, axis_distance, knn_gate, knn_pairs,
                                         sample_bg_muon_ke, window_centres)
from modules.optimize.counting import _scale
from modules.constants import SPECIES_NAMES
dev, log, O, S4 = LS.dev, LS.log, LS.O, LS.S4
DRAWS, W = 4, 1000.0
MODES = ("none", "poisson", "bg1us")
STEPS = np.arange(0, 81, 5)
DOC = dict(poisson=dict(ugrid=(1.753, 64.3), center=(1.973, 61.6)), bg1us=dict(ugrid=(1.367, 46.1), center=(1.502, 45.0)))
assert BG_UNITS == "cosmic"


class Layout:
    """100 detectors on a set of showers: t (5, N, 100) table channels, xy (100, 2)"""
    def __init__(self, t, xy, prim, frames):
        t = t.to(dev); self.xy, self.prim = xy.to(dev), prim
        self.E = [torch.expm1(t[s].clamp(min=0)) for s in range(3)]; self.T, self.mu = t[3], t[4]
        r = axis_distance(self.xy[:, 0], self.xy[:, 1], LS.surface, frames)
        self.k = [_scale(nm, r, 0.02) for nm in SPECIES_NAMES]

    def mu_error(self):
        m = sum(e * k for e, k in zip(self.E, self.k)); return float(((m - self.mu).abs() / self.mu.clamp(min=1e-3)).max())

    def draw(self, seed):
        """one noise draw: counted E and time of every detector, and its background (count, first time, energy)"""
        g = torch.Generator(device=dev).manual_seed(1000 + seed); n = [torch.poisson((e * k).float(), generator=g) for e, k in zip(self.E, self.k)]
        self.Ec = sum(a / k for a, k in zip(n, self.k)); self.Tc = torch.where(sum(n) > 0, self.T, torch.zeros_like(self.T))
        g = torch.Generator(device=dev).manual_seed(2000 + seed)      # formulas of background.add_background
        nb = torch.poisson(torch.full_like(self.T, AREA_M2 * RATE_PER_M2_NS * W), generator=g)
        self.frac = 1 - torch.rand(nb.shape, generator=g, device=dev).pow(1 / nb.clamp(min=1)); self.nb = nb
        ke = sample_bg_muon_ke((max(int(nb.max()), 1),) + tuple(nb.shape), g, dev)
        self.Eb = sum(ke[j] * (nb > j) for j in range(len(ke))) * (KERNEL_AREA_M2 / AREA_M2)

    @torch.no_grad()
    def score(self, mode, c=slice(None), chunk=2560):
        """per shower: 30 * utility, angle, hits, with the detectors c"""
        xy = self.xy[c]; mu = self.mu[:, c]
        if mode == "none":
            E, T = sum(self.E)[:, c], self.T[:, c]
        else:
            E, T = self.Ec[:, c], self.Tc[:, c]
        if mode == "bg1us":
            t, timed = torch.expm1(T), T > 0; nb = self.nb[:, c] > 0
            tb = (window_centres(t, timed, 27.7) - W / 2000 + W / 1000 * self.frac[:, c]).clamp(min=1e-6)
            t = torch.where(nb, torch.where(timed, torch.minimum(t, tb), tb), t); E = E + self.Eb[:, c]
            gate = knn_gate(E, knn_pairs(xy[:, 0], xy[:, 1]))[0]; E, T = E * gate, torch.log1p(t * gate)
        f = torch.stack([torch.log1p(E), T], -1); u, a = [], []
        for i in torch.arange(len(self.prim), device=dev).split(chunk):
            p = self.prim[i]; r = S4.FixedResponse(f[i], mu[i]); hold = {}; LS._B.bind(r, p)

            def call(x):
                hold["d"] = LS._B(x); return hold["d"]
            O.utility_of_xy(xy[:, 0], xy[:, 1], p, r, call); u.append(O.LAST["u"])
            d, q = (torch.nn.functional.normalize(v[:, :3], dim=-1) for v in (hold["d"], p))
            a.append(torch.rad2deg(2 * torch.atan2((d - q).norm(dim=-1), (d + q).norm(dim=-1))))
        h = ((mu >= 1) & (T > 0)) if mode == "none" else T > 0
        return O.TWO_TIER_SCALE * torch.cat(u).double(), torch.cat(a), h.sum(1)

    def mean_u(self, mode, subsets=(slice(None),)):
        """(subsets, N) utility averaged over the draws"""
        out = 0; n = 1 if mode == "none" else DRAWS
        for s in range(n):
            if mode != "none":
                self.draw(s)
            out = out + torch.stack([self.score(mode, c)[0] for c in subsets]) / n
        return out.float().cpu().numpy()


def table(start):
    P = LS.load_positions(); LS.check_settings("sym", False)
    L = LS.cols(P, f"lay_{start}"); S = LS.cols(P, f"shift_{start}"); prim = torch.as_tensor(np.load(f"{LS.OUT}/sym/prim.npy"), device=dev)
    batch = LS.showers("sym"); frames = batch[3].to(dev); assert torch.equal(batch[2], prim.cpu()); del batch
    need = np.concatenate([L, S]); t = np.empty((5, len(prim), len(need)), np.float32)
    for b in np.unique(need // LS.BLOCK):
        a = np.load(f"{LS.OUT}/sym/b{b:03d}.npy", mmap_mode="r"); k = np.nonzero(need // LS.BLOCK == b)[0]; t[:, :, k] = a[:, :, need[k] - b * LS.BLOCK]
    xy = torch.as_tensor(P["xy"][need]); lay = lambda i: Layout(torch.as_tensor(t[:, :, 100 * i:100 * i + 100]), xy[100 * i:100 * i + 100], prim, frames)
    log("table loaded"); base = lay(0); ok = base.mu_error() < 1e-3; log(f"expected counts rebuilt from E and r: largest relative error {base.mu_error():.1e}")
    for md in MODES[1:]:
        q = []
        for s in range(8):
            base.draw(s); u, a, h = base.score(md); q.append((float(u.mean()), 100 * float((h >= 3).double().mean())))
        q = np.array(q); sd = q.std(0, ddof=1); d = q.mean(0) - np.array(DOC[md][start]); good = bool((np.abs(d) < 4 * sd * (1 + 1 / 8) ** 0.5 + (0.0005, 0.05)).all()); ok &= good
        log(f"{md}: U {q[:, 0].mean():.3f}, triggered {q[:, 1].mean():.2f} %, scatter of a draw {sd.round(4)}, doc 10 {DOC[md][start]}  {'ok' if good else 'FAIL'}")
    log("CHECK", "PASSED" if ok else "FAILED")
    if not ok:
        sys.exit(1)
    res = {}; E = np.load(f"{LS.OUT}/eval_{start}.npz"); names = ["least", "most"] + [f"random{i}" for i in range(5)]
    half = torch.arange(1, len(prim), 2, device=dev); h = Layout(torch.as_tensor(t[:, 1::2, :100]), xy[:100], prim[half], frames[half])
    sub = [torch.as_tensor(np.setdiff1d(np.arange(100), E[f"order_{n}"][:i]), device=dev) for n in names for i in STEPS]
    for md in MODES:
        res[f"removal_{md}"] = h.mean_u(md, sub).reshape(len(names), len(STEPS), -1); log(f"removal {md} done")
    j = [0, 5, 10, 16]; old = np.array([[E[f"sym_removal_B_{n}"][STEPS[i], 0] for i in j] for n in names])
    dif = np.abs(res["removal_none"].mean(-1)[:, j] - old).max(); log(f"noise-free removal against landscape.py: {dif:.1e}"); assert dif < 1e-3
    u = {md: [base.mean_u(md)[0]] for md in MODES}
    for i in range(49):
        v = lay(i + 1)
        for md in MODES:
            u[md].append(v.mean_u(md)[0])
    log("shifts done"); res.update({f"shift_{md}": np.stack(u[md]) for md in MODES})
    np.savez(f"{LS.OUT}/noise_{start}.npz", names=np.array(names), steps=STEPS, **res); log("saved")


def fresh(start, k):
    P = LS.load_positions(); S = LS.cols(P, f"shift_{start}").reshape(7, 7, -1)
    pick = [(3, 3)] + [(3 + b, 3 + a) for r in (1, 3) for a, b in ((r, 0), (-r, 0), (0, r), (0, -r))]
    pool = S4.MainPool(LS.m); lo = 100_000 * (k + 1); b = pool.load(lo, lo + LS.NS); prim, frames = b[2].to(dev), b[3].to(dev); u = {m: [] for m in MODES}
    for i in pick:
        xy = P["xy"][S[i]]; v = Layout(torch.as_tensor(LS.kernel_table(b, xy)), torch.as_tensor(xy), prim, frames)
        for md in MODES:
            u[md].append(v.mean_u(md)[0])
        log(i, {md: round(float(u[md][-1].mean()), 3) for md in MODES})
    old = np.load(f"{LS.OUT}/fresh_{start}.npz")["u"][:, k * LS.NS:(k + 1) * LS.NS].mean(1); dif = np.abs(np.stack(u["none"]).mean(1) - old).max()
    log(f"noise-free against landscape.py fresh: {dif:.1e}"); assert dif < 1e-3
    np.savez(f"{LS.OUT}/noise_fresh_{start}_{k}.npz", **{md: np.stack(u[md]) for md in MODES}); log("saved")


if __name__ == "__main__":
    table(sys.argv[2]) if sys.argv[1] == "table" else fresh(sys.argv[2], int(sys.argv[3]))
