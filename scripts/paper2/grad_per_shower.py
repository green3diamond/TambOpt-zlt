"""Per-shower layout gradients with a recon_variants.py reconstruction (run 22): where does the batch gradient come
from, and what do the two remedies do? Stage 4's pool, kernel and utility, one shower per backward pass.

For showers [a, b) of the main pool and one start layout: g_i = d(-U_i)/d(positions) (200 numbers: East, North of the
100 detectors), twice: with the full graph, and with the seed and its features detached (rv_plane_seed.SEED_CUT all).
The batch gradient is the mean of the g_i, so both remedies can be evaluated afterwards from these arrays
(grad_per_shower_ana.py): clipping per shower or per sub-batch, and no gradient through the seed for showers whose fit
is flagged unstable (the per-shower descriptors disc, cond, mid, nuse of the seed's fit are stored).
With --trig also the trigger-only batch gradient (TRIG_ONLY).

    GC_MODEL=<RV dir> GC_START=<recon dir> python grad_per_shower.py <out.npz> <grid|center> <a> <b> [--trig]
"""
import importlib.util, os, sys, time
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); sys.path.insert(0, R + "/scripts")
spec = importlib.util.spec_from_file_location("s4", f"{R}/scripts/04_optimize_lbfgs_kernel.py")
S4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S4)
import modules.constants as C
import modules.optimize.objective as O
from modules.optimize.counting import trigger_prob
from modules.optimize.background import AREA_M2
from modules.showers import kernel as K
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from variant_recon import VariantRecon
import rv_plane_seed as PS

OUT, INIT, A, B = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); TRIG = "--trig" in sys.argv
dev = S4.DEVICE; t0 = time.time()
m = S4.load_tr_mountain(C.GEOMETRY_PATH_RESOLVED, C.GEOMETRY_GROUP, C.DET_KEY, east_entry=C.EAST_ENTRY,
                        layer_east_dx=C.LAYER_EAST_DX, n_planes=C.N_PLANES)
surface = S4.SurfaceUpMap.from_mountain(m, grid_h=256, grid_w=256).to(dev)
pool = S4.MainPool(m)
base = VariantRecon(os.environ["GC_MODEL"], os.environ["GC_START"], surface)
print(f"kernel nearest {K.NEAREST} w1 {K.NEAREST_W1} soft {K.NEAREST_SOFT:g} m; time model {S4.TIMING.MODEL} noise "
      f"{S4.TIMING.NOISE}; utility {O.UTILITY_MODE} theta {O.TRIG_THETA} width {O.TRIG_WIDTH} qref {O.TRIG_QREF} lambda "
      f"{O.TWO_TIER_LAMBDA}; start {INIT}; showers [{A}, {B})", flush=True)
e0, n0 = S4.init_layout(m, INIT, dev)
clouds, bws, prim, frames = pool.load(A, B)
clouds = [c.to(dev) for c in clouds]; bws = [w.to(dev) if w is not None else None for w in bws]
N = prim.shape[0]
print(f"{N} showers loaded, {time.time() - t0:.0f}s", flush=True)


class Rec:
    """records per shower the angular error, the trigger probability, the trigger flag and the seed's fit descriptors"""
    def __init__(self):
        self.rows, self.kern, self.prim = [], None, None

    def bind(self, kern, prim):
        self.kern, self.prim = kern, prim; base.bind(kern, prim)

    def __call__(self, feats):
        out = base(feats)
        with torch.no_grad():
            d = torch.nn.functional.normalize(out[:, :3], dim=-1); dt = torch.nn.functional.normalize(self.prim[:, :3], dim=-1)
            mu = self.kern.mu; i = base.v.last_info
            self.rows.append(torch.stack([torch.rad2deg(torch.arccos((d * dt).sum(-1).clamp(-1, 1))).double(),
                                          trigger_prob(mu * (O.TRIG_AREA_M2 / AREA_M2), O.TRIG_K).double(),
                                          (((mu >= 1) & (feats[..., 3] > 0)).sum(1) >= 3).double(),
                                          i["disc"].double(), i["cond"].double(), i["mid"].double(), i["nuse"].double()], 1).cpu())
        return out


def sub(i):
    return ([c[i:i + 1] for c in clouds], [w[i:i + 1] if w is not None else None for w in bws], prim[i:i + 1],
            frames[i:i + 1] if frames is not None else None)


def per_shower(cut_all):
    PS.SEED_CUT["all"] = cut_all; O.TRIG_ONLY = O.TRIG_OFF = False
    xy = S4.LearnableXY(e0.clone(), n0.clone(), device=str(dev)).to(dev)
    rec = Rec(); g = torch.zeros(N, 2 * len(e0)); U = torch.zeros(N); t1 = time.time()
    for i in range(N):
        for p in xy.parameters():
            p.grad = None
        tot = S4.pool_utility(xy, sub(i), surface, rec, 1, backward=True)
        g[i] = torch.cat([p.grad.detach().flatten() for p in xy.parameters()]).cpu(); U[i] = float(tot["U"])
        if (i + 1) % 512 == 0:
            print(f"  seed cut {cut_all}: {i + 1} showers, {time.time() - t1:.0f}s", flush=True)
    return g.numpy(), U.numpy(), torch.cat(rec.rows).numpy()


BND = [float(v) for v in sys.argv[sys.argv.index("--boundary") + 1].split(",")] if "--boundary" in sys.argv else []
out = {}
if "--boundary-only" not in sys.argv:
    g_full, U, rows = per_shower(False)
    g_cut, _, _ = per_shower(True)
    out = dict(g_full=g_full, g_cut=g_cut, U=U, a=rows[:, 0], rb=rows[:, 1], trig=rows[:, 2] > 0.5, disc=rows[:, 3],
               cond=rows[:, 4], mid=rows[:, 5], nuse=rows[:, 6])
for bw in BND:                                             # hit-boundary term of the batch (S4.boundary_grad), window +-bw
    t1 = time.time(); PS.SEED_CUT["all"] = False; O.TRIG_ONLY = O.TRIG_OFF = False
    xy = S4.LearnableXY(e0.clone(), n0.clone(), device=str(dev)).to(dev)
    gb, info = S4.boundary_grad_auto(xy, (clouds, bws, prim, frames), surface, base, bw, 64)
    out[f"g_bnd{bw:g}"] = gb.cpu().numpy()
    print(f"boundary term +-{bw:g} m: |g| {info['bnd_gnorm']:.4g}, {info['bnd_cand']} detectors in {info['bnd_showers']} showers, "
          f"{time.time() - t1:.0f}s", flush=True)
if TRIG:                                                   # trigger-only batch gradient (no reconstruction term)
    PS.SEED_CUT["all"] = False; O.TRIG_ONLY = True
    xy = S4.LearnableXY(e0.clone(), n0.clone(), device=str(dev)).to(dev)
    S4.pool_utility(xy, (clouds, bws, prim, frames), surface, Rec(), 8, backward=True)
    out["g_trig"] = torch.cat([p.grad.detach().flatten() for p in xy.parameters()]).cpu().numpy()
np.savez(OUT, **out)
if "g_full" not in out:
    print(f"done, {time.time() - t0:.0f}s", flush=True); sys.exit(0)
gm = np.nan_to_num(g_full).mean(0); gn = np.linalg.norm(np.nan_to_num(g_full), axis=1)
print(f"mean U {U.mean():.4f}  |mean g| {np.linalg.norm(gm):.4g}  per-shower |g|: median {np.median(gn):.3g}  "
      f"99 % {np.percentile(gn, 99):.3g}  max {gn.max():.3g}  non-finite showers {int((~np.isfinite(g_full).all(1)).sum())}",
      flush=True)
print(f"done, {time.time() - t0:.0f}s", flush=True)
