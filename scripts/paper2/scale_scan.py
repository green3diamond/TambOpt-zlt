"""Run 22: the true change of the utility when a layout is scaled about its centroid, and where it comes from.

Stage 4's pool (the run's scoring showers), kernel, reconstruction and utility, forward passes only. For each scale
factor s the layout is scaled about its centroid and projected to the mountain; per shower the utility, the angle, the
hits (count >= 1 and timed) and each detector's signal are recorded. Against s = 1 every shower falls in one class:
  same signals   every detector reads the same shower point (signal unchanged): only positions and front times moved,
                 the part backpropagation describes
  other point    some detector reads another point, hit set unchanged
  hits changed   the hit set changed
Tables (markdown): the utility and its parts against s; the change against s = 1 split by class; slopes dU/ds from
symmetric pairs, all showers and the showers with the same signals at both scales; with --grad the backpropagated slope
-g . R on the same showers (unclipped batch gradient, g = d(-U)/d positions, R = positions relative to the centroid).

    GC_MODEL=<RV dir> GC_START=<recon dir> python scale_scan.py <layout.pt> <out.npz> [--n 10240] [--scales a,b,...] [--grad]
"""
import importlib.util, os, sys, time
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); sys.path.insert(0, R + "/scripts")
spec = importlib.util.spec_from_file_location("s4", f"{R}/scripts/04_optimize_lbfgs_kernel.py")
S4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S4)
import modules.constants as C
import modules.optimize.objective as O
from modules.optimize.background import AREA_M2
from modules.showers import kernel as K
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from variant_recon import VariantRecon


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


LAY, OUT = sys.argv[1], sys.argv[2]
NS = int(opt("--n", "10240")); GRAD = "--grad" in sys.argv
SCALES = [float(v) for v in opt("--scales", "0.8,0.9,0.95,0.98,0.99,0.995,0.999,1,1.001,1.005,1.01,1.02,1.05,1.1,1.2").split(",")]
assert 1.0 in SCALES
dev = S4.DEVICE; t0 = time.time()
m = S4.load_tr_mountain(C.GEOMETRY_PATH_RESOLVED, C.GEOMETRY_GROUP, C.DET_KEY, east_entry=C.EAST_ENTRY,
                        layer_east_dx=C.LAYER_EAST_DX, n_planes=C.N_PLANES)
surface = S4.SurfaceUpMap.from_mountain(m, grid_h=256, grid_w=256).to(dev)
pool = S4.MainPool(m)
base = VariantRecon(os.environ["GC_MODEL"], os.environ["GC_START"], surface)
print(f"kernel nearest {K.NEAREST} w1 {K.NEAREST_W1} soft {K.NEAREST_SOFT:g} m; time model {S4.TIMING.MODEL} noise "
      f"{S4.TIMING.NOISE}; utility {O.UTILITY_MODE} theta {O.TRIG_THETA} width {O.TRIG_WIDTH} mode {O.TRIG_MODE} kstep "
      f"{O.TRIG_KSTEP}; layout {LAY}; scoring showers [{pool.n - NS}, {pool.n})", flush=True)
e0, n0 = S4.init_layout(m, LAY, dev)
batch = pool.load(pool.n - NS, pool.n)
N = batch[2].shape[0]
print(f"{N} showers loaded, {time.time() - t0:.0f}s", flush=True)


class Rec:
    """the reconstruction, recording per shower the angle, the trigger value, the hits and the detectors' signals"""
    def __init__(self):
        self.a, self.hit, self.sig, self.rb, self.kern, self.prim = [], [], [], [], None, None

    def bind(self, kern, prim):
        self.kern, self.prim = kern, prim; base.bind(kern, prim)

    def __call__(self, feats):
        out = base(feats)
        with torch.no_grad():
            d = torch.nn.functional.normalize(out[:, :3], dim=-1); dt = torch.nn.functional.normalize(self.prim[:, :3], dim=-1)
            mu = self.kern.mu; mu_a = mu * (O.TRIG_AREA_M2 / AREA_M2)
            self.a.append(torch.rad2deg(2 * torch.atan2((d - dt).norm(dim=-1), (d + dt).norm(dim=-1))).float().cpu())
            self.hit.append(((mu >= 1) & (feats[..., 3] > 0)).cpu())
            self.sig.append(feats[..., 2].float().cpu())
            self.rb.append(torch.sigmoid(5.0 * (torch.sigmoid(O.TRIG_SLOPE * (mu_a - O.TRIG_MU0)).sum(-1) - O.TRIG_KSTEP)).float().cpu())
        return out


CHUNK = [256]


def forward(e, n):
    xy = S4.LearnableXY(e.clone(), n.clone(), device=str(dev)).to(dev)
    while True:
        rec, us = Rec(), []
        try:
            tot = S4.pool_utility(xy, batch, surface, rec, CHUNK[0], backward=False, collect=us)
            break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); CHUNK[0] = max(1, int(CHUNK[0] * 0.8))
            print(f"  out of GPU memory: sub-batch -> {CHUNK[0]}", flush=True)
    return dict(U=float(tot["U"]), u=torch.cat(us).float().cpu().numpy(), a=torch.cat(rec.a).numpy(),
                hit=torch.cat(rec.hit).numpy(), sig=torch.cat(rec.sig).numpy(), rb=torch.cat(rec.rb).numpy())


ce, cn = e0.mean(), n0.mean()


def scaled(s):
    e, n = ce + s * (e0 - ce), cn + s * (n0 - cn)
    ep, npj = S4.project_to_mountain_ne(m, e.detach().cpu(), n.detach().cpu())
    ep, npj = ep.to(dev).to(e0.dtype), npj.to(dev).to(e0.dtype)
    return ep, npj, float(torch.sqrt((ep - e) ** 2 + (npj - n) ** 2).max())


res, rms, moved = {}, {}, {}
for s in SCALES:
    t1 = time.time(); e, n, moved[s] = scaled(s)
    rms[s] = float(torch.sqrt(((e - e.mean()) ** 2 + (n - n.mean()) ** 2).mean()))
    res[s] = forward(e, n)
    print(f"  scale {s:g}: U {res[s]['U']:.4f}, {time.time() - t1:.0f}s", flush=True)
np.savez_compressed(OUT, scales=np.array(SCALES), rms=np.array([rms[s] for s in SCALES]),
                    **{k: np.stack([res[s][k] for s in SCALES]) for k in ("u", "a", "rb", "sig")},
                    hit=np.packbits(np.stack([res[s]["hit"] for s in SCALES]), axis=-1))
SC = O.TWO_TIER_SCALE; ref = res[1.0]


def classes(r):
    """(same signals, other point, hits changed) against s = 1, (N,) bool each"""
    sh = (r["hit"] == ref["hit"]).all(1)
    ss = np.isclose(r["sig"], ref["sig"], rtol=1e-5, atol=1e-6).all(1)
    return sh & ss, sh & ~ss, ~sh


print(f"\n### Scale scan of {os.path.basename(LAY)}: {N} scoring showers, utility = {SC:g} x mean per-shower utility\n")
print("| Scale | rms radius [m] | Utility | Triggered (>= 3 hits) [%] | Within 0.25 deg, of triggered [%] | Triggered and within 0.25 deg, of all [%] | Hits per triggered shower, mean / median | Largest move by the projection [m] |")
print("|---|---|---|---|---|---|---|---|")
for s in SCALES:
    r = res[s]; nh = r["hit"].sum(1); tr = nh >= 3; good = tr & (r["a"] < 0.25)
    print(f"| {s:g} | {rms[s]:.0f} | {SC * r['u'].mean():.3f} | {100 * tr.mean():.1f} | {100 * good.sum() / max(tr.sum(), 1):.1f} | "
          f"{100 * good.mean():.2f} | {nh[tr].mean():.1f} / {np.median(nh[tr]):.0f} | {moved[s]:.1f} |")
act = ref["u"] > 1e-6
print(f"\n### Change of the utility against scale 1, by class of shower ({100 * act.mean():.1f} % of showers have a non-zero utility at scale 1)\n")
print("| Scale | Change of utility | Same signals: share of showers [%] | its change | Other point, same hits: share [%] | its change | Hits changed: share [%] | its change |")
print("|---|---|---|---|---|---|---|---|")
for s in SCALES:
    if s == 1.0:
        continue
    r = res[s]; du = SC * (r["u"] - ref["u"]) / N; c1, c2, c3 = classes(r)
    print(f"| {s:g} | {du.sum():+.4f} | {100 * c1.mean():.1f} | {du[c1].sum():+.4f} | {100 * c2.mean():.1f} | {du[c2].sum():+.4f} | "
          f"{100 * c3.mean():.1f} | {du[c3].sum():+.4f} |")
print("\n### Slope dU/ds at scale 1 from symmetric pairs\n")
print("| Step | All showers | Showers with the same signals at both scales | their share of the showers with non-zero utility [%] | Other showers |")
print("|---|---|---|---|---|")
for d in sorted({round(abs(s - 1), 6) for s in SCALES if s != 1.0}):
    lo, hi = round(1 - d, 6), round(1 + d, 6)
    if lo not in res or hi not in res:
        continue
    k = classes(res[lo])[0] & classes(res[hi])[0]
    sl = SC * (res[hi]["u"] - res[lo]["u"]) / (2 * d) / N
    print(f"| +-{100 * d:g} % | {sl.sum():+.3f} | {sl[k].sum():+.3f} | {100 * (k & act).sum() / max(act.sum(), 1):.1f} | {sl[~k].sum():+.3f} |")
if GRAD:
    t1 = time.time(); e1, n1, _ = scaled(1.0); sub = 8
    while True:
        xy = S4.LearnableXY(e1.clone(), n1.clone(), device=str(dev)).to(dev)
        try:
            S4.pool_utility(xy, batch, surface, base, sub, backward=True)
            break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); sub = max(1, sub // 2); print(f"  out of GPU memory: gradient sub-batch -> {sub}", flush=True)
    g = torch.cat([p.grad.detach().flatten() for p in xy.parameters()]).double()
    Rv = torch.cat([e1 - e1.mean(), n1 - n1.mean()]).double()
    bad = int((~torch.isfinite(g)).sum()); g = torch.nan_to_num(g)
    print(f"\nBackpropagated slope along scale on the same showers (unclipped batch gradient): {float(-(g * Rv).sum()):+.3f} "
          f"per unit scale; |g| {float(g.norm()):.4g}, non-finite entries {bad}, {time.time() - t1:.0f}s")
print(f"\ndone, {time.time() - t0:.0f}s", flush=True)
