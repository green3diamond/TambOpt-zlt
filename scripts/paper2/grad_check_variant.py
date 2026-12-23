"""Gradient check before an optimization with a recon_variants.py reconstruction (run 22): is dU/d(positions) there,
finite, and shared between shower batches? Stage 4's own pool, kernel and utility (pool_utility), main pool (the run's
corpus), start layouts grid and center. Per start: full-batch gradients on showers [0, B) and [B, 2B) (cosine between
them: shared direction or batch noise), and on [0, B) with the trigger term alone (TRIG_ONLY) and the angle term alone
(TRIG_OFF). Also the angular error of the triggered showers of [0, B), as a check of the reconstruction's wiring.
GC_RECON=variant (GC_MODEL, GC_START) or deepsets (the run's recon). Kernel, time model and utility from the environment.

    python grad_check_variant.py <out.json> [B 5120] [chunk 32]
"""
import importlib.util, json, os, sys, time
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); sys.path.insert(0, R + "/scripts")
spec = importlib.util.spec_from_file_location("s4", f"{R}/scripts/04_optimize_lbfgs_kernel.py")
S4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S4)
import modules.constants as C
import modules.optimize.objective as O
from modules.showers import kernel as K

OUT = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 5120; CH = int(sys.argv[3]) if len(sys.argv) > 3 else 32
dev = S4.DEVICE; t0 = time.time()
m = S4.load_tr_mountain(C.GEOMETRY_PATH_RESOLVED, C.GEOMETRY_GROUP, C.DET_KEY, east_entry=C.EAST_ENTRY,
                        layer_east_dx=C.LAYER_EAST_DX, n_planes=C.N_PLANES)
surface = S4.SurfaceUpMap.from_mountain(m, grid_h=256, grid_w=256).to(dev)
pool = S4.MainPool(m)
if os.environ.get("GC_RECON", "variant") == "variant":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from variant_recon import VariantRecon
    base = VariantRecon(os.environ["GC_MODEL"], os.environ["GC_START"], surface)
else:
    base = S4.load_recon(C.RECON_FOLDER + "_deepsets", dev)
print(f"kernel nearest {K.NEAREST} w1 {K.NEAREST_W1} soft {K.NEAREST_SOFT:g} m; time model {S4.TIMING.MODEL} noise {S4.TIMING.NOISE}; utility "
      f"{O.UTILITY_MODE} theta {O.TRIG_THETA} width {O.TRIG_WIDTH} qref {O.TRIG_QREF} lambda {O.TWO_TIER_LAMBDA}; "
      f"pool {pool.n} showers; B {B} chunk {CH}", flush=True)


class Rec:
    """records per shower the angular error and the trigger flag (>= 3 detectors with mu >= 1 and a time)"""
    def __init__(self):
        self.a, self.tr, self.kern, self.prim = [], [], None, None

    def bind(self, kern, prim):
        self.kern, self.prim = kern, prim
        if hasattr(base, "bind"):
            base.bind(kern, prim)

    def __call__(self, feats):
        out = base(feats)
        with torch.no_grad():
            d = torch.nn.functional.normalize(out[:, :3], dim=-1); dt = torch.nn.functional.normalize(self.prim[:, :3], dim=-1)
            self.a.append(torch.rad2deg(torch.arccos((d * dt).sum(-1).clamp(-1, 1))).cpu())
            self.tr.append((((self.kern.mu >= 1) & (feats[..., 3] > 0)).sum(1) >= 3).cpu())
        return out


def grad(e0, n0, a, b, only=False, off=False, stats=False):
    O.TRIG_ONLY, O.TRIG_OFF = only, off
    S4.TIMING.reseed(1)
    xy = S4.LearnableXY(e0.clone(), n0.clone(), device=str(dev)).to(dev)
    rec = Rec()
    tot = S4.pool_utility(xy, pool.load(a, b), surface, rec, CH, backward=True)
    g = torch.cat([p.grad.detach().flatten() for p in xy.parameters()]).cpu()
    bad = int((~torch.isfinite(g)).sum()); g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
    r = dict(U=float(tot["U"]), trig=float(tot["u_phi"]) / O.TWO_TIER_SCALE, gnorm=float(g.norm()),
             g_det_median=float(g.view(2, -1).norm(dim=0).median()), nonfinite=bad)
    if stats:
        aa, tr = torch.cat(rec.a), torch.cat(rec.tr); at = aa[tr]
        r.update(n=len(aa), triggered=float(tr.float().mean()), med_trig=float(at.median()),
                 **{f"w{c:g}_trig": float((at < c).float().mean()) for c in (0.25, 0.5, 1.0)})
    print(f"  [{a}, {b}) only {only} off {off}: " + " ".join(f"{k} {v:.4g}" for k, v in r.items()) + f"  {time.time() - t0:.0f}s",
          flush=True)
    return g, r


def cos(x, y):
    X, Y = x.view(2, -1).T, y.view(2, -1).T; ok = (X.norm(dim=1) > 0) & (Y.norm(dim=1) > 0)
    pd = torch.nn.functional.cosine_similarity(X[ok], Y[ok], dim=1)
    return dict(cos=float(torch.dot(x, y) / (x.norm() * y.norm()).clamp(min=1e-30)),
                sign_agree=float((torch.sign(x) == torch.sign(y)).float().mean()),
                det_cos_median=float(pd.median()) if len(pd) else float("nan"), n_det=int(ok.sum()))


res = {}
for init in ("grid", "center"):
    print(f"start {init}", flush=True)
    e0, n0 = S4.init_layout(m, init, dev)
    gA, rA = grad(e0, n0, 0, B, stats=True); gB, rB = grad(e0, n0, B, 2 * B)
    gT, rT = grad(e0, n0, 0, B, only=True); gQ, rQ = grad(e0, n0, 0, B, off=True)
    res[init] = dict(A=rA, B=rB, trig_only=rT, trig_off=rQ, AB=cos(gA, gB), A_trig=cos(gA, gT), A_angle=cos(gA, gQ))
    print(f"  cos(A, B) {res[init]['AB']}\n  cos(full, trigger only) {res[init]['A_trig']['cos']:.3f}  "
          f"cos(full, angle only) {res[init]['A_angle']['cos']:.3f}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
print("done", flush=True)
