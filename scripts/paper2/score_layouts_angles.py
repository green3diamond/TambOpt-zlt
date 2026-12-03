"""Run 22: utility and reconstructability within several angles for a list of layouts, with stage 4's pool (the run's
10,240 scoring showers), kernel, reconstruction and utility (forward passes only, as scale_scan.py).
Reconstructable within theta = triggered (>= 3 hits: expected count >= 1 and timed) and reconstructed within theta.

    GC_MODEL=<RV dir> GC_START=<recon dir> python score_layouts_angles.py <out.npz> name=layout.pt ... [--n 10240]
"""
import importlib.util, os, sys, time
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, R); sys.path.insert(0, R + "/scripts")
spec = importlib.util.spec_from_file_location("s4", f"{R}/scripts/04_optimize_lbfgs_kernel.py")
S4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S4)
import modules.constants as C
import modules.optimize.objective as O
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from variant_recon import VariantRecon

OUT = sys.argv[1]; LAYS = [a.split("=", 1) for a in sys.argv[2:] if "=" in a]
NS = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 10240
TH = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
dev = S4.DEVICE; t0 = time.time()
m = S4.load_tr_mountain(C.GEOMETRY_PATH_RESOLVED, C.GEOMETRY_GROUP, C.DET_KEY, east_entry=C.EAST_ENTRY,
                        layer_east_dx=C.LAYER_EAST_DX, n_planes=C.N_PLANES)
surface = S4.SurfaceUpMap.from_mountain(m, grid_h=256, grid_w=256).to(dev)
pool = S4.MainPool(m)
base = VariantRecon(os.environ["GC_MODEL"], os.environ["GC_START"], surface)
batch = pool.load(pool.n - NS, pool.n); N = batch[2].shape[0]
print(f"{N} scoring showers [{pool.n - NS}, {pool.n}), utility {O.UTILITY_MODE} theta {O.TRIG_THETA}, {time.time() - t0:.0f}s", flush=True)


class Rec:
    def __init__(self):
        self.a, self.hit, self.kern, self.prim = [], [], None, None

    def bind(self, kern, prim):
        self.kern, self.prim = kern, prim; base.bind(kern, prim)

    def __call__(self, feats):
        out = base(feats)
        with torch.no_grad():
            d = torch.nn.functional.normalize(out[:, :3], dim=-1); dt = torch.nn.functional.normalize(self.prim[:, :3], dim=-1)
            self.a.append(torch.rad2deg(2 * torch.atan2((d - dt).norm(dim=-1), (d + dt).norm(dim=-1))).float().cpu())
            self.hit.append(((self.kern.mu >= 1) & (feats[..., 3] > 0)).sum(-1).cpu())
        return out


CH = [256]
res = {}
for name, path in LAYS:
    e, n = S4.init_layout(m, path, dev)
    while True:
        rec, us = Rec(), []
        try:
            xy = S4.LearnableXY(e.clone(), n.clone(), device=str(dev)).to(dev)
            tot = S4.pool_utility(xy, batch, surface, rec, CH[0], backward=False, collect=us); break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); CH[0] = max(1, int(CH[0] * 0.8)); print(f"  OOM: sub-batch -> {CH[0]}", flush=True)
    a, nh = torch.cat(rec.a).numpy(), torch.cat(rec.hit).numpy()
    rms = float(torch.sqrt(((e - e.mean()) ** 2 + (n - n.mean()) ** 2).mean()))
    res[name] = dict(U=float(tot["U"]), a=a, nh=nh, rms=rms, x=e.cpu().numpy(), y=n.cpu().numpy())
    print(f"  {name}: U {res[name]['U']:.3f}, {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(OUT, names=np.array([k for k, _ in LAYS]), th=np.array(TH),
                    **{f"{k}_{f}": v[f] for k, v in res.items() for f in ("a", "nh", "x", "y")},
                    U=np.array([res[k]["U"] for k, _ in LAYS]), rms=np.array([res[k]["rms"] for k, _ in LAYS]))
print(f"\n### Utility and reconstructability, {N} scoring showers\n")
print("| Layout | rms radius [m] | Utility | Triggered [%] | " + " | ".join(f"Within {t:g} deg [%]" for t in TH) + " | Median angle of triggered [deg] |")
print("|---|---|---|---|" + "---|" * len(TH) + "---|")
for k, _ in LAYS:
    r = res[k]; tr = r["nh"] >= 3
    print(f"| {k} | {r['rms']:.0f} | {r['U']:.3f} | {100 * tr.mean():.1f} | "
          + " | ".join(f"{100 * (tr & (r['a'] < t)).mean():.2f}" for t in TH) + f" | {np.median(r['a'][tr]):.2f} |")
print("\nWithin theta = share of all scoring showers that trigger and are reconstructed within theta.")
print("\n### Same, as share of the triggered showers [%]\n")
print("| Layout | " + " | ".join(f"{t:g} deg" for t in TH) + " |")
print("|---|" + "---|" * len(TH))
for k, _ in LAYS:
    r = res[k]; tr = r["nh"] >= 3
    print(f"| {k} | " + " | ".join(f"{100 * (tr & (r['a'] < t)).sum() / max(tr.sum(), 1):.1f}" for t in TH) + " |")
print(f"\ndone, {time.time() - t0:.0f}s", flush=True)
