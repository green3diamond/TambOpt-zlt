"""Run 22: utility and reconstructability within several angles for a list of layouts, with stage 4's pool (the run's
10,240 scoring showers), kernel, reconstruction and utility (forward passes only, as scale_scan.py).
Reconstructable within theta = triggered (>= 3 hits: expected count >= 1 and timed) and reconstructed within theta.

    GC_MODEL=<RV dir> GC_START=<recon dir> python score_layouts_angles.py <out.npz> name=layout.pt ... [--n 10240]
SRC=c8: instead of the scoring showers, CORSIKA 8 test showers (Hamza's combined_<species>_test.h5, read in place),
each placed at the decay vertex of the run's tau with the closest direction within 3 deg (as score_all.py
corsika_events); --n = the most showers to use.
COUNTING=poisson: Poisson-drawn particle counts (Stage 4's --counting poisson; E and T zeroed where nothing arrived),
hit = a counted particle and a time; the utility's trigger term stays on the expected counts (as in Stage 4). With
TAMBOPT_TIME_NOISE=1 the mean time model draws its Gaussian time scatter. Counts and times are reseeded per layout
(seed 0).
BG_NS=<window ns> [GATE=knn23|none]: cosmic background in one readout window and the kNN 2-of-3 gate (Stage 4's
NoisyGated, rate TAMBOPT_BG_RATE); hit = read out with a time. Draws from the same per-layout generator.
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
import modules.optimize.timing as TM

OUT = sys.argv[1]; LAYS = [a.split("=", 1) for a in sys.argv[2:] if "=" in a]
NS = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 10240
TH = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
dev = S4.DEVICE; t0 = time.time()
m = S4.load_tr_mountain(C.GEOMETRY_PATH_RESOLVED, C.GEOMETRY_GROUP, C.DET_KEY, east_entry=C.EAST_ENTRY,
                        layer_east_dx=C.LAYER_EAST_DX, n_planes=C.N_PLANES)
surface = S4.SurfaceUpMap.from_mountain(m, grid_h=256, grid_w=256).to(dev)
pool = S4.MainPool(m)
base = VariantRecon(os.environ["GC_MODEL"], os.environ["GC_START"], surface)


def corsika_events(n_ev, max_deg=3.0):
    """as score_all.py corsika_events: CORSIKA 8 test showers at the vertex of the closest-direction tau"""
    import h5py
    H = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/hhanif/tambo_simulations_for_training/h5_files_v3"
    FILES = {"electron": "combined_electrons_test.h5", "muon": "combined_muons_test.h5", "photon": "combined_photons_test.h5"}
    with h5py.File(f"{H}/{FILES['electron']}", "r") as f:
        dirs = torch.as_tensor(f["directions"][:], dtype=torch.float32); en = torch.as_tensor(f["energies"][:, 0])
        pdg = torch.as_tensor(f["pdg"][:].astype(np.int64))
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    with h5py.File(C.TAU_WHOLESKY_PATH, "r") as f:
        tpos = np.asarray(f["position"][...]).T; tdir = np.asarray(f["direction"][...]).T; te = np.asarray(f["energy"][...])
    k = (te >= 10 ** C.LOG_E_MIN) & (te <= 10 ** C.LOG_E_MAX)
    tpos = torch.as_tensor(tpos[k], dtype=torch.float32)
    tdir = torch.as_tensor(tdir[k], dtype=torch.float32).to(dev); tdir = tdir / tdir.norm(dim=1, keepdim=True)
    d = dirs.to(dev); bc = torch.full((len(d),), -2.0, device=dev); bi = torch.zeros(len(d), dtype=torch.long, device=dev)
    for lo in range(0, tdir.shape[0], 200_000):
        c, j = (d @ tdir[lo:lo + 200_000].T).max(1)
        u = c > bc; bc[u] = c[u]; bi[u] = j[u] + lo
    ang = torch.rad2deg(torch.arccos(bc.clamp(-1, 1))).cpu()
    keep = torch.nonzero(ang < max_deg).squeeze(1)[:n_ev]
    pos = tpos[bi.cpu()[keep]]
    print(f"CORSIKA: {len(keep)} of {len(d)} test showers within {max_deg} deg of a tau direction", flush=True)
    centre = torch.as_tensor(m.centroids_ENU, dtype=torch.float32).mean(0)
    from modules.surrogates import encode_primary
    prim = encode_primary(dirs[keep], en[keep].float(), pdg[keep], pos, centre)
    clouds, frames = [], None
    for si, sp in enumerate(C.SPECIES_NAMES):
        with h5py.File(f"{H}/{FILES[sp]}", "r") as f:
            P = int(f["shape"][1]); arr = np.zeros((len(keep), P, 5), np.float32)
            for r, i in enumerate(keep.tolist()):
                a = np.asarray(f["showers"][i], dtype=np.float32).reshape(-1, 5); arr[r, :len(a)] = a
        c = torch.as_tensor(arr)
        frames = S4.place_clouds_shower(c, pos, dirs[keep], event_ids=keep, species=si); clouds.append(c)
    return clouds, [None] * len(clouds), prim, frames


C8 = os.environ.get("SRC") == "c8"
batch = corsika_events(NS) if C8 else pool.load(pool.n - NS, pool.n); N = batch[2].shape[0]
print(f"{N} {'CORSIKA' if C8 else 'scoring'} showers" + ("" if C8 else f" [{pool.n - NS}, {pool.n})") + f", utility {O.UTILITY_MODE} theta {O.TRIG_THETA}, {time.time() - t0:.0f}s", flush=True)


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
            h = (feats[..., 3] > 0) if (POIS or BG > 0) else ((self.kern.mu >= 1) & (feats[..., 3] > 0))
            self.hit.append(h.sum(-1).cpu())
        return out


CH = [256]
POIS = os.environ.get("COUNTING", "none") == "poisson"
BG = float(os.environ.get("BG_NS", "0")); GATE = os.environ.get("GATE", "knn23" if BG > 0 else "none")
RESP = (dict(counting="poisson" if POIS else "none", surrogate=None, p_min=0.0, window_ns=BG, gate=GATE, t_fallback_us=27.7,
             track_seen=False) if (POIS or BG > 0) else None)
print(f"counting {'poisson' if POIS else 'expected'}, background {BG:g} ns, gate {GATE}, time model {TM.MODEL} noise {TM.NOISE:g}", flush=True)
res = {}
for name, path in LAYS:
    e, n = S4.init_layout(m, path, dev)
    while True:
        rec, us = Rec(), []
        try:
            xy = S4.LearnableXY(e.clone(), n.clone(), device=str(dev)).to(dev); TM.reseed(0)
            gen = torch.Generator(device=dev).manual_seed(0) if RESP is not None else None
            tot = S4.pool_utility(xy, batch, surface, rec, CH[0], backward=False, resp=RESP, gen=gen, collect=us); break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); CH[0] = max(1, int(CH[0] * 0.8)); print(f"  OOM: sub-batch -> {CH[0]}", flush=True)
    a, nh = torch.cat(rec.a).numpy(), torch.cat(rec.hit).numpy()
    rms = float(torch.sqrt(((e - e.mean()) ** 2 + (n - n.mean()) ** 2).mean()))
    res[name] = dict(U=float(tot["U"]), a=a, nh=nh, rms=rms, x=e.cpu().numpy(), y=n.cpu().numpy())
    print(f"  {name}: U {res[name]['U']:.3f}, {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(OUT, names=np.array([k for k, _ in LAYS]), th=np.array(TH),
                    **{f"{k}_{f}": v[f] for k, v in res.items() for f in ("a", "nh", "x", "y")},
                    U=np.array([res[k]["U"] for k, _ in LAYS]), rms=np.array([res[k]["rms"] for k, _ in LAYS]))
print(f"\n### Utility and reconstructability, {N} {'CORSIKA' if C8 else 'scoring'} showers, counts {'Poisson' if POIS else 'expected'}, background {BG:g} ns (gate {GATE}), time noise {TM.NOISE:g}\n")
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
