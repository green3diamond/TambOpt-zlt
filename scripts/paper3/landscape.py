"""Landscape / robustness tests of the run 22 layouts (docs/10_recon-decision-run22.md): the tests of landscape.pdf
(J. Agarwal's landscape_analysis scripts, branch origin/analysis) with the run 22 setup: symbolic scoring showers and
CORSIKA 8 test showers, nearest-point kernel, reconstruction B, utility at 0.25 deg. Expected counts, no time noise.

Without noise a detector's signal depends on the shower and its own position only, so the kernel runs once per position
and a layout is a choice of columns of that table; reconstruction and utility are rerun in full for every layout.

    landscape.py positions                      positions.npz: every position the tests need, in a fixed order
    landscape.py cache <sym|c8> [--part i/n] [--blocks a:b]   kernel table, BLOCK positions per file; finished blocks are skipped
    landscape.py gate <sym|c8>                  table against direct kernel passes and the doc 10 scores (exit 1 if not)
    landscape.py eval <ugrid|center> [--quick]  the tests -> eval_<start>.npz
    landscape.py fresh <ugrid|center>           "shift all" again on 3 x 10,240 other symbolic showers, for a baseline that
                                                the best-layout choice (made on the scoring showers) has not favoured

Table channels: log1p E of each species, combined encoded arrival time, expected count mu (all species).
Environment: slurm wrapper landscape.sh.
"""
import importlib.util, json, os, sys, time
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [R, R + "/scripts", R + "/scripts/paper2"]
spec = importlib.util.spec_from_file_location("s4", f"{R}/scripts/04_optimize_lbfgs_kernel.py")
S4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S4)
import modules.constants as C
import modules.optimize.objective as O
import modules.optimize.timing as TM
from modules.showers import kernel as K
from modules.geometry.placement import _ne_max_gap
from variant_recon import VariantRecon
import rv_plane_seed as PS

T22 = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/run22"
OUT = os.environ.get("LS_OUT", f"{T22}/landscape")
STARTS = ("ugrid", "center")
NS, BLOCK, SEED = 10240, 100, 0
SHIFTS = np.arange(-60, 61, 20)
dev = S4.DEVICE; t0 = time.time()
m = S4.load_tr_mountain(C.GEOMETRY_PATH_RESOLVED, C.GEOMETRY_GROUP, C.DET_KEY, east_entry=C.EAST_ENTRY,
                        layer_east_dx=C.LAYER_EAST_DX, n_planes=C.N_PLANES)
surface = S4.SurfaceUpMap.from_mountain(m, grid_h=256, grid_w=256).to(dev)
SETTINGS = dict(nearest=K.NEAREST, w1=K.NEAREST_W1, soft=K.NEAREST_SOFT, sigma=C.SIGMA_SPATIAL, k=C.KERNEL_INTERP_K,
                cap=C.KERNEL_INTERP_MAX, time=TM.MODEL, noise=TM.NOISE, run=C.RUN_LOCATION, n=NS)
assert K.NEAREST and K.NEAREST_W1 and K.NEAREST_SOFT == 5 and TM.MODEL == "mean" and TM.NOISE == 0, SETTINGS
assert O.UTILITY_MODE == "swgo_trigger" and O.TRIG_MODE == "step" and O.TRIG_THETA == 0.25


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


# ── positions ────────────────────────────────────────────────────────────────
def on_slope(xy):
    c = np.asarray(m.centroids_ENU)[:, :2]
    return np.sqrt(((np.asarray(xy)[:, None] - c[None]) ** 2).sum(-1).min(1)) <= _ne_max_gap(m)


def layout(path):
    e, n = S4.init_layout(m, path, "cpu")
    return torch.stack([e, n], 1).numpy()


def make_positions():
    """groups of positions, stored one after another; grp_<name> = (first column, count)"""
    P = {}
    lay = {s: layout(f"{T22}/lbfgs_{s}.pt") for s in STARTS}
    for s in STARTS:
        P[f"lay_{s}"] = lay[s]
    for s in STARTS:
        P[f"b200_{s}"] = layout(f"{T22}/b200_{s}.pt")
    e = np.arange(np.floor(m.east_lo / 50) * 50, m.east_hi + 50, 50.0)
    n = np.arange(np.floor(m.n_min / 50) * 50, m.n_max + 50, 50.0)
    g = np.stack(np.meshgrid(e, n), -1).reshape(-1, 2); P["grid50"] = g[on_slope(g)]
    extra = {}
    for s in STARTS:
        x = lay[s]; d = ((x - x.mean(0)) ** 2).sum(1)
        for w, k in (("centre", int(d.argmin())), ("edge", int(d.argmax()))):
            extra[f"det_{s}_{w}"] = k
            o = np.arange(-50, 51, 5.0); p = x[k] + np.stack(np.meshgrid(o, o), -1).reshape(-1, 2)
            P[f"patch_{s}_{w}"] = p[on_slope(p)]
            o = np.arange(-5, 5.01, 0.25); z = np.zeros_like(o)
            P[f"lineE_{s}_{w}"] = x[k] + np.stack([o, z], 1); P[f"lineN_{s}_{w}"] = x[k] + np.stack([z, o], 1)
    rng = np.random.default_rng(SEED)
    for s in STARTS:
        a = rng.uniform(0, 2 * np.pi, (2, len(lay[s])))
        d = np.stack([np.cos(a), np.sin(a)], -1); extra[f"dirs_{s}"] = d          # (2, 100, 2) unit vectors
        P[f"shift_{s}"] = np.concatenate([lay[s] + al * d[0] + be * d[1] for be in SHIFTS for al in SHIFTS])
    grp, xy, at = {}, [], 0
    for k, v in P.items():
        grp["grp_" + k] = np.array([at, len(v)]); xy.append(v); at += len(v)
    xy = np.concatenate(xy).astype(np.float32)
    np.savez(f"{OUT}/positions.npz", xy=xy, on=on_slope(xy), **grp, **extra)
    log(f"{len(xy)} positions, {-(-len(xy) // BLOCK)} blocks:", {k: int(v[1]) for k, v in grp.items()})


def load_positions():
    z = np.load(f"{OUT}/positions.npz"); return {k: z[k] for k in z.files}


def cols(P, name):
    a, n = P["grp_" + name]; return np.arange(a, a + n)


# ── showers ──────────────────────────────────────────────────────────────────
def corsika_events(max_deg=3.0):
    """as scripts/paper2/score_layouts_angles.py corsika_events (that script runs on import)"""
    import h5py
    from modules.surrogates import encode_primary
    H = S4.C8_DIR; F = {k: v.replace(".h5", "_test.h5") for k, v in S4.C8_FILES.items()}
    with h5py.File(f"{H}/{F['electron']}", "r") as f:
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
    keep = torch.nonzero(ang < max_deg).squeeze(1); pos = tpos[bi.cpu()[keep]]
    prim = encode_primary(dirs[keep], en[keep].float(), pdg[keep], pos, torch.as_tensor(m.centroids_ENU, dtype=torch.float32).mean(0))
    clouds, frames = [], None
    for si, sp in enumerate(C.SPECIES_NAMES):
        with h5py.File(f"{H}/{F[sp]}", "r") as f:
            P = int(f["shape"][1]); arr = np.zeros((len(keep), P, 5), np.float32)
            for r, i in enumerate(keep.tolist()):
                a = np.asarray(f["showers"][i], dtype=np.float32).reshape(-1, 5); arr[r, :len(a)] = a
        c = torch.as_tensor(arr); frames = S4.place_clouds_shower(c, pos, dirs[keep], event_ids=keep, species=si); clouds.append(c)
    bws = []                                              # widths once per shower (Stage 4 searches them at every pass)
    for c in clouds:
        bws.append(torch.cat([K.adaptive_bandwidths(c[lo:lo + 32].to(dev), C.KERNEL_INTERP_K, C.SIGMA_SPATIAL).cpu()
                              for lo in range(0, len(c), 32)]))
    return clouds, bws, prim, frames


def showers(src):
    if src == "c8":
        b = corsika_events()
    else:
        pool = S4.MainPool(m); b = pool.load(pool.n - NS, pool.n)
    log(f"{len(b[2])} {src} showers"); return b


# ── kernel table ─────────────────────────────────────────────────────────────
class PerSpecies(S4.BatchKernel):
    """the Stage 4 kernel, keeping each species' output before they are combined"""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.species_transform = self._keep

    def _keep(self, outs, *_):
        self.outs = outs; return outs


CH = [128]


@torch.no_grad()
def kernel_table(batch, xy):
    """(5, showers, positions) float32"""
    clouds, bws, prim, frames = batch; N = len(prim)
    xy = torch.as_tensor(xy, dtype=torch.float32, device=dev); out = np.empty((5, N, len(xy)), np.float32)
    lo = 0
    while lo < N:
        hi = min(lo + CH[0], N)
        try:
            k = PerSpecies([c[lo:hi].to(dev) for c in clouds], [w[lo:hi].to(dev) for w in bws], surface, False,
                           frames=frames[lo:hi].to(dev))
            y = k(None, xy[None])
            out[:, lo:hi] = torch.stack([o[..., 0] for o in k.outs] + [y[..., 1], k.mu]).cpu().numpy()
            lo = hi
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); CH[0] = max(1, int(CH[0] * 0.8)); log(f"out of GPU memory: sub-batch -> {CH[0]}")
    return out


def fingerprint():
    import hashlib
    return json.dumps(dict(SETTINGS, block=BLOCK, pos=hashlib.md5(load_positions()["xy"].tobytes()).hexdigest()), sort_keys=True)


def check_settings(src, write):
    f = f"{OUT}/{src}/settings.json"; fp = fingerprint()
    if not os.path.exists(f) and write:
        with open(f"{f}.{os.getpid()}", "w") as h:
            h.write(fp)
        os.replace(f"{f}.{os.getpid()}", f)
    assert open(f).read() == fp, f"the table in {OUT}/{src} was made with other settings or positions"


def cache(src, part=(0, 1), blocks=None):
    os.makedirs(f"{OUT}/{src}", exist_ok=True); check_settings(src, True)
    xy = load_positions()["xy"]; nb = -(-len(xy) // BLOCK)
    todo = [b for b in (range(*blocks) if blocks else range(nb)) if b < nb and b % part[1] == part[0]
            and not os.path.exists(f"{OUT}/{src}/b{b:03d}.npy")]
    log(f"{src}: {len(todo)} blocks to do")
    if not todo:
        return
    batch = showers(src)
    if not os.path.exists(f"{OUT}/{src}/prim.npy"):
        np.save(f"{OUT}/{src}/prim_{os.getpid()}.npy", batch[2].numpy()); os.replace(f"{OUT}/{src}/prim_{os.getpid()}.npy", f"{OUT}/{src}/prim.npy")
    for b in todo:
        t = kernel_table(batch, xy[b * BLOCK:(b + 1) * BLOCK]); tmp = f"{OUT}/{src}/tmp_{os.getpid()}.npy"
        np.save(tmp, t); os.replace(tmp, f"{OUT}/{src}/b{b:03d}.npy"); log(f"block {b} done")


# ── scoring from the table ───────────────────────────────────────────────────
class PlaneFit:
    """the seed of reconstruction B alone (plane fit through the hits), no network"""
    def __init__(self, base):
        self.base = base

    def bind(self, kern, prim):
        self.base.bind(kern, prim)

    def __call__(self, feats):
        d = PS.hits_seed_features(self.base.rows(feats))[1]
        return torch.cat([d, torch.full_like(d[:, :1], 0.5)], -1)


_B = VariantRecon(os.environ["GC_MODEL"], os.environ["GC_START"], surface)
RECON = dict(B=_B, plane=PlaneFit(_B))


class Table:
    def __init__(self, src, nblocks=None):
        check_settings(src, False)
        self.xy = torch.as_tensor(load_positions()["xy"], device=dev); nb = nblocks or -(-len(self.xy) // BLOCK)
        self.prim = torch.as_tensor(np.load(f"{OUT}/{src}/prim.npy"), device=dev)
        t = torch.empty((5, len(self.prim), min(nb * BLOCK, len(self.xy))), device=dev)
        for b in range(nb):
            a = torch.as_tensor(np.load(f"{OUT}/{src}/b{b:03d}.npy")); t[:, :, b * BLOCK:b * BLOCK + a.shape[2]] = a.to(dev)
        E = sum(torch.expm1(t[s].clamp(min=0)) for s in range(3))
        self.E, self.T, self.mu = torch.log1p(E), t[3], t[4]; log(f"table {src}: {tuple(self.E.shape)}")

    @torch.no_grad()
    def score(self, c, recon="B", rows=None, chunk=2560):
        """per shower: utility / 30, angle [deg], hits, for the layout made of columns c"""
        c = torch.as_tensor(np.asarray(c), device=dev); xy = self.xy[c]; rec = RECON[recon]; u, a, h = [], [], []
        idx = torch.arange(len(self.prim), device=dev) if rows is None else rows
        for i in idx.split(chunk):
            E, T, mu = (v[i][:, c] for v in (self.E, self.T, self.mu)); p = self.prim[i]
            r = S4.FixedResponse(torch.stack([E, T], -1), mu); hold = {}
            rec.bind(r, p)

            def call(f):
                hold["d"] = rec(f); return hold["d"]
            O.utility_of_xy(xy[:, 0], xy[:, 1], p, r, call); u.append(O.LAST["u"])
            d, t = (torch.nn.functional.normalize(v[:, :3], dim=-1) for v in (hold["d"], p))
            a.append(torch.rad2deg(2 * torch.atan2((d - t).norm(dim=-1), (d + t).norm(dim=-1))))
            h.append(((mu >= 1) & (T > 0)).sum(1))
        return torch.cat(u).double(), torch.cat(a), torch.cat(h)


KEYS = ("U", "dU", "se", "dUa", "sea", "dUb", "seb", "trig", "w025", "w05", "w1", "med",
        "dtrig", "strig", "dw025", "sw025", "dw1", "sw1")


def summary(s, b):
    """KEYS of scores s against the base scores b on the same showers; a / b: even / odd showers (to pick the best
    position on one half and score it on the other). Shares in % of all showers, med of the triggered."""
    ms = lambda x: (float(x.mean()), float(x.std() / len(x) ** 0.5))
    sh = lambda q: {k: 100.0 * v.double() for k, v in dict(trig=q[2] >= 3, w025=(q[2] >= 3) & (q[1] < 0.25),
                    w05=(q[2] >= 3) & (q[1] < 0.5), w1=(q[2] >= 3) & (q[1] < 1)).items()}
    d = O.TWO_TIER_SCALE * (s[0] - b[0]); S, B = sh(s), sh(b); t = s[2] >= 3
    return [O.TWO_TIER_SCALE * float(s[0].mean()), *ms(d), *ms(d[::2]), *ms(d[1::2]), *(float(S[k].mean()) for k in S),
            float(s[1][t].median()) if bool(t.any()) else np.nan, *ms(S["trig"] - B["trig"]), *ms(S["w025"] - B["w025"]), *ms(S["w1"] - B["w1"])]


def gate(src):
    P = load_positions(); T = Table(src, 5); ok = True
    doc = dict(sym=dict(ugrid=2.155, center=2.447), c8=dict(ugrid=1.666, center=1.908))[src]
    for s in STARTS:
        q = T.score(cols(P, f"b200_{s}")); U = 30 * float(q[0].mean()); good = abs(U - doc[s]) < 0.002; ok &= good
        log(f"b200_{s}: table U {U:.4f}, doc 10 {doc[s]}, triggered {100 * float((q[2] >= 3).double().mean()):.1f} %  {'ok' if good else 'FAIL'}")
    L = cols(P, "lay_ugrid"); g = P["grp_grid50"][0]; clouds, bws, prim, frames = showers(src); n = 1024
    sub = ([c[:n] for c in clouds], [w[:n] for w in bws], prim[:n], frames[:n])
    for tag, c in (("99", L[1:]), ("100", L), ("101", np.append(L, g)), ("moved", np.append(L[1:], g))):
        xy = T.xy[torch.as_tensor(c, device=dev)]; us = []
        S4.pool_utility(S4.LearnableXY(xy[:, 0].clone(), xy[:, 1].clone(), device=str(dev)).to(dev), sub, surface, _B, 64, False, collect=us)
        d = (torch.cat(us).double() - T.score(c)[0][:n]).abs(); bad = int((d > 1e-3).sum()); good = bad <= 2; ok &= good
        log(f"{tag} detectors: largest per-shower difference to a direct pass {float(d.max()):.2e}, {bad} of {n} above 1e-3  {'ok' if good else 'FAIL'}")
    t1 = time.time(); [T.score(L) for _ in range(5)]; torch.cuda.synchronize(); log(f"{(time.time() - t1) / 5:.3f} s per layout")
    log("GATE", "PASSED" if ok else "FAILED"); sys.exit(0 if ok else 1)


# ── the tests ────────────────────────────────────────────────────────────────
def orders(T, L, floor=20):
    """removal orders ranked on the even symbolic showers by the loss in U, recomputed every 10 removals"""
    half = torch.arange(0, len(T.prim), 2, device=dev); out = {}
    for name, sg in (("least", 1), ("most", -1)):
        keep, order = list(range(len(L))), []
        while len(keep) > floor:
            full = float(T.score(L[keep], rows=half)[0].mean())
            loss = np.array([full - float(T.score(L[[j for j in keep if j != k]], rows=half)[0].mean()) for k in keep])
            take = [keep[i] for i in np.argsort(sg * loss, kind="stable")[:min(10, len(keep) - floor)]]
            order += take; keep = [k for k in keep if k not in take]
        out[name] = order; log(f"removal order {name} done")
    rng = np.random.default_rng(SEED)
    out.update({f"random{i}": rng.permutation(len(L))[:len(L) - floor].tolist() for i in range(5)})
    return out


def evaluate(start, quick=False):
    P = load_positions(); L = cols(P, f"lay_{start}"); res = dict(keys=np.array(KEYS), layout=P["xy"][L])
    g = P["xy"][cols(P, "grid50")]; g50 = cols(P, "grid50"); g100 = g50[(g % 100 == 0).all(1)]
    res["grid50"], res["grid100"] = g, P["xy"][g100]
    st = 40 if quick else 1; order = None
    for src in ("sym", "c8"):
        T = Table(src); base = T.score(L); f = lambda c: summary(T.score(c), base)
        res[f"{src}_base"] = np.array(summary(base, base)); log(f"{src} {start}: U {res[f'{src}_base'][0]:.4f}")
        for w in ("centre", "edge"):
            k = int(P[f"det_{start}_{w}"]); res[f"det_{w}"] = k

            def mv(c):
                q = L.copy(); q[k] = c; return f(q)
            assert mv(L[k])[1] == 0
            res[f"{src}_move_{w}"] = np.array([mv(c) for c in g100[::st]])
            for t in ("patch", "lineE", "lineN"):
                c = cols(P, f"{t}_{start}_{w}"); res[f"{t}_{w}"] = P["xy"][c]; res[f"{src}_{t}_{w}"] = np.array([mv(q) for q in c[::st]])
            log(f"{src} move {w} done")
        S = cols(P, f"shift_{start}").reshape(len(SHIFTS), len(SHIFTS), -1); res["shift_off"] = (~P["on"][S]).sum(-1)
        res[f"{src}_shift"] = np.array([[f(c) for c in row] for row in S]); assert abs(res[f"{src}_shift"][3, 3, 1]) < 1e-9
        log(f"{src} shift done")
        res[f"{src}_add"] = np.array([f(np.append(L, c)) for c in g50[::st]]); log(f"{src} add done")
        x = P["xy"][L]; cid = np.stack([(x[:, 0] - m.east_lo) // 250, (x[:, 1] - m.n_min) // 250], 1).astype(int)
        cells = np.unique(cid, axis=0); mem = [(cid == c).all(1) for c in cells]
        res["cells"] = np.array([m.east_lo, m.n_min]) + 250.0 * cells; res["cell_n"] = np.array([q.sum() for q in mem])
        res[f"{src}_region"] = np.array([f(L[~q]) for q in mem])
        res[f"{src}_loo"] = np.array([f(np.delete(L, k)) for k in range(0, len(L), st)]); log(f"{src} regions, leave-one-out done")
        order = order or (orders(T, L) if not quick else {"random0": list(range(80))})
        rows = torch.arange(1, len(T.prim), 2, device=dev) if src == "sym" else torch.arange(len(T.prim), device=dev)
        for rc in ("B", "plane"):
            b = T.score(L, rc, rows)
            for nm, o in order.items():
                res[f"order_{nm}"] = np.array(o)
                res[f"{src}_removal_{rc}_{nm}"] = np.array([summary(T.score(np.setdiff1d(L, L[o[:i]]), rc, rows), b) for i in range(0, len(o) + 1, 1 if not quick else 20)])
            log(f"{src} removal {rc} done")
        del T; torch.cuda.empty_cache()
    np.savez(f"{OUT}/{'quick' if quick else 'eval'}_{start}.npz", **res); log("saved")


def fresh(start, nb=3):
    """the optimized layout and the 8 shifts of 20 and 60 m along one direction, on showers of the training pool (never
    used to choose the best layout; each at most a few times in 200 steps of 5,120), by direct table passes"""
    P = load_positions(); S = cols(P, f"shift_{start}").reshape(7, 7, -1)
    pick = [(3, 3)] + [(3 + b, 3 + a) for r in (1, 3) for a, b in ((r, 0), (-r, 0), (0, r), (0, -r))]
    xy = np.concatenate([P["xy"][S[i]] for i in pick]); pool = S4.MainPool(m); us = []
    for k in range(nb):
        lo = 100_000 * (k + 1); b = pool.load(lo, lo + NS); T = Table.__new__(Table)
        t = torch.cat([torch.as_tensor(kernel_table(b, xy[j:j + BLOCK])) for j in range(0, len(xy), BLOCK)], 2).to(dev)
        T.xy = torch.as_tensor(xy, device=dev); T.prim = b[2].to(dev)
        T.E = torch.log1p(sum(torch.expm1(t[s].clamp(min=0)) for s in range(3))); T.T, T.mu = t[3], t[4]
        us.append(torch.stack([30 * T.score(np.arange(100 * j, 100 * j + 100))[0] for j in range(len(pick))]).cpu()); log(f"set {k}: U {us[-1].mean(1).numpy().round(3)}")
        np.savez(f"{OUT}/fresh_{start}.npz", u=torch.cat(us, 1).numpy().astype(np.float32), shift=np.array([(SHIFTS[j], SHIFTS[i]) for i, j in pick]))
    u = torch.cat(us, 1); d = u[1:] - u[:1]; se = d.std(1) / d.shape[1] ** 0.5
    log(f"optimum U {float(u[0].mean()):.3f} +- {float(u[0].std() / u.shape[1] ** 0.5):.3f}")
    for (i, j), x, e in zip(pick[1:], d.mean(1), se):
        log(f"shift ({SHIFTS[j]}, {SHIFTS[i]}) m: dU {float(x):+.3f} +- {float(e):.3f}")
    for q, nm in ((d[:4], "20 m"), (d[4:], "60 m")):
        v = q.mean(0); log(f"mean over the four {nm} shifts: {float(v.mean()):+.3f} +- {float(v.std() / len(v) ** 0.5):.3f}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); a = sys.argv[1:]
    opt = lambda k: a[a.index(k) + 1] if k in a else None
    if a[0] == "positions":
        make_positions()
    elif a[0] == "cache":
        cache(a[1], tuple(map(int, opt("--part").split("/"))) if opt("--part") else (0, 1),
              tuple(map(int, opt("--blocks").split(":"))) if opt("--blocks") else None)
    elif a[0] == "gate":
        gate(a[1])
    elif a[0] == "eval":
        evaluate(a[1], "--quick" in a)
    elif a[0] == "fresh":
        fresh(a[1])
