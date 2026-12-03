"""Stage 4: optimise the detector layout against the kernel (or the Stage 2 surrogate) and the frozen recon.

Per step: a fresh slice of --batch-events Stage-1 showers (the main pool), U = utility_of_xy (mode from
TAMBOPT_UTILITY), backward in sub-batches of --chunk, Adam on (East, North), projection onto the mesh. The best layout
is chosen on a fixed scoring set at the end of the pool (--n-score). Optional: chunked L-BFGS polish (--lbfgs-chunks),
cosmic background (--bg-window-ns), kNN 2-of-3 gate (--gate knn23), the Stage 2 surrogate as the response
(--response surrogate), frozen unseen detectors (--freeze-unseen), straight-through Poisson-drawn counts (--counting
poisson), K-times larger batches in sub-batches (--accum K), a step size that drops when the scoring-set U stalls
(--plateau-every), plain gradient ascent instead of Adam (--optim sgd). Resumes from opt_state.pt / lbfgs_state.pt.
Output: <OPT_FOLDER>_lbfgs_kernel_<suffix>/layout_best.pt, optimize_log.json, layout_density.png.

    python scripts/04_optimize_lbfgs_kernel.py --precompute-bw <species index>      # once per run (kernel widths)
    sbatch slurm/kernel_opt_run19.sh <grid|center> <utility> [lambda] [lr] [steps]   # see that script
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from _pathfix import V6_ROOT  # noqa: F401 — idempotent, registers v6 root

import numpy as np
import showerdata
import torch

import modules  # noqa: F401 — package import; keeps modules on the path
from modules.constants import (
    N_DETECTORS, GEOMETRY_PATH_RESOLVED, GEOMETRY_GROUP, DET_KEY,
    EAST_ENTRY, LAYER_EAST_DX, N_PLANES, RECON_FOLDER, OPT_FOLDER,
    T_LOG_SCALE, KERNEL_INTERP_K, SIGMA_SPATIAL,
)
from modules.constants import (
    DUAL_SHOWER_CACHE_PATH, DATASET_FRACTION, NUM_SHOWERS, SPECIES_NAMES,
    TRAINING_DATASET_FOLDER, FNN_FOLDER, LOG_E_MIN, LOG_E_MAX,
)
from modules.data.dataset_builder import compute_labels_batch, place_clouds_shower, _load_corpus_metadata
from modules.showers.kernel import adaptive_bandwidths
from modules.surrogates import combine_species_outputs
from modules.layouts import LearnableXY
from modules.geometry import load_tr_mountain, SurfaceUpMap
from modules.geometry import project_to_mountain_ne, sample_initial_layout_ne
from modules.optimize import utility_of_xy
from modules.optimize.background import add_background, window_centres, knn_pairs, knn_gate, axis_distance
from modules.optimize.counting import expected_counts, CountingTransform
from modules.optimize.objective import UTILITY_MODE, TWO_TIER_SCALE
import modules.optimize.objective as OBJ
from modules.optimize.cable import cable_length
import modules.optimize.timing as TIMING
from modules.optimize.construction import ConstructionCost, parse as parse_construct
from modules.surrogates import load_dual_surrogate
from modules.surrogates import build_recon_from_ckpt

# plots/lib/opt_plotting.py (loaded by path): plot_density_heatmap for layout_density.png.
_plt_spec = importlib.util.spec_from_file_location(
    "opt_plotting", os.path.join(V6_ROOT, "plots", "lib", "opt_plotting.py"))
_opt_plotting = importlib.util.module_from_spec(_plt_spec)
_plt_spec.loader.exec_module(_opt_plotting)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 4200
NAN_MAX_SKIPS = 30     # consecutive non-finite steps (each a fresh batch, same layout) before the run gives up
# Cable cost (TAMBOPT_CABLE_LAMBDA > 0): the objective becomes U - 30 (lambda L / L_ref + spacing / d_min^2), L the 3-D
# minimum-spanning-tree length over the detectors, L_ref that of the grid baseline grid_n99 (modules/optimize/cable.py).
# 0 = off: nothing below changes.
CABLE_LAMBDA = float(os.environ.get("TAMBOPT_CABLE_LAMBDA", "0"))
CABLE_DMIN = float(os.environ.get("TAMBOPT_CABLE_DMIN", "5"))


# ── Main pool: the Stage-1 events ─────────────────────────────────────────────
# Step 1 keeps the first k_sp events of each species block. Every step draws a fresh contiguous slice (corpus order
# is random: corr(index, log E) ~ 0); a fixed slice at the end is the scoring set that picks the best layout.
# Held-out scoring uses the separate held-out corpus, so nothing overlaps.
MAX_SHOWERS = (0 if DATASET_FRACTION >= 1.0 else
               int(DATASET_FRACTION * len(SPECIES_NAMES) * NUM_SHOWERS))


def bw_path(species):
    return os.path.join(TRAINING_DATASET_FOLDER,
                        f"kernel_bw_k{KERNEL_INTERP_K}_{species}.npy")


class MainPool:
    """Random access to the Stage-1 events' placed clouds and precomputed widths."""

    def __init__(self, mountain):
        self.meta = _load_corpus_metadata(mountain, DUAL_SHOWER_CACHE_PATH, MAX_SHOWERS)
        self.n = self.meta.k_sp
        self.bw = None
        if KERNEL_INTERP_K:
            paths = [bw_path(s) for s in SPECIES_NAMES]
            missing = [p for p in paths if not os.path.exists(p)]
            if missing:
                raise FileNotFoundError(f"bandwidth cache missing, run --precompute-bw: {missing}")
            self.bw = [np.load(p, mmap_mode="r") for p in paths]

    def clouds(self, s, a, b, with_frames=False):
        """Species s, events [a, b), placed in the shower frame. Event ids are the row within the species
        block, as in Stage 1."""
        m = self.meta
        pts = showerdata.load(DUAL_SHOWER_CACHE_PATH, start=s * m.per_sp + a,
                              stop=s * m.per_sp + b).points
        c = torch.as_tensor(pts, dtype=torch.float32)
        fr = place_clouds_shower(c, m.positions[a:b], m.dirs[a:b], event_ids=torch.arange(a, b), species=s)
        return (c, fr) if with_frames else c

    def load_prim(self, a, b):
        """Events [a, b): primaries only (the surrogate response needs no clouds)."""
        return [], [], self.meta.primaries[a:b], None

    def load(self, a, b):
        """Events [a, b): per-species clouds and widths (CPU), and primaries.
        Events with a non-finite cloud in any species are dropped (as load_events)."""
        placed = [self.clouds(s, a, b, with_frames=True) for s in range(len(SPECIES_NAMES))]
        clouds = [c for c, _ in placed]
        frames = placed[0][1]                     # per event, identical for every species
        # Widths are stored at the file's padded width; trailing slots are padding.
        bws = ([torch.from_numpy(np.asarray(w[a:b, :c.shape[1]], dtype=np.float32))
                for w, c in zip(self.bw, clouds)]
               if self.bw is not None else [None] * len(clouds))
        prim = self.meta.primaries[a:b]
        keep = torch.ones(b - a, dtype=torch.bool)
        for c in clouds:
            keep &= torch.isfinite(c).all(dim=(1, 2))
        if not keep.all():
            clouds = [c[keep] for c in clouds]
            bws = [w[keep] if w is not None else None for w in bws]
            prim = prim[keep]
            frames = frames[keep] if frames is not None else None
        return clouds, bws, prim, frames


C8_DIR = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/hhanif/tambo_simulations_for_training/h5_files_v3"
C8_FILES = {"electron": "combined_electrons.h5", "muon": "combined_muons.h5", "photon": "combined_photons.h5"}


class C8Pool:
    """--pool c8: CORSIKA 8 training showers (combined_<species>.h5; disjoint from the *_test.h5 showers of the paper's
    CORSIKA scoring), each placed at the decay vertex of the run's tau with the closest direction (within max_deg), own
    direction and energy (as scripts/paper2/ft_c8.py). Up to n_max showers held in memory in a random order, so a
    window [a, b) is a random sample and the scoring set at the end is held out. Same interface as MainPool."""

    def __init__(self, mountain, n_max, seed, max_deg=3.0):
        import h5py
        import modules.constants as C
        from modules.surrogates import encode_primary
        t0 = time.time()
        with h5py.File(f"{C8_DIR}/{C8_FILES['electron']}", "r") as f:
            dirs = torch.as_tensor(f["directions"][:], dtype=torch.float32)
            en = torch.as_tensor(f["energies"][:, 0])
            pdg = torch.as_tensor(f["pdg"][:].astype(np.int64))
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        with h5py.File(C.TAU_WHOLESKY_PATH, "r") as f:
            tpos = np.asarray(f["position"][...]).T; tdir = np.asarray(f["direction"][...]).T
            te = np.asarray(f["energy"][...])
        k = (te >= 10 ** LOG_E_MIN) & (te <= 10 ** LOG_E_MAX)
        tpos = torch.as_tensor(tpos[k], dtype=torch.float32)
        tdir = torch.as_tensor(tdir[k], dtype=torch.float32).to(DEVICE)
        tdir = tdir / tdir.norm(dim=1, keepdim=True)
        d = dirs.to(DEVICE)
        bc = torch.full((len(d),), -2.0, device=DEVICE); bi = torch.zeros(len(d), dtype=torch.long, device=DEVICE)
        for lo in range(0, tdir.shape[0], 5_000):
            c, j = (d @ tdir[lo:lo + 5_000].T).max(1)
            u = c > bc; bc[u] = c[u]; bi[u] = j[u] + lo
        ang = torch.rad2deg(torch.arccos(bc.clamp(-1, 1))).cpu()
        keep = torch.nonzero(ang < max_deg).squeeze(1)
        rng = np.random.default_rng(seed)
        keep = keep[torch.as_tensor(rng.permutation(len(keep))[:n_max])].sort().values     # sorted: fast h5 reads
        pos = tpos[bi.cpu()[keep]]
        centre = torch.as_tensor(mountain.centroids_ENU, dtype=torch.float32).mean(0)
        prim = encode_primary(dirs[keep], en[keep].float(), pdg[keep], pos, centre)
        clouds, frames = [], None
        for si, sp in enumerate(SPECIES_NAMES):
            with h5py.File(f"{C8_DIR}/{C8_FILES[sp]}", "r") as f:
                P = int(f["shape"][1]); ds = f["showers"]
                arr = np.zeros((len(keep), P, 5), np.float32)
                for r, i in enumerate(keep.tolist()):
                    a = np.asarray(ds[i], dtype=np.float32).reshape(-1, 5); arr[r, :len(a)] = a
            c = torch.as_tensor(arr)
            frames = place_clouds_shower(c, pos, dirs[keep], event_ids=keep, species=si)
            clouds.append(c)
            print(f"[c8 pool] {sp}: {tuple(c.shape)}  {time.time() - t0:.0f}s", flush=True)
        perm = torch.as_tensor(rng.permutation(len(keep)))                   # random order in memory
        self.clouds = [c[perm] for c in clouds]
        self.prim, self.frames = prim[perm], frames[perm]
        self.n = len(keep)
        print(f"[c8 pool] {self.n} CORSIKA 8 training showers within {max_deg} deg of a tau direction "
              f"({int((ang < max_deg).sum())} available)", flush=True)

    def load_prim(self, a, b):
        return [], [], self.prim[a:b], None

    def load(self, a, b):
        return [c[a:b] for c in self.clouds], [None] * len(self.clouds), self.prim[a:b], self.frames[a:b]


class BatchKernel:
    """Kernel forward for one sub-batch of pool events, same call signature as
    KernelDualLabels: (primary_batch, xy_batch) -> (B, n_det, 2) log-encoded."""

    def __init__(self, clouds, bws, surface, differentiable, frames=None, species_transform=None, rho_shift=0.0):
        self.clouds, self.bws, self.frames = clouds, bws, frames
        self.rho_shift = rho_shift                        # hit-boundary term: signals read this far further from the axis
        self.surface, self.differentiable = surface, differentiable
        self.species_transform = species_transform        # e.g. counting.CountingTransform; None = unchanged

    def __call__(self, primary_batch, xy_batch):
        e_det, n_det = xy_batch[0, :, 0], xy_batch[0, :, 1]
        outs, moms = [], []
        lead = TIMING.enabled()
        for c, w in zip(self.clouds, self.bws):
            mom = {} if lead else None
            E, T = compute_labels_batch(c, e_det, n_det, self.surface,
                                        differentiable=self.differentiable, bandwidth=w,
                                        frames=self.frames, moments=mom, rho_shift=self.rho_shift)
            outs.append(torch.stack([torch.log1p(E), torch.log1p(T * T_LOG_SCALE)], dim=-1))
            moms.append(mom)
        if UTILITY_MODE == "swgo_trigger" or lead:        # expected detected particles (2 m^2), with gradients
            if lead and self.frames is not None:          # time models: r with its gradient (mu's per-species scale)
                from modules.data.dataset_builder import detectors_in_frames
                r = detectors_in_frames(e_det, n_det, self.surface, self.frames)[0].float()
            else:
                r = axis_distance(e_det, n_det, self.surface, self.frames) if self.frames is not None else None
            mus = expected_counts(outs, r)
            self.mu = sum(mus)
        if lead:                                          # TAMBOPT_TIME_MODEL=mean / lead: modules/optimize/timing.py
            timed = torch.stack([o[..., 1] > 0 for o in outs]).any(0)
            T = TIMING.arrival(moms, mus, timed)
            enc = torch.log1p(T * T_LOG_SCALE)
            outs = [torch.stack([o[..., 0], torch.where(o[..., 1] > 0, enc, torch.zeros_like(enc))], -1)
                    for o in outs]
        if self.species_transform is not None:
            outs = self.species_transform(outs, e_det, n_det, self.frames)
        return combine_species_outputs(*outs)


class SurrogateResponse:
    """Stage 2 hurdle surrogate as the detector response, thresholded at P(lit) >= p_min
    (as MultiSpeciesSurrogate.forward_thresholded): same call signature as BatchKernel. Also sets `mu`, the expected
    detected particles per detector (counting.expected_counts on the per-species lit values, band scaling: no shower
    frame, r = None), differentiable, for the swgo_trigger utility, as BatchKernel does."""

    def __init__(self, surrogate, p_min):
        self.surrogate, self.p_min = surrogate, p_min
        self.mu = None

    def __call__(self, primary_batch, xy_batch):
        preds, t_min = [], None
        for m in self.surrogate.models:
            p, v = m.forward_parts(primary_batch, xy_batch)
            n_s = torch.where(p[..., 0] >= self.p_min, torch.expm1(v[..., 0]).clamp(min=0.0), torch.zeros_like(v[..., 0]))
            preds.append(torch.stack([torch.log1p(n_s), torch.zeros_like(n_s)], -1))
            t_s = torch.where(p[..., 1] >= self.p_min, v[..., 1].clamp(min=0.0), torch.full_like(v[..., 1], float("inf")))
            t_min = t_s if t_min is None else torch.minimum(t_min, t_s)
        t_min = torch.where(torch.isfinite(t_min), t_min, torch.zeros_like(t_min))
        self.mu = sum(expected_counts(preds, None, species=self.surrogate.species))
        n_tot = sum(torch.expm1(q[..., 0]) for q in preds)
        return torch.stack([torch.log1p(n_tot), t_min], dim=-1)


class NoisyGated:
    """Wraps a response (BatchKernel / SurrogateResponse): adds cosmic-ray background in one readout window of
    `window_ns` around the shower's earliest hit (modules/optimize/background.py) and applies the kNN 2-of-3 gate
    (a detector is read out iff >= 2 of {itself, its 2 nearest neighbours} have E' > 0.001, else E = T = 0).
    The gate's forward value is always the exact rule; with `straight_through` its gradient is a soft count's.
    Keeps the read-out fraction and ghosts per event of the last call for logging."""

    def __init__(self, base, window_ns, gate, gen, t_fallback_us, straight_through):
        self.base, self.window_ns, self.gate, self.gen = base, window_ns, gate, gen
        self.t_fallback, self.st = t_fallback_us, straight_through
        self.read, self.ghosts, self.seen = 1.0, 0.0, None
        self.gate_mask = None                     # (B, nd) read-out mask of the last call (TAMBOPT_TRIG_GATED)

    def __call__(self, primary_batch, xy_batch):
        out = self.base(primary_batch, xy_batch)
        self.mu = getattr(self.base, "mu", None)                          # swgo_trigger: expected counts, ungated
        E = torch.expm1(out[..., 0].clamp(min=0.0))
        t = torch.expm1(out[..., 1].clamp(min=0.0))                     # us
        timed = out[..., 1] > 0
        if self.window_ns > 0:
            t_c = window_centres(t.detach(), timed, self.t_fallback)
            E, t, _, has_bg = add_background(E, t, timed, t_c, self.window_ns, self.gen)
            ghost = has_bg & ~timed
        else:
            ghost = torch.zeros_like(timed)
        if self.gate == "knn23":
            hard, st = knn_gate(E.detach() if not self.st else E, knn_pairs(xy_batch[0, :, 0], xy_batch[0, :, 1]))
            E, t = E * (st if self.st else hard), t * hard
            self.gate_mask = st if self.st else hard
            self.read = float(hard.mean())
            self.ghosts = float((ghost & (hard > 0)).float().sum(1).mean())
        else:
            self.read, self.ghosts = 1.0, float(ghost.float().sum(1).mean())
        self.seen = (E.detach() > 1e-3).any(0)                            # (nd,) read out with signal in some shower
        return torch.stack([torch.log1p(E), torch.log1p(t)], dim=-1)


def pool_utility(xy_module, batch, surface, recon, chunk, backward, resp=None, gen=None, collect=None):
    """U over a pool batch, sub-batch by sub-batch. U is a mean of per-event terms,
    so weighting each sub-batch by its share and calling backward per sub-batch
    gives the full-batch gradient with memory set by `chunk`, not the batch.
    `resp` (dict: surrogate, p_min, window_ns, gate, t_fallback_us) selects the response
    and the background / gate; `gen` is the background's random generator."""
    clouds, bws, prim, frames = batch
    N = prim.shape[0]
    tot = dict(U=0.0, r_mean=0.0, u_theta=0.0, u_phi=0.0, u_e=0.0, read=0.0, ghosts=0.0, seen=None)
    ctx = torch.enable_grad() if backward else torch.no_grad()
    with ctx:
        for lo in range(0, N, chunk):
            hi = min(lo + chunk, N)
            if resp is not None and resp["surrogate"] is not None:
                kern = SurrogateResponse(resp["surrogate"], resp["p_min"])
            else:
                # --counting poisson: Poisson-drawn particle counts per species (drawn from `gen`), straight-through
                # (the gradient of the expected counts) when differentiating
                cnt = (CountingTransform(surface, gen, "poisson", straight_through=backward)
                       if resp is not None and resp.get("counting") == "poisson" else None)
                kern = BatchKernel([c[lo:hi].to(DEVICE, non_blocking=True) for c in clouds],
                                   [w[lo:hi].to(DEVICE) if w is not None else None for w in bws],
                                   surface, differentiable=backward,
                                   frames=None if frames is None else frames[lo:hi].to(DEVICE), species_transform=cnt)
            if resp is not None and (resp["window_ns"] > 0 or resp["gate"] != "none" or resp.get("track_seen")):
                kern = NoisyGated(kern, resp["window_ns"], resp["gate"], gen, resp["t_fallback_us"],
                                  straight_through=backward)
            x, y = xy_module()
            p_lo = prim[lo:hi].to(DEVICE)
            if hasattr(recon, "bind"):                    # --recon-type analytic: counts and truth of this sub-batch
                recon.bind(kern, p_lo)
            U, r, parts = utility_of_xy(x, y, p_lo, kern, recon)
            if collect is not None:                       # per-shower utility (swgo_trigger), in pool order
                collect.append(OBJ.LAST["u"])
            share = (hi - lo) / N
            if backward:
                (-share * U).backward()
            tot["U"] += share * float(U)
            tot["r_mean"] += share * float(r.mean())
            for k in ("u_theta", "u_phi", "u_e"):
                tot[k] += share * float(parts[k])
            tot["read"] += share * getattr(kern, "read", 1.0)
            tot["ghosts"] += share * getattr(kern, "ghosts", 0.0)
            sn = getattr(kern, "seen", None)
            if sn is not None:
                tot["seen"] = sn if tot["seen"] is None else (tot["seen"] | sn)
    return tot


def precompute_bandwidths(mountain, species_index, block=512):
    """Write one species' interpolated-kernel widths for the whole pool to a
    float16 .npy (resumable: a progress file records the next event)."""
    pool = MainPool.__new__(MainPool)
    pool.meta = _load_corpus_metadata(mountain, DUAL_SHOWER_CACHE_PATH, MAX_SHOWERS)
    pool.n, pool.bw = pool.meta.k_sp, None
    name = SPECIES_NAMES[species_index]
    final = bw_path(name)
    if os.path.exists(final):
        print(f"[bw] {final} exists")
        return
    part, prog = final + ".partial", final + ".progress"
    n_pts = showerdata.load(DUAL_SHOWER_CACHE_PATH, start=0, stop=1).points.shape[1]
    if os.path.exists(part):
        out = np.lib.format.open_memmap(part, mode="r+")
        start = int(open(prog).read()) if os.path.exists(prog) else 0
    else:
        out = np.lib.format.open_memmap(part, mode="w+", dtype=np.float16,
                                        shape=(pool.n, n_pts))
        start = 0
    print(f"[bw] {name}: events {start}..{pool.n} of pool, k={KERNEL_INTERP_K} -> {final}")
    t0 = time.time()
    for a in range(start, pool.n, block):
        b = min(a + block, pool.n)
        c = pool.clouds(species_index, a, b).to(DEVICE)
        if c.shape[1] > n_pts:
            raise RuntimeError(f"events {a}..{b} padded to {c.shape[1]} > {n_pts} points")
        h = adaptive_bandwidths(c, KERNEL_INTERP_K, SIGMA_SPATIAL)
        out[a:b, :c.shape[1]] = h.clamp(max=6e4).cpu().numpy().astype(np.float16)
        out.flush()
        with open(prog, "w") as f:
            f.write(str(b))
        if (a // block) % 20 == 0:
            print(f"  [bw] {b}/{pool.n}  {(time.time() - t0) / (b - start):.4f}s/event", flush=True)
    del out
    os.replace(part, final)
    os.remove(prog)
    print(f"[bw] wrote {final}")


def lr_at(args, epoch):
    """--lr, or with --lr-final a log-linear decay from --lr (first step) to --lr-final (last step).
    A pure function of the step, so a requeued run resumes on the same schedule."""
    if args.lr_final is None or args.epochs <= 1:
        return args.lr
    f = min(max(epoch / (args.epochs - 1), 0.0), 1.0)
    return args.lr * (args.lr_final / args.lr) ** f


class CableCost:
    """The cable penalty in units of U, 30 (CABLE_LAMBDA L / L_ref + spacing / CABLE_DMIN^2); L_ref = the MST length of
    grid_n99 (the grid of make_triplets.py: seed 0, 99 detectors)."""

    def __init__(self, mountain, surface):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            e, n = init_layout(mountain, "grid", DEVICE, 99)
        self.surface = surface
        with torch.no_grad():
            self.l_ref = float(cable_length(e, n, surface, CABLE_DMIN)[0])
        print(f"[cable] lambda={CABLE_LAMBDA:g}  d_min={CABLE_DMIN:g} m  L_ref (grid_n99) = {self.l_ref / 1e3:.2f} km")

    def __call__(self, x, y):
        """(penalty tensor, {cable_km})."""
        L, h = cable_length(x, y, self.surface, CABLE_DMIN)
        return TWO_TIER_SCALE * (CABLE_LAMBDA * L / self.l_ref + h / CABLE_DMIN ** 2), dict(cable_km=float(L) / 1e3)


class Penalties:
    """The active layout penalties (cable, construction terms) as one: (summed penalty tensor, merged info dict)."""

    def __init__(self, terms):
        self.terms = terms

    def __call__(self, x, y):
        pens, info = [], {}
        for t in self.terms:
            p, i = t(x, y)
            pens.append(p)
            info.update(i)
        return sum(pens), info


def make_penalties(mountain, surface):
    """Penalties for TAMBOPT_CABLE_LAMBDA / TAMBOPT_CONSTRUCT, or None (the objective is then the plain utility)."""
    terms = []
    if CABLE_LAMBDA > 0:
        terms.append(CableCost(mountain, surface))
    if parse_construct():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            e, n = init_layout(mountain, "grid", DEVICE, 99)
        terms.append(ConstructionCost(mountain, surface, (e, n)))
    return Penalties(terms) if terms else None


AUTO_CHUNK_START = 256        # --chunk 0 / --score-chunk 0: start here, x AUTO_CHUNK_BACKOFF on CUDA out-of-memory
AUTO_CHUNK_BACKOFF = 0.8      # steps of 20 %: ends within ~20 % of the largest sub-batch that fits (halving: up to 2x)


def pool_utility_auto(args, attr, xy_module, batch, surface, recon, backward, resp=None, genf=None, collect=None):
    """pool_utility with the sub-batch size args.<attr> ('chunk' or 'score_chunk') chosen from the GPU's memory: on a
    CUDA out-of-memory error the gradients accumulated so far by this call are restored, the size is cut by
    AUTO_CHUNK_BACKOFF (kept for
    the rest of the run) and the call is repeated with a fresh generator from genf, so the result is the same as a
    run started at the smaller size. The sub-batch size only sets memory; the utility and its gradient are exact."""
    saved = [None if p.grad is None else p.grad.detach().clone() for p in xy_module.parameters()] if backward else None
    while True:
        try:
            return pool_utility(xy_module, batch, surface, recon, getattr(args, attr), backward, resp=resp,
                                gen=genf() if genf is not None else None, collect=collect)
        except torch.OutOfMemoryError:
            if collect is not None:
                collect.clear()
            n = getattr(args, attr)
            if n <= 1:
                raise
            if backward:
                for p, g in zip(xy_module.parameters(), saved):
                    p.grad = None if g is None else g.clone()
            torch.cuda.empty_cache()
            setattr(args, attr, max(1, min(n - 1, int(n * AUTO_CHUNK_BACKOFF))))
            print(f"  [auto chunk] out of GPU memory at {attr}={n}: -> {getattr(args, attr)}", flush=True)


CLIP_U_MIN = 1e-6      # --clip-shower-pct: showers with a per-shower utility below this give no gradient (not computed)


def pool_utility_clipped(args, xy_module, batch, surface, recon):
    """--clip-shower-pct q: the step gradient with every shower's own gradient clipped to the q-th percentile of the
    per-shower gradient norms of the batch's ACTIVE showers (per-shower utility > CLIP_U_MIN; the others are skipped,
    their gradient is ~0). A few showers with a nearly degenerate plane-fit seed otherwise carry the whole batch
    gradient (docs/10_recon-decision-run22.md). One no-grad pass for the utilities, then one backward pass per active
    shower; kernel response only (no background / gate / surrogate). Returns the totals of the no-grad pass plus
    clip_thr, clip_share (of all showers), clip_active."""
    us = []
    tot = pool_utility_auto(args, "score_chunk", xy_module, batch, surface, recon, backward=False, collect=us)
    u = torch.cat(us); N = int(u.numel())
    act = torch.nonzero(u > CLIP_U_MIN).squeeze(1).tolist()
    clouds, bws, prim, frames = batch
    params = list(xy_module.parameters()); sizes = [p.numel() for p in params]
    G = torch.zeros(len(act), sum(sizes), device=DEVICE)
    for j, i in enumerate(act):
        for p in params:
            p.grad = None
        sub = ([c[i:i + 1] for c in clouds], [w[i:i + 1] if w is not None else None for w in bws], prim[i:i + 1],
               None if frames is None else frames[i:i + 1])
        pool_utility(xy_module, sub, surface, recon, 1, True)
        G[j] = torch.cat([p.grad.detach().flatten() for p in params])
    bad = ~torch.isfinite(G).all(1)
    G[bad] = 0.0                                          # a non-finite shower gradient is dropped, not the step
    n = G.norm(dim=1)
    thr = torch.quantile(n, args.clip_shower_pct / 100.0) if len(act) else n.new_zeros(())
    sc = torch.clamp(thr / n.clamp(min=1e-30), max=1.0)
    g = (G * sc[:, None]).sum(0) / max(N, 1)
    if getattr(args, "hit_boundary", 0) > 0:                 # + the hit-boundary term (unclipped: it is bounded)
        gb, info = boundary_grad_auto(xy_module, batch, surface, recon, args.hit_boundary, max(args.score_chunk, 1))
        tot.update(info); g = g + gb.to(g.dtype)
    for p, gp in zip(params, torch.split(g, sizes)):
        p.grad = gp.reshape(p.shape).clone()
    tot.update(clip_thr=float(thr), clip_share=float((sc < 1).sum()) / max(N, 1), clip_active=len(act),
               clip_dropped=int(bad.sum()), clip_gnorm=float(g.norm()), clip_raw_gnorm=float((G.sum(0) / max(N, 1)).norm()))
    return tot


class FixedResponse:
    """A prepared response (B, nd, 2) with its expected counts, in place of a kernel (boundary_grad)"""
    def __init__(self, out, mu):
        self.out, self.mu = out, mu

    def __call__(self, primary_batch, xy_batch):
        return self.out


def boundary_grad(xy_module, batch, surface, recon, b, chunk=256, rows=512):
    """--hit-boundary b: the gradient term for hits switching on or off, which backpropagation cannot see (the
    nearest-point signal is piecewise constant). Per shower s and detector i, the signal is read also at the detector's
    axis distance rho - b and rho + b (same depth and position; BatchKernel rho_shift). Where the hit status (count >= 1
    and timed) differs between the two readings, the per-shower utility is evaluated twice with only this detector's
    signal swapped, and (u(rho + b) - u(rho - b)) / 2b is the utility's slope in rho_si; backpropagation through
    detectors_in_frames carries it to the positions. Returns (d(-U)/d(x, y) flattened like the parameters, info).
    Forward passes only for the readings and the utilities; kernel response, swgo_trigger utility."""
    from modules.data.dataset_builder import detectors_in_frames
    clouds, bws, prim, frames = batch
    N = prim.shape[0]; x, y = xy_module(); nd = x.numel()
    coef = torch.zeros(N, nd, device=DEVICE); n_cand = n_show = 0
    with torch.no_grad():
        for lo in range(0, N, chunk):
            hi = min(lo + chunk, N); p = prim[lo:hi].to(DEVICE); B = hi - lo
            cl = [c[lo:hi].to(DEVICE, non_blocking=True) for c in clouds]
            bw = [w[lo:hi].to(DEVICE) if w is not None else None for w in bws]
            fr = None if frames is None else frames[lo:hi].to(DEVICE)
            xyb = torch.stack([x, y], -1).unsqueeze(0).expand(B, -1, -1)
            read = {}
            for key, sh in (("0", 0.0), ("m", -b), ("p", b)):
                kern = BatchKernel(cl, bw, surface, differentiable=False, frames=fr, rho_shift=sh)
                out = kern(p, xyb)
                read[key] = (out, kern.mu, (kern.mu >= 1) & (out[..., 1] > 0))
            cand = read["m"][2] != read["p"][2]
            cand &= ((read["0"][2].sum(1) + cand.sum(1)) >= 3)[:, None]      # showers that can reach 3 hits
            idx = torch.nonzero(cand); n_cand += len(idx); n_show += int(cand.any(1).sum())
            for r0 in range(0, len(idx), rows):
                si, di = idx[r0:r0 + rows, 0], idx[r0:r0 + rows, 1]; ar = torch.arange(len(si), device=DEVICE)
                us = []
                for key in ("m", "p"):
                    out, mu = read["0"][0][si].clone(), read["0"][1][si].clone()
                    out[ar, di] = read[key][0][si, di]; mu[ar, di] = read[key][1][si, di]
                    fixed = FixedResponse(out, mu)
                    if hasattr(recon, "bind"):
                        recon.bind(fixed, p[si])
                    utility_of_xy(x, y, p[si], fixed, recon)
                    us.append(OBJ.LAST["u"].clone())
                coef[lo + si, di] = ((us[1] - us[0]) / (2.0 * b)).to(coef.dtype)
    gx, gy = torch.zeros_like(x), torch.zeros_like(y)
    if frames is not None and n_cand:
        for lo in range(0, N, chunk):
            hi = min(lo + chunk, N)
            if not bool((coef[lo:hi] != 0).any()):
                continue
            with torch.enable_grad():
                rho = detectors_in_frames(x, y, surface, frames[lo:hi].to(DEVICE))[0]
                loss = -(TWO_TIER_SCALE / N) * (coef[lo:hi] * rho.to(coef.dtype)).sum()
                a, c = torch.autograd.grad(loss, [x, y])
            gx += a; gy += c
    g = torch.cat([gx.flatten(), gy.flatten()]).detach()
    return g, dict(bnd_cand=n_cand, bnd_showers=n_show, bnd_gnorm=float(g.norm()))


def boundary_grad_auto(xy_module, batch, surface, recon, b, chunk=256):
    """boundary_grad with the sub-batch size cut by AUTO_CHUNK_BACKOFF on a CUDA out-of-memory error"""
    while True:
        try:
            return boundary_grad(xy_module, batch, surface, recon, b, chunk)
        except torch.OutOfMemoryError:
            if chunk <= 1:
                raise
            torch.cuda.empty_cache(); chunk = max(1, int(chunk * AUTO_CHUNK_BACKOFF))
            print(f"  [boundary] out of GPU memory: sub-batch -> {chunk}", flush=True)


def add_cable(cable, xy_module, tot, backward):
    """Subtract the layout penalties from tot["U"] (backward: add their gradient); tot keeps U_util, penalty and the
    penalties' info (cable_km, construction metrics)."""
    with (torch.enable_grad() if backward else torch.no_grad()):
        pen, info = cable(*xy_module())
        if backward:
            pen.backward()
    tot.update(U_util=tot["U"], penalty=float(pen), **info)
    tot["U"] -= float(pen)
    return tot


def run_main_pool(args, mountain, surface, recon, out_dir, resp=None):
    pool = C8Pool(mountain, args.c8_showers, args.seed) if args.pool == "c8" else MainPool(mountain)
    load = pool.load_prim if resp is not None and resp["surrogate"] is not None else pool.load
    if args.e_range:                              # --e-range: only showers with log10 E [GeV] in [lo, hi)
        lo, hi = args.e_range
        load_all = load

        def load(a, b):
            clouds, bws, prim, frames = load_all(a, b)
            le = prim[:, 3] * (LOG_E_MAX - LOG_E_MIN) + LOG_E_MIN
            k = (le >= lo) & (le < hi)
            return ([c[k] for c in clouds], [w[k] if w is not None else None for w in bws], prim[k],
                    frames[k] if frames is not None else None)
    n_score = args.n_score
    n_sweep = pool.n - n_score
    B = args.batch_events
    print(f"[pool] {pool.n} Stage-1 events; sweep {n_sweep}, scoring set {n_score} "
          f"(events {n_sweep}..{pool.n}); {B} fresh events per step")
    t0 = time.time()
    score_set = load(n_sweep, pool.n)
    print(f"[pool] scoring set loaded ({score_set[2].shape[0]} events) in {time.time() - t0:.0f}s"
          + (f"; energy band log10 E in [{args.e_range[0]:g}, {args.e_range[1]:g}): {score_set[2].shape[0]} of "
             f"{n_score} scoring showers, ~{B * score_set[2].shape[0] / n_score:.0f} of {B} per sub-batch"
             if args.e_range else ""))

    e_init, n_init = init_layout(mountain, args.init, DEVICE, args.n_det)
    args.n_det = len(e_init)                      # a layout file sets the detector count
    xy_module = LearnableXY(e_init, n_init, device=str(DEVICE)).to(DEVICE)
    # --optim sgd: plain gradient ascent; the step is proportional to the gradient, so a gradient that is mostly noise
    # (averaging out over steps) moves little, where Adam moves every detector by ~lr per step whatever the direction.
    # The lr is in metres for a gradient as large as the first step's: SGD's rate = lr / (per-detector RMS of the first
    # step's gradient), saved for a resume (sgd_ref).
    optimizer = (torch.optim.SGD(xy_module.parameters(), lr=args.lr) if args.optim == "sgd"
                 else torch.optim.Adam(xy_module.parameters(), lr=args.lr))
    sgd_ref = None

    def gen_for(seed):
        g = torch.Generator(device=DEVICE)
        g.manual_seed(int(seed))
        return g

    cable = make_penalties(mountain, surface)          # cable and / or construction penalties

    def score():
        # the same background draws every time, so scores are comparable across steps
        tot = pool_utility_auto(args, "score_chunk", xy_module, score_set, surface, recon, backward=False, resp=resp,
                                genf=lambda: gen_for(args.seed * 1000003 + 999_999_937))
        return (add_cable(cable, xy_module, tot, False) if cable else tot)["U"]

    log, score_log = [], []
    start = 0
    state_path = os.path.join(out_dir, "opt_state.pt")
    # --plateau-every: adaptive step size (current lr, best scoring-set U it is judged against, scores without a gain)
    plat = dict(lr=args.lr, best=-np.inf, bad=0, stop=False)
    lr_min = args.lr * args.plateau_min_frac

    def step_lr(epoch):
        return plat["lr"] if args.plateau_every > 0 else lr_at(args, epoch)
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=DEVICE, weights_only=False)
        xy_module.load_state_dict(st["xy"])
        optimizer.load_state_dict(st["optimizer"])
        start, log, score_log = st["epoch"], st["log"], st["score_log"]
        best_u, best_x, best_y = st["best_u"], st["best_x"], st["best_y"]
        plat = st.get("plateau", plat)
        sgd_ref = st.get("sgd_ref")
        snaps = st.get("snaps", {})
        if args.plateau_reset and plat.get("reset_lr") != args.lr:   # continuation with a new step size: the schedule
            plat = dict(lr=args.lr, best=best_u, bad=0, stop=False, reset_lr=args.lr)   # restarts at --lr, once (a requeue
            # of the continuation resumes its own schedule, saved with reset_lr in the checkpoint)
            print(f"[plateau reset] step size {args.lr:g}, judged against the best U {best_u:+.3f}")
        print(f"[resume] {state_path} at epoch {start}, best scoring-set U={best_u:+.3f}"
              + (f", lr {plat['lr']:.3g}" if args.plateau_every > 0 else ""))
    else:
        best_u = score()
        best_x, best_y = e_init.detach().cpu().clone(), n_init.detach().cpu().clone()
        score_log.append(dict(epoch=0, U_score=best_u))
        snaps = {0: (best_x.clone(), best_y.clone())} if args.snap_every > 0 else {}
        print(f"[score] init U={best_u:+.3f} on the scoring set")

    def offset(epoch, sub=0):
        # sub-batch 0 draws as before, so --accum 1 repeats the original runs exactly
        key = [args.seed, epoch] if sub == 0 else [args.seed, epoch, sub]
        return int(np.random.default_rng(key).integers(0, n_sweep - B + 1))

    def bg_seed(epoch, sub=0):
        return args.seed * 1000003 + epoch + 10_000_000 * sub

    K = max(args.accum, 1)
    ex = ThreadPoolExecutor(max_workers=1)
    nxt = ex.submit(lambda a: load(a, a + B), offset(start)) if start < args.epochs else None
    t_loop = time.time()
    n_skip = 0
    for epoch in range(start, args.epochs):
        if plat["stop"]:                          # resumed after the plateau schedule had already stopped the run
            break
        optimizer.zero_grad(set_to_none=True)
        # --accum: K sub-batches of B showers, each back-propagated with weight 1 / K into the same gradients (the
        # loader prefetches the next sub-batch while one runs); memory is one sub-batch's
        parts = []
        for sub in range(K):
            batch = nxt.result()
            ne, ns = (epoch, sub + 1) if sub + 1 < K else (epoch + 1, 0)
            if ne < args.epochs:
                nxt = ex.submit(lambda a: load(a, a + B), offset(ne, ns))
            if args.clip_shower_pct > 0:
                parts.append(pool_utility_clipped(args, xy_module, batch, surface, recon))
                print(f"  [clip {epoch+1}] active {parts[-1]['clip_active']} of {batch[2].shape[0]}, clipped "
                      f"{100 * parts[-1]['clip_share']:.1f} % at {parts[-1]['clip_thr']:.3g}, |g| {parts[-1]['clip_gnorm']:.3g} "
                      f"(unclipped {parts[-1]['clip_raw_gnorm']:.3g}), dropped {parts[-1]['clip_dropped']}"
                      + (f"; boundary term |g| {parts[-1]['bnd_gnorm']:.3g} from {parts[-1]['bnd_cand']} detectors in "
                         f"{parts[-1]['bnd_showers']} showers" if 'bnd_gnorm' in parts[-1] else ""), flush=True)
            else:
                parts.append(pool_utility_auto(args, "chunk", xy_module, batch, surface, recon, backward=True, resp=resp,
                                               genf=lambda: gen_for(bg_seed(epoch, sub))))   # per-step draws, resume-safe
            del batch
        if K == 1:
            tot = parts[0]
        else:
            for p in xy_module.parameters():
                if p.grad is not None:
                    p.grad /= K
            tot = {k: sum(t[k] for t in parts) / K for k in parts[0] if k != "seen"}
            seen = [t["seen"] for t in parts if t["seen"] is not None]
            tot["seen"] = None if not seen else torch.stack(seen).any(0)
        if cable:
            add_cable(cable, xy_module, tot, True)
        # NaN guard: a non-finite utility or gradient skips the step (no Adam update, so neither the positions nor
        # Adam's moments are poisoned); the first offending layout is saved; NAN_MAX_SKIPS in a row stop the run.
        n_bad = sum(int((~torch.isfinite(p.grad)).sum()) for p in xy_module.parameters() if p.grad is not None)
        if n_bad or not np.isfinite(tot["U"]):
            n_skip += 1
            tot["skipped"] = True
            print(f"  [nan-guard {epoch+1}] U={tot['U']} non-finite gradient entries={n_bad}: step skipped "
                  f"({n_skip} in a row)", flush=True)
            if not os.path.exists(os.path.join(out_dir, "nan_guard_layout.pt")):
                os.makedirs(out_dir, exist_ok=True)
                torch.save(dict(x=xy_module.x.detach().cpu(), y=xy_module.y.detach().cpu(), epoch=epoch, offset=offset(epoch)),
                           os.path.join(out_dir, "nan_guard_layout.pt"))
            optimizer.zero_grad(set_to_none=True)
            if n_skip >= NAN_MAX_SKIPS:
                raise SystemExit(f"[nan-guard] {n_skip} non-finite steps in a row at step {epoch+1}: stopping")
        else:
            n_skip = 0
            torch.nn.utils.clip_grad_norm_(xy_module.parameters(), max_norm=args.grad_clip)
            # --freeze-unseen: a detector with no signal in any shower of the batch keeps its position. Zeroing its
            # gradient is not enough (Adam's momentum would still move it), so its position is restored after the step.
            unseen = (~seen) if (args.freeze_unseen and (seen := tot["seen"]) is not None) else None
            if unseen is not None:
                x_old, y_old = xy_module.x.detach().clone(), xy_module.y.detach().clone()
            if args.optim == "sgd" and sgd_ref is None:
                g2 = sum(float((p.grad ** 2).sum()) for p in xy_module.parameters() if p.grad is not None)
                sgd_ref = max(np.sqrt(g2 / args.n_det), 1e-30)
                print(f"  [sgd] first step's per-detector RMS gradient {sgd_ref:.3g}: lr {args.lr:g} m -> "
                      f"rate {args.lr / sgd_ref:.3g}", flush=True)
            for grp in optimizer.param_groups:
                grp["lr"] = step_lr(epoch) / (sgd_ref if args.optim == "sgd" else 1.0)
            optimizer.step()
            if unseen is not None:
                with torch.no_grad():
                    xy_module.x.data[unseen] = x_old[unseen]
                    xy_module.y.data[unseen] = y_old[unseen]
                tot["frozen"] = int(unseen.sum())
        tot.pop("seen", None)
        with torch.no_grad():
            e_new, n_new = project_to_mountain_ne(mountain, xy_module.x.detach().cpu(),
                                                  xy_module.y.detach().cpu())
            xy_module.x.data.copy_(e_new.to(DEVICE).to(xy_module.x.dtype))
            xy_module.y.data.copy_(n_new.to(DEVICE).to(xy_module.y.dtype))
        log.append(dict(epoch=epoch + 1, **tot))
        if args.snap_every > 0 and (epoch + 1) % args.snap_every == 0:      # --snap-every: layout snapshots
            snaps[epoch + 1] = (xy_module.x.detach().cpu().clone(), xy_module.y.detach().cpu().clone())

        if (epoch + 1) % args.score_every == 0 or epoch == args.epochs - 1:
            s = score()
            score_log.append(dict(epoch=epoch + 1, U_score=s))
            if s > best_u:
                best_u = s
                best_x = xy_module.x.detach().cpu().clone()
                best_y = xy_module.y.detach().cpu().clone()
            print(f"  [score {epoch+1}] U_score={s:+.3f}  best={best_u:+.3f}", flush=True)
            reverted = args.plateau_revert and args.plateau_every > 0 and s < best_u - args.revert_tol
            if reverted:              # --plateau-revert: back to the best layout, fresh optimizer, smaller step
                with torch.no_grad():
                    xy_module.x.data.copy_(best_x.to(DEVICE)); xy_module.y.data.copy_(best_y.to(DEVICE))
                optimizer = (torch.optim.SGD(xy_module.parameters(), lr=args.lr) if args.optim == "sgd"
                             else torch.optim.Adam(xy_module.parameters(), lr=args.lr))
                if plat["lr"] <= lr_min * (1 + 1e-9):
                    plat["stop"] = True
                plat.update(lr=max(plat["lr"] * args.plateau_factor, lr_min), bad=0)
                print(f"  [revert {epoch+1}] U_score {s:+.3f} < best {best_u:+.3f} - {args.revert_tol:g}: back to the best "
                      f"layout, step size -> {plat['lr']:.3g}" + (" (minimum reached: stopping)" if plat["stop"] else ""),
                      flush=True)
                score_log[-1].update(reverted=True, lr=plat["lr"])
            if args.plateau_every > 0 and not reverted:
                if s > plat["best"] + args.plateau_tol:
                    plat.update(best=s, bad=0)
                else:
                    plat["bad"] += 1
                    if plat["bad"] >= args.plateau_patience:
                        if plat["lr"] <= lr_min * (1 + 1e-9):
                            plat["stop"] = True
                            print(f"  [plateau] no gain > {args.plateau_tol} in {plat['bad']} scores at the minimum "
                                  f"step size {plat['lr']:.3g}: stopping", flush=True)
                        else:
                            plat.update(lr=max(plat["lr"] * args.plateau_factor, lr_min), bad=0)
                            print(f"  [plateau] no gain > {args.plateau_tol} in {args.plateau_patience} scores: "
                                  f"step size -> {plat['lr']:.3g}", flush=True)
                score_log[-1]["lr"] = plat["lr"]
        if epoch == start or (epoch + 1) % args.log_every == 0:
            print(f"  [{epoch+1:5d}/{args.epochs}] U_batch={tot['U']:+.3f}  "
                  f"(u_theta={tot['u_theta']:.3f} u_phi={tot['u_phi']:.3f} "
                  f"u_e={tot['u_e']:.3f})  r={tot['r_mean']:.3f}  read={tot['read']:.3f} ghosts={tot['ghosts']:.3f}  "
                  f"lr={step_lr(epoch):.3g}  frozen={tot.get('frozen', 0)}  "
                  + (f"U_util={tot['U_util']:+.3f} penalty={tot['penalty']:.3f} "
                     + " ".join(f"{k}={tot[k]:.3g}" for k in tot if k.startswith(("cable_km", "slope_", "access_m",
                                                                               "pad_rms", "row_rms", "pen_"))) + "  "
                     if cable else "")
                  + f"{(time.time() - t_loop) / (epoch + 1 - start):.2f}s/epoch", flush=True)
        if (epoch + 1) % args.ckpt_every == 0 or plat["stop"]:
            os.makedirs(out_dir, exist_ok=True)
            torch.save(dict(xy=xy_module.state_dict(), optimizer=optimizer.state_dict(),
                            epoch=epoch + 1, log=log, score_log=score_log, best_u=best_u,
                            best_x=best_x, best_y=best_y, plateau=plat, sgd_ref=sgd_ref, snaps=snaps),
                       state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
        if plat["stop"]:
            break
    ex.shutdown(cancel_futures=True)
    print(f"[adam done] best scoring-set U={best_u:+.3f}")

    lbfgs_log = []
    if args.lbfgs_chunks > 0:
        best_u, best_x, best_y, lbfgs_log = run_lbfgs(args, mountain, surface, recon, out_dir, resp, load, n_sweep,
                                                      xy_module, score, gen_for, best_u, best_x, best_y, cable)

    print(f"[done] best scoring-set U={best_u:+.3f}")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(dict(x=best_x, y=best_y), os.path.join(out_dir, "layout_best.pt"))
    with open(os.path.join(out_dir, "optimize_log.json"), "w") as f:
        json.dump(dict(config=vars(args), log=log, score_log=score_log, lbfgs_log=lbfgs_log, best_u=best_u),
                  f, indent=2)
    print(f"[write] {out_dir}/layout_best.pt, optimize_log.json")
    try:
        plot_layout_density(best_x, best_y, mountain, out_dir)
        print(f"[write] {out_dir}/layout_density.png")
    except Exception as exc:
        print(f"[plot] layout_density skipped ({exc!r})")


def run_lbfgs(args, mountain, surface, recon, out_dir, resp, load, n_sweep, xy_module, score, gen_for,
              best_u, best_x, best_y, cable=None):
    """Chunked L-BFGS polish after Adam, as 04_optimize_lbfgs_ensemble.py (e44cdd0): starting from the Adam best, one
    torch.optim.LBFGS step (strong-Wolfe line search, up to --lbfgs-max-iter iterations) per FIXED chunk of
    --lbfgs-chunk-events pool showers with ONE frozen background draw (the generator is re-seeded at every closure, so
    the objective is deterministic within a chunk); the closure is pool_utility over sub-batches of --chunk showers
    (share-weighted backward = the full-chunk gradient). After each chunk: project onto the mountain and score on the
    fixed scoring set (its own fixed draw): better -> new best; within --lbfgs-tol (relative) of the best -> carry on;
    else revert to the best. --freeze-unseen zeroes the gradient of detectors with no signal in the chunk.
    Resumes per chunk (lbfgs_state.pt). Log: chunk, closures, U_chunk, U_score, best, kept, epoch (continuing after the
    Adam end, one per closure)."""
    state_path = os.path.join(out_dir, "lbfgs_state.pt")
    rng = np.random.default_rng([args.seed, 31337])
    n_slots = n_sweep // args.lbfgs_chunk_events                    # disjoint chunks: every shower used at most once
    if args.lbfgs_chunks > n_slots:
        raise ValueError(f"--lbfgs-chunks {args.lbfgs_chunks} x {args.lbfgs_chunk_events} exceeds the {n_sweep}-event sweep pool")
    offsets = [int(s) * args.lbfgs_chunk_events for s in rng.permutation(n_slots)[:args.lbfgs_chunks]]
    log, c0 = [], 0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        log, c0, best_u, best_x, best_y = st["log"], st["chunk"], st["best_u"], st["best_x"], st["best_y"]
        xy = st["xy"]
        print(f"[lbfgs resume] chunk {c0}/{args.lbfgs_chunks}, best U={best_u:+.3f}", flush=True)
    else:
        xy = (best_x, best_y)
    with torch.no_grad():
        xy_module.x.data.copy_(xy[0].to(DEVICE)); xy_module.y.data.copy_(xy[1].to(DEVICE))
    for c in range(c0, args.lbfgs_chunks):
        batch = load(offsets[c], offsets[c] + args.lbfgs_chunk_events)
        seed_c = args.seed * 1000003 + 500_000_000 + c
        opt = torch.optim.LBFGS(xy_module.parameters(), lr=1.0, max_iter=args.lbfgs_max_iter, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-11, tolerance_change=1e-13)
        calls = dict(n=0, U=float("nan"), frozen=0)

        def closure():
            opt.zero_grad(set_to_none=False)
            tot = pool_utility_auto(args, "chunk", xy_module, batch, surface, recon, backward=True, resp=resp,
                                    genf=lambda: gen_for(seed_c))
            if cable:
                add_cable(cable, xy_module, tot, True)
            calls["n"] += 1; calls["U"] = tot["U"]
            for prm in xy_module.parameters():
                if prm.grad is not None:
                    bad = ~torch.isfinite(prm.grad)
                    if bad.any():
                        prm.grad[bad] = 0.0
                    if args.freeze_unseen and tot["seen"] is not None:
                        prm.grad[~tot["seen"]] = 0.0
                        calls["frozen"] = int((~tot["seen"]).sum())
            return torch.tensor(-tot["U"] if np.isfinite(tot["U"]) else 1e9, device=DEVICE)

        t0 = time.time()
        opt.step(closure)
        with torch.no_grad():
            e_new, n_new = project_to_mountain_ne(mountain, xy_module.x.detach().cpu(), xy_module.y.detach().cpu())
            xy_module.x.data.copy_(e_new.to(DEVICE).to(xy_module.x.dtype))
            xy_module.y.data.copy_(n_new.to(DEVICE).to(xy_module.y.dtype))
        s = score()
        if np.isfinite(s) and s > best_u:
            kept, best_u = "new best", s
            best_x, best_y = xy_module.x.detach().cpu().clone(), xy_module.y.detach().cpu().clone()
        elif np.isfinite(s) and s >= best_u - args.lbfgs_tol * abs(best_u):
            kept = "carry"
        else:
            kept = "revert"
            with torch.no_grad():
                xy_module.x.data.copy_(best_x.to(DEVICE)); xy_module.y.data.copy_(best_y.to(DEVICE))
        tot_closures = (log[-1]["closures_total"] if log else 0) + calls["n"]
        log.append(dict(chunk=c, offset=offsets[c], closures=calls["n"], closures_total=tot_closures,
                        epoch=args.epochs + tot_closures, U_chunk=calls["U"], U_score=s, best=best_u, kept=kept,
                        frozen=calls["frozen"]))
        print(f"  [lbfgs chunk {c + 1}/{args.lbfgs_chunks}] {calls['n']} closures  U_chunk={calls['U']:+.3f}  "
              f"U_score={s:+.3f}  best={best_u:+.3f}  {kept}  frozen={calls['frozen']}  {time.time() - t0:.0f}s", flush=True)
        os.makedirs(out_dir, exist_ok=True)
        torch.save(dict(log=log, chunk=c + 1, best_u=best_u, best_x=best_x, best_y=best_y,
                        xy=(xy_module.x.detach().cpu().clone(), xy_module.y.detach().cpu().clone())), state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
    return best_u, best_x, best_y, log


def plot_layout_density(best_x, best_y, mountain, out_dir):
    """layout_density.png for one layout (plot_density_heatmap with a single run: Gaussian blobs at the detectors).
    Uses its own CPU surface (grid_sample needs surface and points on one device)."""
    surface = SurfaceUpMap.from_mountain(mountain).to("cpu")
    x_np, y_np = best_x.cpu().numpy(), best_y.cpu().numpy()
    aligned = np.stack([x_np, y_np], axis=-1)[None, :, :]
    _opt_plotting.plot_density_heatmap(
        aligned, x_np, y_np, mountain,
        os.path.join(out_dir, "layout_density.png"), surface=surface,
        count_word="K", count_suffix=" run (single chain, not an ensemble)")


def load_recon(recon_dir, device):
    """The frozen DeepSets recon."""
    ckpt = torch.load(os.path.join(recon_dir, "recon.pt"), map_location=device, weights_only=False)
    recon = build_recon_from_ckpt(ckpt, N_DETECTORS, device)
    cfg = ckpt.get("config", {})
    print(f"[load] recon.pt  model={cfg.get('model_type', 'mlp')}  "
          f"epoch={ckpt.get('epoch', '?')}  val={ckpt.get('val_total', '?')}  "
          f"recon_input={cfg.get('recon_input', '?')}  <- {recon_dir}")
    return recon


def lhs_on_mesh(mountain, n_det, seed):
    """Latin hypercube restricted to the detector region: an LHS of m >= n_det points over the (East, North) bbox (one
    per stratum on each axis, axes paired at random), keeping the points the mesh projection leaves in place (< 1 m),
    m grown until at least n_det land on the mesh; then n_det of them at random. Unlike the bbox LHS
    (layouts.strategies.layout_latin_hypercube), no detectors are pushed onto the region's edge on top of each other."""
    rng = np.random.default_rng(seed)
    m = n_det
    while True:
        u_n = ((np.arange(m) + rng.random(m)) / m)[rng.permutation(m)]
        u_e = ((np.arange(m) + rng.random(m)) / m)[rng.permutation(m)]
        N = torch.as_tensor(mountain.n_min + u_n * (mountain.n_max - mountain.n_min), dtype=torch.float32)
        E = torch.as_tensor(mountain.east_lo + u_e * (mountain.east_hi - mountain.east_lo), dtype=torch.float32)
        ep, np_ = project_to_mountain_ne(mountain, E, N)
        inside = torch.hypot(ep - E, np_ - N) < 1.0
        if int(inside.sum()) >= n_det:
            idx = torch.as_tensor(rng.choice(np.flatnonzero(inside.numpy()), n_det, replace=False))
            return E[idx], N[idx]
        m = int(m * 1.3) + 1


def init_layout(mountain, scheme, device, n_det=N_DETECTORS):
    """grid / center, lhs:<seed> (Latin hypercube over the mountain bbox, projected to the surface;
    layouts.strategies.layout_latin_hypercube), or a layout file (.pt with x, y; its own detector count)"""
    if scheme.endswith(".pt"):
        lay = torch.load(scheme, map_location="cpu")
        e, n = lay["x"].float(), lay["y"].float()
    elif scheme.startswith("lhs"):
        e, n = lhs_on_mesh(mountain, n_det, int(scheme.split(":")[1]) if ":" in scheme else 0)
    else:
        e, n = sample_initial_layout_ne(mountain, n_units=n_det, scheme=scheme)
        e = torch.as_tensor(e, dtype=torch.float32)
        n = torch.as_tensor(n, dtype=torch.float32)
    e, n = project_to_mountain_ne(mountain, e, n)
    return e.to(device), n.to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="center", help="grid, center, lhs:<seed> or a layout file (.pt with x, y)")
    ap.add_argument("--n-det", type=int, default=N_DETECTORS,
                    help="detectors in the layout; the DeepSets recon takes any count")
    ap.add_argument("--epochs", type=int, default=200, help="Adam steps")
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--lr-final", type=float, default=None,
                    help="decay the step size log-linearly from --lr to this over the run; unset = constant")
    ap.add_argument("--grad-clip", type=float, default=100.0)
    ap.add_argument("--batch-events", type=int, default=512, help="fresh pool showers per step")
    ap.add_argument("--chunk", type=int, default=8, help="showers per backward (memory only; the gradient is exact); "
                    "0 = auto: the largest that fits the GPU (from AUTO_CHUNK_START, x0.8 on out-of-memory)")
    ap.add_argument("--n-score", type=int, default=1024, help="scoring-set showers (end of the pool)")
    ap.add_argument("--score-every", type=int, default=250)
    ap.add_argument("--score-chunk", type=int, default=32, help="as --chunk for the scoring pass; 0 = auto")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--snap-every", type=int, default=0,
                    help="> 0: keep the layout every N steps (and at step 0) in opt_state.pt['snaps'] {step: (x, y)}")
    ap.add_argument("--ckpt-every", type=int, default=250,
                    help="save optimizer state every N steps; a rerun with the same --out-suffix resumes")
    ap.add_argument("--recon-folder", default=RECON_FOLDER + "_deepsets")
    ap.add_argument("--out-suffix", type=str, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--precompute-bw", type=int, default=None, metavar="SPECIES_INDEX",
                    help="write the pool's interpolated-kernel widths for one species (needed once) and exit")
    ap.add_argument("--bg-window-ns", type=float, default=0.0,
                    help="cosmic-ray background in one readout window of this length [ns] around the earliest hit "
                         "(modules/optimize/background.py); 0 = none")
    ap.add_argument("--gate", choices=("none", "knn23"), default="none",
                    help="knn23: a detector is read out only if >= 2 of {itself, its 2 nearest neighbours} have "
                         "E' > 0.001 (exact forward, straight-through soft gradient)")
    ap.add_argument("--t-fallback-us", type=float, default=27.7,
                    help="background window centre for showers with no timed detector (run 19 median timed T)")
    ap.add_argument("--response", choices=("kernel", "surrogate"), default="kernel",
                    help="detector response: the kernel, or the Stage 2 hurdle surrogate thresholded at "
                         "P(lit) >= --p-lit-min")
    ap.add_argument("--fnn-folder", default=FNN_FOLDER)
    ap.add_argument("--p-lit-min", type=float, default=0.5)
    ap.add_argument("--freeze-unseen", action="store_true",
                    help="a detector with no signal (E' > 0.001, read out) in any shower of the step's batch / "
                         "L-BFGS chunk keeps its position")
    ap.add_argument("--lbfgs-chunks", type=int, default=0,
                    help="after Adam: L-BFGS on this many fixed pool chunks, validated on the scoring set")
    ap.add_argument("--lbfgs-chunk-events", type=int, default=4096)
    ap.add_argument("--lbfgs-max-iter", type=int, default=40)
    ap.add_argument("--lbfgs-tol", type=float, default=0.05,
                    help="carry on from a chunk whose scoring-set U is within this relative tolerance of the best")
    ap.add_argument("--counting", choices=("none", "poisson"), default="none",
                    help="poisson: Poisson-drawn particle counts per species in the forward pass, the gradient of the "
                         "expected counts in the backward pass (straight-through; modules/optimize/counting.py)")
    ap.add_argument("--accum", type=int, default=1,
                    help="sub-batches of --batch-events per Adam step, gradients averaged: an accum x larger batch "
                         "with the memory of one sub-batch")
    ap.add_argument("--plateau-every", type=int, default=0,
                    help="> 0: adaptive step size: score every N steps (replaces --score-every) and multiply the step "
                         "by --plateau-factor after --plateau-patience scores without a gain > --plateau-tol; stop at "
                         "--plateau-min-frac x --lr without a gain. Replaces --lr-final")
    ap.add_argument("--plateau-patience", type=int, default=4)
    ap.add_argument("--plateau-reset", action="store_true",
                    help="on resume: restart the plateau schedule at --lr (a continuation with a larger step size)")
    ap.add_argument("--plateau-factor", type=float, default=0.5)
    ap.add_argument("--plateau-tol", type=float, default=0.05)
    ap.add_argument("--plateau-min-frac", type=float, default=1 / 30)
    ap.add_argument("--e-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="only showers with log10 E [GeV] in [LO, HI) (training batches and scoring set)")
    ap.add_argument("--optim", choices=("adam", "sgd"), default="adam",
                    help="sgd: plain gradient ascent, step = lr x gradient / (first step's per-detector RMS gradient), "
                         "i.e. lr metres for a gradient as large as the first one")
    ap.add_argument("--pool", choices=("main", "c8"), default="main",
                    help="c8: CORSIKA 8 training showers placed at the run's taus instead of the flow-matching corpus")
    ap.add_argument("--c8-showers", type=int, default=20000, help="--pool c8: showers held in memory")
    ap.add_argument("--clip-shower-pct", type=float, default=0.0,
                    help="> 0: per-shower gradient clipping at this percentile of the active showers' gradient norms "
                         "(pool_utility_clipped; kernel response, --accum 1)")
    ap.add_argument("--hit-boundary", type=float, default=0.0, metavar="B_METRES",
                    help="> 0 (with --clip-shower-pct): add the hit-boundary gradient term with window +-B (boundary_grad)")
    ap.add_argument("--plateau-revert", action="store_true",
                    help="with --plateau-every: a score more than --revert-tol below the best restores the best layout, "
                         "resets the optimizer and cuts the step size by --plateau-factor")
    ap.add_argument("--revert-tol", type=float, default=0.1)
    ap.add_argument("--variant-start", default="", help="--recon-type variant: folder of the recon.pt the variant "
                    "was built from (architecture); --recon-folder is then the recon_variants.py output folder")
    ap.add_argument("--recon-type", choices=("deepsets", "analytic", "variant"), default="deepsets",
                    help="analytic: differentiable TamboDirReco v1 (modules/optimize/analytic_diff.py) instead of the "
                         "DeepSets recon (direction only; use the swgo_trigger utility)")
    ap.add_argument("--ana-kappa", type=float, default=10.0, help="analytic: soft-hit slope, sigmoid(kappa (mu - 1))")
    args = ap.parse_args()
    if args.plateau_every > 0:
        args.score_every = args.plateau_every
    args.chunk = args.chunk or AUTO_CHUNK_START
    args.score_chunk = args.score_chunk or AUTO_CHUNK_START
    # the environment that sets the utility, trigger, penalties, time model (not in the arguments): kept in the config
    args.env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("TAMBOPT_")}
    torch.manual_seed(args.seed)

    out_dir = OPT_FOLDER + "_lbfgs_kernel" + (f"_{args.out_suffix}" if args.out_suffix else "")
    print(f"[stage 4] device={DEVICE}  utility={UTILITY_MODE}  response={args.response}  {args.n_det} detectors  "
          f"{args.epochs} steps x {args.batch_events} showers  -> {out_dir}")

    mountain = load_tr_mountain(GEOMETRY_PATH_RESOLVED, GEOMETRY_GROUP, DET_KEY,
                                east_entry=EAST_ENTRY, layer_east_dx=LAYER_EAST_DX, n_planes=N_PLANES)
    surface = SurfaceUpMap.from_mountain(mountain, grid_h=256, grid_w=256).to(DEVICE)

    if args.precompute_bw is not None:
        precompute_bandwidths(mountain, args.precompute_bw)
        return

    if args.recon_type == "analytic":
        from modules.optimize import analytic_reco as AR
        from modules.optimize.analytic_diff import AnalyticRecon
        if UTILITY_MODE != "swgo_trigger":
            raise SystemExit("--recon-type analytic needs TAMBOPT_UTILITY=swgo_trigger (expected counts, angle only)")
        n_plane = AR.plane_normal(torch.as_tensor(mountain.centroids_ENU, dtype=torch.float32)).to(DEVICE)
        recon = AnalyticRecon(surface, n_plane, kappa=args.ana_kappa)
        print(f"[recon] analytic v1 (differentiable), detector-plane normal {n_plane.tolist()}, kappa {args.ana_kappa}")
    elif args.recon_type == "variant":                    # a recon_variants.py model (scripts/paper2/variant_recon.py)
        if UTILITY_MODE != "swgo_trigger":
            raise SystemExit("--recon-type variant needs TAMBOPT_UTILITY=swgo_trigger (expected counts)")
        sys.path.insert(0, os.path.join(_HERE, "paper2"))
        from variant_recon import VariantRecon
        recon = VariantRecon(args.recon_folder, args.variant_start, surface)
    else:
        recon = load_recon(args.recon_folder, DEVICE)
    resp = None
    if (args.response == "surrogate" or args.bg_window_ns > 0 or args.gate != "none" or args.freeze_unseen
            or args.counting != "none"):
        resp = dict(track_seen=args.freeze_unseen, counting=args.counting,
                    surrogate=(load_dual_surrogate(args.fnn_folder, DEVICE, n_det=args.n_det)
                               if args.response == "surrogate" else None),
                    p_min=args.p_lit_min, window_ns=args.bg_window_ns, gate=args.gate,
                    t_fallback_us=args.t_fallback_us)
        print(f"[response] {args.response}  background window {args.bg_window_ns:g} ns  gate {args.gate}  "
              f"counting {args.counting}"
              + (f"  P(lit) >= {args.p_lit_min}" if args.response == "surrogate" else ""))
    run_main_pool(args, mountain, surface, recon, out_dir, resp)


if __name__ == "__main__":
    main()
