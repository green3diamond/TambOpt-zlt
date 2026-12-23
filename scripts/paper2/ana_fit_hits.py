"""Analytical reconstruction on saved hits (score_all.py RECO=dump HITS_DIR=...), on CPU: same fits, batches and
metrics as score_all.py RECO=v1|v2|v3, without the kernel pass. TAMBOPT_ANA_MODEL=tdr|llhama picks the model
(modules/optimize/analytic_reco.py); llhama uses the per-shower local plane (mean terrain normal of the hit detectors).

    TAMBOPT_ANA_MODEL=llhama python scripts/paper2/ana_fit_hits.py <out.json> <v1|v2|v3> <hits.pt> ... [--batch 32]

--ps <dir>: also save per shower <dir>/<name>.npz (a [deg], 180 = no fit; ok = >= 3 hits; trig = expected trigger
probability; nhit), read by sig_ps_table.py.
--poisson <seed>: hits from Poisson counts n ~ Poisson(mu) (hit = n >= 1 and a time) instead of mu >= 1; the
triggered selection is then >= 3 such hits. The dumped times keep the noise of the expected count.
--bg <window ns> [--gate knn23|none] [--bgseed 11]: cosmic background as Stage 4's NoisyGated (after --poisson): per
detector N_bg ~ Poisson(2 m^2 x rate x W) muons in one window of W ns centred on the shower's earliest hit (27.7 us
without hits), time = the earliest of its muons (and of the shower's own hit); N_bg is added to the count; then the
kNN 2-of-3 gate (a detector is kept iff >= 2 of itself and its 2 nearest neighbours have a hit).
--tnoise <tnoise_model.npz> --frames <frames.npy> [--tseed 1]: replace the dumped (plane-front) times by first-particle
times from the raw CORSIKA 8 model of scripts/diagnostics/c8_raw_time_noise.py:
  T = t_plane + S m(r, depth) Q_r(1 - (1 - u)^(1 / n)) + N(0, jitter),  n = the detector's particle count (>= 1),
r and depth from the shower frames (score_all.py FRAMES_OUT, same shower order); same draws for every layout.
--tnoise0: the same model without its random parts (u = 0.5: the median first-of-n lag; S = 1; no jitter): the delay
of the shower front alone.
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from modules.optimize import analytic_reco as AR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("version", choices=list(AR.RUNS)); ap.add_argument("hits", nargs="+")
ap.add_argument("--ps", default=""); ap.add_argument("--poisson", type=int, default=None)
ap.add_argument("--tnoise0", action="store_true")
ap.add_argument("--bg", type=float, default=0.0); ap.add_argument("--gate", default="knn23"); ap.add_argument("--bgseed", type=int, default=11)
ap.add_argument("--tnoise", default=""); ap.add_argument("--frames", default=""); ap.add_argument("--tseed", type=int, default=1)
ap.add_argument("--batch", type=int, default=32)          # score_all.py's CH: L-BFGS shares its line search per batch
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
res = json.load(open(args.out)) if os.path.exists(args.out) else {}
TN = np.load(args.tnoise) if args.tnoise else None
FR = torch.as_tensor(np.load(args.frames)).double() if args.frames else None


def raw_times(H):
    """first-particle times [us] from the raw-shower model; returns (t, r, lag [ns])"""
    from scipy.interpolate import RegularGridInterpolator
    N = H["t"].shape[0]
    assert FR is not None and FR.shape[0] == N, "frames do not match the hit dump"
    rel = H["X"].double()[None] - FR[:, None, 0:3]
    s = (rel * FR[:, None, 3:6]).sum(-1).numpy()
    r = torch.sqrt((rel * FR[:, None, 6:9]).sum(-1) ** 2 + (rel * FR[:, None, 9:12]).sum(-1) ** 2).numpy()
    rng = np.random.default_rng(args.tseed)
    n = np.maximum(np.round(H["n"].numpy().astype(np.float64)), 1.0)
    u = rng.random(r.shape)
    if args.tnoise0:
        u = np.full(r.shape, 0.5)
    pg, rc = TN["p_grid"], TN["r_c"]
    dep = TN["depth_first_plane"] + float(TN["first_plane_m"])
    lp = np.log(np.clip(-np.expm1(np.log1p(-u) / n), pg[0], pg[-1]))
    lr = np.clip(np.log(np.maximum(r, 1e-3)), np.log(rc[0]), np.log(rc[-1]))
    m = np.exp(RegularGridInterpolator((np.log(rc), dep), np.log(TN["m_ns"]))(np.stack([lr, np.clip(s, dep[0], dep[-1])], -1)))
    b = np.clip(np.digitize(r, TN["r_edges"]) - 1, 0, len(rc) - 1)
    x = np.zeros_like(r)
    for k in range(len(rc)):
        mk = b == k
        if mk.any():
            x[mk] = np.exp(np.interp(lp[mk], np.log(pg), np.log(TN["q"][k])))
    S = np.exp(float(TN["sig_S"]) * rng.standard_normal((N, 1)))
    lag = m * S * x + float(TN["jitter_ns"]) * rng.standard_normal(r.shape)
    if args.tnoise0:
        lag = m * x
    t = H["t"].double().numpy()
    return torch.as_tensor(np.where(t > 0, np.maximum(t + lag * 1e-3, 1e-9), 0.0)).to(H["t"].dtype), r, lag
for f in args.hits:
    name = os.path.basename(f)[:-3]
    if name in res:
        continue
    H = torch.load(f, map_location="cpu", weights_only=False)
    N = H["t"].shape[0]
    if args.poisson is not None:
        g = torch.Generator().manual_seed(args.poisson)
        H["n"] = torch.poisson(H["n"].clamp(min=0).double(), generator=g).to(H["n"].dtype)
        H["hit"] = (H["n"] >= 1) & (H["t"] > 0)
        H["cnt"] = H["hit"].sum(1) >= 3
    if args.bg > 0:
        from modules.optimize.background import RATE_PER_M2_NS, AREA_M2, knn_pairs
        g = torch.Generator().manual_seed(args.bgseed); W = args.bg
        t = H["t"].double(); hit = H["hit"].clone()
        big = torch.full_like(t, float("inf"))
        tf = torch.where(hit, t, big).min(1).values
        tf = torch.where(torch.isfinite(tf), tf, torch.full_like(tf, 27.7))[:, None]
        Nb = torch.poisson(torch.full(t.shape, AREA_M2 * RATE_PER_M2_NS * W, dtype=torch.float64), generator=g)
        u = torch.rand(t.shape, generator=g, dtype=torch.float64)
        tb = (tf - W / 2000.0 + (W / 1000.0) * (1.0 - u.pow(1.0 / Nb.clamp(min=1.0)))).clamp(min=1e-6)
        hb = Nb > 0
        t = torch.where(hb, torch.where(hit, torch.minimum(t, tb), tb), torch.where(hit, t, torch.zeros_like(t)))
        n = H["n"].double() + Nb; hit = hit | hb
        nb_tot = int(hb.sum())
        if args.gate == "knn23":
            nn = knn_pairs(H["X"][:, 0].double(), H["X"][:, 1].double())
            h = hit.double(); keep = (h + h[:, nn[:, 0]] + h[:, nn[:, 1]]) >= 2
            hit = hit & keep; t = torch.where(keep, t, torch.zeros_like(t))
        H["t"], H["n"], H["hit"] = t.to(H["t"].dtype), n.to(H["n"].dtype), hit
        H["cnt"] = hit.sum(1) >= 3
        print(f"[{name}] background {W:g} ns, gate {args.gate}: {nb_tot / N:.2f} detectors with background per shower, "
              f"{float(hit.sum(1).float().mean()):.1f} hits per shower after the gate", flush=True)
    if TN is not None:
        H["t"], r_ax, lag = raw_times(H)
        hm = H["hit"].numpy()
        print(f"[{name}] raw time model: {int(hm.sum())} hits, r 16/50/84 % {np.round(np.percentile(r_ax[hm], [16, 50, 84]), 0).tolist()} m, "
              f"lag 16/50/84 % {np.round(np.percentile(lag[hm], [16, 50, 84]), 1).tolist()} ns", flush=True)
    a_all = []
    for lo in range(0, N, args.batch):
        hi = min(lo + args.batch, N)
        X = H["X"][None].expand(hi - lo, -1, -1)
        hit = H["hit"][lo:hi]
        npl = AR.local_plane_normal(H["normals"][None].expand(hi - lo, -1, -1), hit) if AR.LL else H["n_plane"]
        rr = AR.RUNS[args.version](X, H["t"][lo:hi], H["n"][lo:hi], hit, npl)
        a = torch.rad2deg(torch.arccos((rr["dir"] * H["dtrue"][lo:hi]).sum(-1).clamp(-1, 1)))
        a_all.append(torch.where(rr["valid"], a, torch.full_like(a, 180.0)))
    a = torch.cat(a_all).numpy()
    if args.ps:
        os.makedirs(args.ps, exist_ok=True)
        np.savez(f"{args.ps}/{name}.npz", a=a.astype(np.float32), ok=(H["hit"].sum(1) >= 3).numpy(),
                 trig=H["trig"].numpy().astype(np.float32), nhit=H["hit"].sum(1).numpy().astype(np.int16))
    r = dict(path=H["path"], n=int(N), model=AR.MODEL, reco=args.version, batch=args.batch, med=float(np.median(a)),
             det=float(H["det"].float().mean()), trig=float(H["trig"].mean()),
             **{f"w{t:g}": float(np.mean(a < t)) for t in (1, 2.5, 5)})
    for tag, m in (("cnt", H["cnt"]), ("det", H["det"])):
        m = m.numpy().astype(bool); am = a[m]
        r[f"n_{tag}"] = int(m.sum()); r[f"med_{tag}"] = float(np.median(am)) if len(am) else float("nan")
        r.update({f"w{t:g}_{tag}": float(np.mean(am < t)) if len(am) else float("nan") for t in (1, 2.5, 5)})
    res[name] = r
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"[{name}] " + " ".join(f"{k}={v:.4g}" for k, v in r.items() if isinstance(v, float)), flush=True)
print("done", flush=True)
