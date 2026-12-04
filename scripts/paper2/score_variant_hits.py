"""Score a recon_variants.py model on hit dumps (score_all.py RECO=dump, which also stores the energy channel E), on
CPU: per layout <ps dir>/<name>.npz as ana_fit_hits.py --ps (a = 180 deg for showers without >= 3 hits), for
sig_ps_table.py. --plane <ps dir>: also the plane fit through the hits alone (rv_plane_seed.plane_fit, no network).
--poisson <seed>: the plane fit's hits from Poisson counts n ~ Poisson(mu) (hit = n >= 1 and a time; the same draws as
ana_fit_hits.py --poisson <seed>), its triggered selection >= 3 such hits; the network keeps the expected inputs.

    python score_variant_hits.py <variant out dir> <start recon dir> <ps dir> [--plane <ps dir>] <hits.pt> ...
"""
import argparse, glob, importlib, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recon_variants as RV  # noqa: E402
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rv_*.py"))):
    importlib.import_module(os.path.basename(f)[:-3])
import rv_plane_seed as PS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("start"); ap.add_argument("ps"); ap.add_argument("--plane", default="")
ap.add_argument("--poisson", type=int, default=None)
ap.add_argument("hits", nargs="+")
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
M = torch.load(f"{args.model}/model.pt", map_location="cpu", weights_only=False)
ckpt = torch.load(f"{args.start}/recon.pt", map_location="cpu", weights_only=False)
v = RV.VARIANTS[M["variant"]](argparse.Namespace(), ckpt); v.opts = M.get("opts", {})
model = None
for d in (args.ps, args.plane):
    if d:
        os.makedirs(d, exist_ok=True)
for f in args.hits:
    name = os.path.basename(f)[:-3]
    H = torch.load(f, map_location="cpu", weights_only=False); N = H["t"].shape[0]
    b = dict(xy=H["X"][None, :, :2].expand(N, -1, -1), z=H["X"][None, :, 2].expand(N, -1),
             nrm=H["normals"][None].expand(N, -1, -1), E=H["E"].float(), T=torch.log1p(H["t"].float()),
             mu=H["n"].float(), target=torch.cat([H["dtrue"], torch.zeros(N, 1)], 1))
    b = {k: t.contiguous().to(RV.DEV) for k, t in b.items()}
    if model is None:
        model = v.build(b); model.load_state_dict(M["state_dict"]); model.eval()
    cm = H["cnt"].numpy().astype(bool); trig = H["trig"].numpy().astype(np.float32)
    with torch.no_grad():
        pred = torch.cat([v.predict(model, RV.take(b, torch.arange(lo, min(lo + 1024, N), device=RV.DEV)))
                          for lo in range(0, N, 1024)])
        res = [(args.ps, RV.angle_deg(pred, b["target"]).cpu().numpy(), cm)]
        if args.plane:
            bp = b
            if args.poisson is not None:
                g = torch.Generator().manual_seed(args.poisson)
                npo = torch.poisson(H["n"].clamp(min=0).double(), generator=g).to(H["n"].dtype)
                bp = dict(b, mu=npo.float().to(RV.DEV))
                cmp = ((npo >= 1) & (H["t"] > 0)).sum(1).numpy() >= 3
            ap_ = RV.angle_deg(PS.plane_fit(bp, PS.fit_weights(bp)["hits"])["d"].float(), b["target"]).cpu().numpy()
            res.append((args.plane, ap_, cmp if args.poisson is not None else cm))
    for d, a, ok in res:
        np.savez(f"{d}/{name}.npz", a=np.where(ok, a, 180.0).astype(np.float32), ok=ok, trig=trig, a_raw=a.astype(np.float32))
        at = a[ok]
        print(f"[{name}] {os.path.basename(d.rstrip('/'))}: triggered {int(ok.sum())} of {N}  median {np.median(at):.3f} deg  "
              + "  ".join(f"<={c:g}: {100 * np.mean(at < c):.1f} %" for c in RV.THR), flush=True)
print("done", flush=True)
