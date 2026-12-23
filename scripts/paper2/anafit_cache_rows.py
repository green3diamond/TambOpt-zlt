"""Analytical fit (analytic_reco, TAMBOPT_ANA_MODEL=llhama for LlhamaFit) on the validation rows of the recon_variants
cache: hits = detectors with mu >= 1 and a time, as ana_fit_hits.py; triggered rows only. Writes <out>/val.npz in the
format of recon_variants.py (a = 180 deg for untriggered rows or an invalid fit), so --compare can include it.

plane = the plane stage of v1 alone (two plane fits, no delay term).

    TAMBOPT_ANA_MODEL=llhama python anafit_cache_rows.py <out_dir> '<cache glob>' [v1|v3|plane] [batch 32]
"""
import glob, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from modules.optimize import analytic_reco as AR  # noqa: E402

out, pattern = sys.argv[1], sys.argv[2]
ver = sys.argv[3] if len(sys.argv) > 3 else "v1"; B = int(sys.argv[4]) if len(sys.argv) > 4 else 32
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
V = next(p["val"] for p in (torch.load(f, map_location="cpu", weights_only=False) for f in sorted(glob.glob(pattern)))
         if p["val"] is not None)


def plane_only(x, t, n, hit, n_plane):
    """the plane stage of run_reco_v1 alone: two plane fits on the unit sphere, no delay term"""
    x = AR._centre(x); hit = hit.float()
    with torch.enable_grad():
        p, _, _ = AR.fit_plane(x, t, n, hit, n_plane)
        p, _, g = AR.fit_plane(x, t, n, hit, n_plane, t0=p["t0"])
    return AR._finish(p, g, hit, 3, 1e-2)


RUN = plane_only if ver == "plane" else AR.RUNS[ver]
hit = (V["mu"] >= 1) & (V["T"] > 0); trig = hit.sum(1) >= 3
idx = torch.nonzero(trig).squeeze(1); a = np.full(len(trig), 180.0, np.float32)
X = torch.cat([V["xy"], V["z"][..., None]], -1); t = torch.expm1(V["T"].clamp(min=0))
dtrue = torch.nn.functional.normalize(V["target"][:, :3], dim=-1)
for lo in range(0, len(idx), B):
    i = idx[lo:lo + B]
    npl = AR.local_plane_normal(V["nrm"][i], hit[i]) if AR.LL else AR.plane_normal(X[i[0]])
    rr = RUN(X[i], t[i], V["mu"][i], hit[i], npl)
    ang = torch.rad2deg(torch.arccos((rr["dir"] * dtrue[i]).sum(-1).clamp(-1, 1)))
    a[i.numpy()] = torch.where(rr["valid"], ang, torch.full_like(ang, 180.0)).numpy()
os.makedirs(out, exist_ok=True)
np.savez(f"{out}/val.npz", a=a, trig=trig.numpy(), shower=V["shower"].numpy(), layout=V["layout"].numpy())
at = a[trig.numpy()]
print(f"{AR.MODEL} {ver}: triggered {len(at)}  median {np.median(at):.3f} deg  "
      + "  ".join(f"<={c:g}: {100 * np.mean(at < c):.1f} %" for c in (0.25, 0.5, 1.0)) + f"  invalid {int((at >= 180).sum())}", flush=True)
