"""Test 4, plane-fit seed: a weighted linear plane fit c t = s . x + c t0 of the arrival times (analytic_reco._lsq_seed,
centred per row, double precision) given to the recon as inputs (seed_in) or as the base of its output (seed_res).

Fits: 1 all timed detectors equally weighted, 2 timed detectors weighted by min(mu, 10), 3 hits only (mu >= 1, timed).
A row with < 3 usable detectors falls back to -n (into the terrain, along the local normal) and is flagged invalid.
The fitted direction is the propagation direction (time grows along it), the convention of target[:, :3].
Never uses rho or the target as an input.

    python recon_variants.py seed_in  <out> --cache ... --start ...                (control weights, lr 3e-5)
    python recon_variants.py seed_res <out> --cache ... --start ... --lr 3e-4     [--opt loss=angle]
    python recon_variants.py seed_hits <out> --cache ... --start ... --lr 3e-4 --opt loss=angle --opt zero_last=1
        [--opt counts=1] [--opt trig_only=1]          (seed = fit 3 where it exists, else fit 2)
"""
import os
import torch
from recon_variants import Variant, register, reltime_features, raw_inputs, angle_deg, unit, triggered, mse_loss, take, THR
from modules.optimize.analytic_reco import C_LIGHT, local_plane_normal

KM = 1000.0
W_MU_MAX = 10.0
# Stage 4 only (gradients w.r.t. the detector positions): rows whose seed fit is unstable get the seed direction and
# the seed features WITHOUT gradient (values unchanged); their gradient then comes from the 9 base inputs and the
# trigger probability alone. TAMBOPT_SEED_CUT="disc=<a>,cond=<b>,mid=<c>" or "all": a row is cut when its seed fit has
# 0 < disc < a (direction completed along the terrain normal close to grazing: d ~ sqrt(disc)), lam_min / lam_max < b
# or lam_mid / lam_max < c (eigenvalues of the weighted position matrix: detectors nearly in a plane / on a line).
SEED_CUT = dict(all=False, disc=0.0, cond=0.0, mid=0.0)
for _kv in filter(None, os.environ.get("TAMBOPT_SEED_CUT", "").split(",")):
    if _kv == "all":
        SEED_CUT["all"] = True
    else:
        SEED_CUT[_kv.split("=")[0]] = float(_kv.split("=")[1])


def positions(b):
    return torch.cat([b["xy"], b["z"][..., None]], -1)                                  # (B, n, 3) m


def fit_weights(b):
    """the three weightings (B, n) of the diagnostics; zero = not used"""
    timed = (b["T"] > 0).float()
    return dict(equal=timed, mu10=timed * b["mu"].clamp(min=0, max=W_MU_MAX),
                hits=timed * (b["mu"] >= 1).float())


def plane_fit(b, w):
    """weighted plane fit, vectorised over rows. Returns unit direction d (B, 3), linear solution s (B, 3) [m/m],
    t0 (B,) [us] relative to the weighted centroid (xc (B, 3), tc (B,)), valid (B,) (>= 3 usable detectors)."""
    x = positions(b).double(); t = torch.expm1(b["T"].double().clamp(min=0)); w = w.double()
    use = w > 0
    valid = use.sum(1) >= 3
    W = w.sum(1).clamp(min=1e-30)
    xc = (w[..., None] * x).sum(1) / W[:, None]; tc = (w * t).sum(1) / W
    X = x - xc[:, None]; tt = (t - tc[:, None]) * use
    A = torch.cat([X, torch.full_like(tt[..., None], C_LIGHT)], -1)                    # (B, n, 4)
    AtA = torch.einsum("bni,bn,bnj->bij", A, w, A)
    lam = torch.linalg.eigvalsh(AtA[:, :3, :3].detach())                                # ascending
    ridge = 1e-9 * AtA.diagonal(dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)
    AtA = AtA + (ridge[:, None, None] + 1e-12) * torch.eye(4, device=x.device, dtype=A.dtype)
    Atb = torch.einsum("bni,bn,bn->bi", A, w, C_LIGHT * tt)
    sol = torch.linalg.solve(AtA, Atb[..., None])[..., 0]
    s, t0 = sol[:, :3], sol[:, 3]
    n_plane = local_plane_normal(b["nrm"].double(), use)
    sn = (s * n_plane).sum(-1)
    disc = sn ** 2 - ((s * s).sum(-1) - 1)
    k = -sn - torch.sqrt(disc.clamp(min=1e-12))                 # floor: finite gradient where disc <= 0 (not selected)
    d = torch.where((disc > 0)[:, None], s + k[:, None] * n_plane, s)
    d = torch.where(valid[:, None], unit(d), -n_plane)
    lmax = lam[:, 2].clamp(min=1e-30)
    return dict(d=d, s=s, t0=t0, xc=xc, tc=tc, valid=valid, disc=disc.detach(), cond=lam[:, 0] / lmax,
                mid=lam[:, 1] / lmax, nuse=use.sum(1))


def residual(b, f):
    """(B, n) time residual of every timed detector to the plane of fit f, in units of 100 ns, clipped to +-10; 0 for
    untimed detectors and rows without a valid fit"""
    x = positions(b).double(); timed = b["T"] > 0
    t = torch.expm1(b["T"].double().clamp(min=0))
    res_us = (t - f["tc"][:, None]) - ((x - f["xc"][:, None]) * f["s"][:, None]).sum(-1) / C_LIGHT - f["t0"][:, None]
    return torch.where(timed & f["valid"][:, None], (res_us * 1000.0 / 100.0).clamp(-10, 10), torch.zeros_like(res_us))


def seed_features(b, f2=None):
    """(extra (B, n, 10) float, seed 2 direction (B, 3) float, valid (B,))"""
    ws = fit_weights(b)
    f1 = plane_fit(b, ws["equal"]); f2 = plane_fit(b, ws["mu10"]) if f2 is None else f2
    B, n = b["E"].shape
    x = positions(b).double()
    res = residual(b, f2)
    mu = b["mu"].double().clamp(min=0); M = mu.sum(1, keepdim=True)
    cm = torch.where(M > 0, (mu[..., None] * x).sum(1) / M.clamp(min=1e-30), x.mean(1))   # mu-weighted centroid
    r = x - cm[:, None]; d2 = f2["d"]
    perp = (r - (r * d2[:, None]).sum(-1, keepdim=True) * d2[:, None]).norm(dim=-1) / KM
    dz = r[..., 2] / 300.0
    flag = f2["valid"].double()[:, None].expand(B, n)
    e = torch.cat([f1["d"][:, None].expand(B, n, 3), d2[:, None].expand(B, n, 3),
                   res[..., None], perp[..., None], dz[..., None], flag[..., None]], -1)
    return e.float(), d2.float(), f2["valid"]


def hits_seed_features(b, counts=False):
    """Seed = fit 3 (hits only: mu >= 1 and timed) where it exists (>= 3 hits, i.e. the triggered rows), else fit 2.
    Returns (extra (B, n, 15 or 17) float, seed direction (B, 3) float, "fit 3 used" (B,), info: disc, cond, mid, nuse
    of the seed's fit, (B,) each). Extra inputs: the 10 of
    seed_features, the seed direction (3), the time residual to the plane of fit 3 (0 without it), the flag "fit 3
    used"; with counts also per detector the hit flag and log1p(mu), so the network can tell the hits from the rest."""
    ws = fit_weights(b)
    f2, f3 = plane_fit(b, ws["mu10"]), plane_fit(b, ws["hits"])
    e = seed_features(b, f2)[0].double()
    B, n = b["E"].shape
    use3 = f3["valid"]
    d = torch.where(use3[:, None], f3["d"], f2["d"])
    cols = [e, d[:, None].expand(B, n, 3), residual(b, f3)[..., None], use3.double()[:, None, None].expand(B, n, 1)]
    if counts:
        mu = b["mu"].double().clamp(min=0)
        cols += [((b["T"] > 0) & (mu >= 1)).double()[..., None], torch.log1p(mu)[..., None]]
    info = {k: torch.where(use3, f3[k], f2[k]) for k in ("disc", "cond", "mid", "nuse")}
    return torch.cat(cols, -1).float(), d.float(), use3, info


def seed_cut(info):
    """(B,) rows whose seed gets no gradient (SEED_CUT), or None when the cut is off"""
    c = SEED_CUT
    if c["all"]:
        return torch.ones_like(info["disc"], dtype=torch.bool)
    if not (c["disc"] or c["cond"] or c["mid"]):
        return None
    return ((info["disc"] > 0) & (info["disc"] < c["disc"])) | (info["cond"] < c["cond"]) | (info["mid"] < c["mid"])


def angle_loss(pred, tgt, d=0.5):
    a = angle_deg(pred, tgt)
    return (1 - d / torch.sqrt(a ** 2 + d ** 2)).mean() + 0.1 * mse_loss(pred, tgt)


def _stats(a):
    return f"median {a.median():.3f} deg  " + "  ".join(f"<={t:g}: {100 * (a < t).float().mean():.1f} %" for t in THR)


@torch.no_grad()
def diagnostics(val, chunk=4096):
    """Step A: the plane fit alone on the validation rows"""
    n = len(val["E"]); tr = triggered(val); tgt = val["target"]
    print(f"[plane fit alone] val rows {n}, triggered {int(tr.sum())}", flush=True)
    for name in ("equal", "mu10", "hits"):
        ds, vs = [], []
        for lo in range(0, n, chunk):
            b = {k: v[lo:lo + chunk] for k, v in val.items()}
            f = plane_fit(b, fit_weights(b)[name]); ds.append(f["d"].float()); vs.append(f["valid"])
        dd, vv = torch.cat(ds), torch.cat(vs)
        a = angle_deg(dd, tgt)
        print(f"  fit {name:5s} triggered: {_stats(a[tr & vv])}  | fallback rows {int((~vv).sum())} "
              f"(triggered {int((tr & ~vv).sum())})" + (f", their median {a[~vv].median():.2f} deg" if (~vv).any() else ""),
              flush=True)
        print(f"            convention check (triggered valid): share > 90 deg {100 * (a[tr & vv] > 90).float().mean():.2f} %,"
              f" median with flipped sign {angle_deg(-dd, tgt)[tr & vv].median():.2f} deg", flush=True)


class _Seed(Variant):
    def extra(self, b):
        return seed_features(b)[0]

    def loss(self, pred, b):
        if self.opts.get("loss") == "angle":
            return angle_loss(pred, b["target"], float(self.opts.get("d", 0.5)))
        return mse_loss(pred, b["target"])

    def fit(self, model, train, val, log):
        diagnostics(val)
        return super().fit(model, train, val, log)


@register
class SeedIn(_Seed):
    """control weights + the seed inputs (at zero weight at the start)"""
    name = "seed_in"


@register
class SeedRes(_Seed):
    """from scratch: direction = unit(seed 2) + 0.1 * raw direction output; log E from the network"""
    name = "seed_res"
    scratch = True
    SCALE = 0.1

    def build(self, train):
        m = super().build(train)
        with torch.no_grad():
            m.out_mean[:3] = 0.0; m.out_std[:3] = 1.0                   # zero raw output = zero correction
            if self.opts.get("zero_last", "0") == "1":
                last = [l for l in m.decoder.modules() if isinstance(l, torch.nn.Linear)][-1]
                last.weight[:3].zero_(); last.bias[:3].zero_()
        return m

    def predict(self, model, b):
        e, d2, _ = seed_features(b)
        out = model(torch.cat([reltime_features(raw_inputs(b), 1.0), e], -1))
        return torch.cat([d2 + self.SCALE * out[:, :3], out[:, 3:]], -1)


@register
class SeedHits(SeedRes):
    """as seed_res, with the hits-only plane fit as the seed where it exists (hits_seed_features).
    --opt counts=1: hit flag and log1p(mu) per detector as inputs; --opt trig_only=1: train on the triggered rows only
    (only they have the hits-only seed, and only they are scored); --opt zero_last=1: start exactly at the seed."""
    name = "seed_hits"

    def _feat(self, b):
        e, d, use3, info = hits_seed_features(b, self.opts.get("counts", "0") == "1")
        self.last_info = info
        cut = seed_cut(info)
        if cut is not None:
            e = torch.where(cut[:, None, None], e.detach(), e); d = torch.where(cut[:, None], d.detach(), d)
        return e, d, use3

    def extra(self, b):
        return self._feat(b)[0]

    def predict(self, model, b):
        e, d, _ = self._feat(b)
        out = model(torch.cat([reltime_features(raw_inputs(b), 1.0), e], -1))
        return torch.cat([d + self.SCALE * out[:, :3], out[:, 3:]], -1)

    def fit(self, model, train, val, log):
        if self.opts.get("trig_only", "0") == "1":
            train = take(train, torch.nonzero(triggered(train)).squeeze(1))
            print(f"training on the {len(train['E'])} triggered rows only", flush=True)
        return super().fit(model, train, val, log)
