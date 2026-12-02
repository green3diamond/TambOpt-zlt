"""Variant "height": the recon also sees the detector height z (Up) of the mountain surface.

Two extra per-detector inputs (base features: x, y relative to a reference detector, no height):
    dz   = (z_i - z_ref) / DZ_SCALE              z_ref: height of the reltime_features reference detector
    zref = (z_ref - z0) / ZREF_SCALE             broadcast to every detector (nothing absolute lost)
z0 = median detector height of the training rows. With nothing lit, the reference is the array mean (as for x, y).
The new columns enter at zero weight with in_mean 0 / in_std 1 (base class), so they are scaled here.
"""
import torch
from recon_variants import Variant, register, raw_inputs
from modules.surrogates.recon import reltime_features

DZ_SCALE, ZREF_SCALE = 300.0, 200.0         # smoke cache: std of the two columns ~1.0 and ~1.0


def reference(x, ref_e_min=1.0):
    """(B, n, 4) raw -> (k (B,), use_k (B,) bool): the reference detector of reltime_features (same rules, same
    order of argmin/argmax), use_k False when nothing is lit (then the reference is the array mean)."""
    E, T = x[..., 2], x[..., 3]
    lit, timed = E > 0, T > 0
    t_us = torch.expm1(T.clamp(min=0.0))
    big = torch.finfo(t_us.dtype).max
    k_t = torch.where(timed, t_us, torch.full_like(t_us, big)).argmin(dim=1)
    if ref_e_min > 0:
        strong = timed & (torch.expm1(E.clamp(min=0.0)) >= ref_e_min)
        k_s = torch.where(strong, t_us, torch.full_like(t_us, big)).argmin(dim=1)
        k_t = torch.where(strong.any(dim=1), k_s, k_t)
    k_e = torch.where(lit, E, torch.full_like(E, -big)).argmax(dim=1)
    any_t, any_l = timed.any(dim=1), lit.any(dim=1)
    return torch.where(any_t, k_t, k_e), any_t | any_l


def ref_pick(v, k, use_k):
    """(B, n) per-detector value -> (B,) its value at the reference (array mean when use_k is False)"""
    return torch.where(use_k, v.gather(1, k[:, None]).squeeze(1), v.mean(dim=1))


@register
class Height(Variant):
    name = "height"
    z0 = None

    def extra(self, b):
        x = raw_inputs(b)
        k, use_k = reference(x, 1.0)
        z = b["z"].to(x.dtype)
        zr = ref_pick(z, k, use_k)
        n = z.shape[1]
        return torch.stack([(z - zr[:, None]) / DZ_SCALE, ((zr - self.z0) / ZREF_SCALE)[:, None].expand(-1, n)], -1)

    def check(self, b):
        """the reference from reference() is the one reltime_features uses: x_i - x_ref, y_i - y_ref and x_ref, y_ref
        rebuilt from our index equal base feature columns 0, 1 and 6, 7 exactly"""
        x = raw_inputs(b); f = reltime_features(x, 1.0)
        k, use_k = reference(x, 1.0)
        p0 = torch.stack([ref_pick(x[..., 0], k, use_k), ref_pick(x[..., 1], k, use_k)], -1)
        # exact on rows with a reference detector; rows with nothing lit use the array mean, whose float reduction
        # order may differ between (B, n, 2) and (B, n) in the last bit, so those are compared to 1e-3 m
        bad = ((x[..., :2] - p0[:, None, :]) != f[..., :2]).flatten(1).any(1) | (p0 != f[:, 0, 6:8]).any(1)
        assert not (bad & use_k).any(), f"reference mismatch (x, y) on {int((bad & use_k).sum())} lit rows"
        assert torch.allclose(p0[~use_k], f[~use_k, 0, 6:8], atol=1e-3), "array-mean fallback mismatch"
        return int(use_k.sum()), len(use_k)

    def build(self, train):
        z = train["z"]
        self.z0 = float(z[:20000].median())
        n_ok = n_all = 0
        for lo in range(0, min(len(train["E"]), 65536), 4096):        # one-off check on up to 65536 training rows
            a, c = self.check({k: v[lo:lo + 4096] for k, v in train.items()}); n_ok += a; n_all += c
        e = torch.cat([self.extra({k: v[lo:lo + 4096] for k, v in train.items()}).reshape(-1, 2)
                       for lo in range(0, min(len(train["E"]), 65536), 4096)])
        print(f"[height] reference check passed on {n_all} rows ({n_ok} with a lit reference); z0 {self.z0:.1f} m; "
              f"new columns mean {e.mean(0).tolist()} std {e.std(0).tolist()}; z range [{float(z.min()):.1f}, "
              f"{float(z.max()):.1f}] m", flush=True)
        return super().build(train)
