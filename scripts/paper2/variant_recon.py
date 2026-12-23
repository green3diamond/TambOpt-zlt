"""A recon_variants.py model as the reconstruction of Stage 4 (--recon-type variant): drop-in for the DeepSets recon
in objective.utility_of_xy, with the interface of analytic_diff.AnalyticRecon: bind(kernel, primaries) per sub-batch,
then recon(features (B, n, 4)) -> (B, 4) [direction, log E]. Builds the rows the variant expects (xy, height and terrain
normal from the surface map, E and T from the kernel output, mu from the kernel's expected counts) and calls its
predict. Weights are frozen; gradients reach the detector positions through the features (plane fit, residuals).
"""
import argparse, glob, importlib, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recon_variants as RV  # noqa: E402
for _f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rv_*.py"))):
    importlib.import_module(os.path.basename(_f)[:-3])


class VariantRecon:
    def __init__(self, model_dir, start_dir, surface):
        self.M = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=False)
        ckpt = torch.load(os.path.join(start_dir, "recon.pt"), map_location="cpu", weights_only=False)
        self.v = RV.VARIANTS[self.M["variant"]](argparse.Namespace(), ckpt); self.v.opts = self.M.get("opts", {})
        self.surface, self.model, self.kern, self.prim = surface, None, None, None
        print(f"[recon] variant {self.M['variant']} {self.v.opts} <- {model_dir}", flush=True)

    def bind(self, kern, prim):
        self.kern, self.prim = kern, prim

    def rows(self, feats):
        e, n = feats[0, :, 0], feats[0, :, 1]; B = feats.shape[0]; h = 5.0      # one layout for the whole sub-batch
        s = self.surface
        dE = (s(n, e + h) - s(n, e - h)) / (2 * h); dN = (s(n + h, e) - s(n - h, e)) / (2 * h)
        nrm = torch.nn.functional.normalize(torch.stack([-dE, -dN, torch.ones_like(dE)], -1), dim=-1)
        return dict(xy=feats[..., :2], z=s(n, e)[None].expand(B, -1), nrm=nrm[None].expand(B, -1, -1),
                    E=feats[..., 2], T=feats[..., 3].clamp(min=0.0), mu=self.kern.mu.to(feats.dtype),
                    target=self.prim[:, :4].to(feats.dtype))

    def __call__(self, feats):
        b = self.rows(feats)
        if self.model is None:
            with torch.no_grad():
                rep = max(1, -(-4 // feats.shape[0]))               # build reads the input width from 4 rows
                self.model = self.v.build({k: torch.cat([t.detach()] * rep) for k, t in b.items()})
            self.model.load_state_dict(self.M["state_dict"]); self.model.eval().requires_grad_(False)
        return self.v.predict(self.model, b)
