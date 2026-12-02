"""Variant 'angleloss': the control's network and start weights, trained on the sig utility's reward instead of
the squared error: loss = mean(1 - d / sqrt(angle^2 + d^2)) + w_mse * mse_loss, angle in degrees.

Options (--opt key=value): d (deg, default 0.5), w_mse (default 0.1).
"""
import torch
from recon_variants import Variant, register, mse_loss, unit

EPS = 1e-12


def angle_deg_eps(pred, tgt):
    """angle_deg with an epsilon inside the cross-product norm, so d(angle)/d(pred) is finite at angle = 0"""
    a, b = unit(pred[:, :3]), unit(tgt[:, :3])
    s = (torch.linalg.cross(a, b) ** 2).sum(-1).add(EPS).sqrt()
    return torch.rad2deg(torch.atan2(s, (a * b).sum(-1)))


@register
class AngleLoss(Variant):
    name = "angleloss"

    def loss(self, pred, b):
        d = float(self.opts.get("d", "0.5")); w = float(self.opts.get("w_mse", "0.1"))
        ang = angle_deg_eps(pred, b["target"])
        return (1 - d / torch.sqrt(ang ** 2 + d ** 2)).mean() + w * mse_loss(pred, b["target"])
