"""Lateral distribution: how the energy on a plane is divided over the rings around the axis."""
import numpy as np
from scipy.special import expit, logit, softmax

from .geometry import N_PLANES, N_RINGS, PLANES, RING_EDGES, RING_RADII

BREAKS = np.array([16.0, 256.0, 512.0, 4096.0])     # m, distances where the power law changes


def plane_features(energy, cos_zenith, plane_energy, age, moliere):
    """The eight variables of a plane that set its lateral distribution."""
    c = max(abs(cos_zenith), 1e-3)
    return np.array([1, age, age**2, np.log10(energy) - 5.5, c, np.log(c),
                     np.log(plane_energy) - 10, np.log(moliere / 100)])


def reference_shares(features, params):
    """Fraction of the energy in each ring: a power law in radius that changes at four distances."""
    r = RING_RADII[1:-1]
    ring_width = np.log(RING_EDGES[2:-1] / RING_EDGES[1:-2])
    p = params["p"] @ features
    ln_weights = np.zeros(N_RINGS)
    ln_weights[1:-1] = (np.log(ring_width) + params["C"] @ features
                        + p[0] * np.log(r) + np.log(1 + r[:, None] / BREAKS) @ p[1:])
    ln_weights[-1] = params["T"] @ features
    return softmax(ln_weights)


def sample_widths(energy, ages, params, rng):
    """Random width of the distribution on each plane, correlated between neighbouring planes."""
    b = params["beta"]
    ln_k = np.log(PLANES)
    early = np.maximum(0, 1 - ((PLANES - 1) / 3)**2)       # 1 on the first plane, 0 from the fourth
    mean = (b[0] * np.tanh(b[1] * (ln_k - b[2])) + b[3] + b[4] * (np.log10(energy) - 5.5) + b[5] * ages
            + early * np.clip(b[6] + b[7] * (ages - 0.5), -0.5, 0.5))
    std = np.exp(b[8] + b[9] * ln_k + b[10] * early)

    rho = params["rho"]
    noise = rng.standard_normal(N_PLANES)
    for k in range(1, N_PLANES):
        noise[k] = rho * noise[k - 1] + np.sqrt(1 - rho**2) * noise[k]
    return 10**(mean + std * noise)


def stretch_shares(shares, width):
    """Fraction of the energy in each ring after all distances from the axis are multiplied by the width."""
    ln_r = np.log(RING_EDGES[1:-1])
    inside = logit(np.clip(np.cumsum(shares)[:-1], 1e-6, 1 - 1e-6))
    # Linear interpolation in ln r, continued beyond the first and last edge.
    target = ln_r - np.log(width)
    j = np.clip(np.searchsorted(ln_r, target) - 1, 0, len(ln_r) - 2)
    slope = (inside[j + 1] - inside[j]) / (ln_r[j + 1] - ln_r[j])
    fraction = np.maximum.accumulate(expit(inside[j] + slope * (target - ln_r[j])))
    return np.diff(np.concatenate([[0], fraction, [1]]))
