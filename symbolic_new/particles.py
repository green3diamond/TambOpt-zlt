"""Particles: number, energy, position and arrival time for the energy in each ring."""
import numpy as np

from .geometry import N_RINGS, PLANE_SPACING, RING_EDGES, RING_RADII

SPEED_OF_LIGHT = 299792458.0                                          # m/s
E_CUT = {"electron": 0.00999, "muon": 0.4995, "photon": 0.00999}      # GeV, just below the CORSIKA cuts


def mean_energy(plane, features, params):
    """Mean particle energy in GeV in each ring."""
    _, age, _, energy, cos_zenith, _, plane_energy, moliere = features
    y = np.array([[np.log(r), age, np.log(plane), energy, cos_zenith, plane_energy, moliere] for r in RING_RADII])
    return np.exp(params["b0"] + np.tanh(y @ params["u"].T + params["u0"]) @ params["b"])


def sample_energies(ring_energy, mean, burr, e_cut, rng):
    """Ring index and energy of each particle. The energies in a ring add up to the ring energy."""
    mean = np.maximum(mean, 1.001 * e_cut)
    count = np.minimum(rng.poisson(ring_energy / mean), ring_energy // e_cut).astype(int)
    ring = np.repeat(np.arange(N_RINGS), count)

    # Every particle gets the cut energy. The rest is shared with Burr XII random weights. Their mean
    # cancels in the share, so it is not needed here.
    k1, k2 = burr.T
    exponential = -np.log1p(-rng.uniform(size=len(ring)))
    weight = np.expm1(exponential / k2[ring])**(1 / k1[ring])
    share = weight / np.bincount(ring, weight, N_RINGS)[ring]
    return ring, e_cut + (ring_energy - count * e_cut)[ring] * share


def sample_positions(ring, rng):
    """Offsets in m from the axis, across and along the shower, uniform over the area of the ring."""
    r = np.sqrt(rng.uniform(RING_EDGES[ring]**2, RING_EDGES[ring + 1]**2))
    angle = rng.uniform(0, 2 * np.pi, len(ring))
    return r * np.cos(angle), r * np.sin(angle)


def sample_times(plane, ring, params, rng):
    """Arrival time in s of each particle since the start of the shower."""
    first, mean = (a * RING_RADII**b / plane**c for a, b, c in (params["first"], params["mean"]))
    delay = first[ring] + np.maximum(mean - first, 0)[ring] * rng.exponential(size=len(ring))
    return plane * PLANE_SPACING / SPEED_OF_LIGHT + delay * 1e-9
