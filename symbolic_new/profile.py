"""Longitudinal profile: the energy of each species as a smooth function of slant depth."""
import numpy as np

from .geometry import SPECIES


def gaisser_hillas(depths, profile):
    """Log of the energy in GeV at each depth, -inf where the profile is zero."""
    R = profile["R"]
    tau = (depths - profile["X_max"]) / profile["L"]
    lit = (1 + R * tau > 0) & (depths >= profile["X_start"])
    ln_energy = np.full(len(depths), -np.inf)
    ln_energy[lit] = profile["ln_E_max"] + np.log1p(R * tau[lit]) / R**2 - tau[lit] / R
    return ln_energy


def sample_parameters(energy, cos_zenith, params, rng):
    """Sample the five profile parameters of each species, fifteen correlated numbers in total."""
    e = (np.log10(energy) - params["log10_energy"]["mean"]) / params["log10_energy"]["std"]
    c = (cos_zenith - params["cos_zenith"]["mean"]) / params["cos_zenith"]["std"]
    primary = np.array([1, e, c, e * c])

    # Row m gives the m-th correlated number as a combination of independent normal numbers.
    noise = rng.standard_normal(15)
    rows = np.zeros((15, 15))
    m = 0
    profiles = {}
    for species in SPECIES:
        theta = {}
        for name, law in params[species].items():
            rows[m] = law["B"] @ rows[:m]
            rows[m, m] = 1
            rows[m] /= np.linalg.norm(rows[m])
            theta[name] = johnson_su(rows[m] @ noise, law, primary)
            m += 1
        profiles[species] = {
            "ln_E_max": theta["log10_E_max_over_E0"] * np.log(10) + np.log(energy),
            "X_max": theta["X_max"],
            "L": np.exp(theta["ln_L"]),
            "R": theta["R"],
            "X_start": theta["X_start"],
        }
    return profiles


def johnson_su(g, law, primary):
    """Transform a standard normal number to the skewed distribution of one profile parameter."""
    xi = law["xi"] @ primary
    gamma = law["gamma"] @ primary
    width = np.exp(np.clip(law["ln_lambda"] @ primary, -7, 3))
    delta = np.exp(np.clip(law["ln_delta"] @ primary, -3, 4))
    return law["scale"] * (xi + width * np.sinh((g - gamma) / delta))


def ends_early(profile, last_depth):
    """True if the profile falls to zero before the last plane."""
    return profile["R"] < 0 and profile["X_max"] - profile["L"] / profile["R"] < last_depth


def shower_age(depths, X_max):
    """Stage of the shower development, 1 at the maximum."""
    return np.clip(3 * depths / (depths + 2 * X_max), 0.2, 2.5)
