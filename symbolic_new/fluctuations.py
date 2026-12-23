"""Random deviations of the plane energies from the smooth profile.

Six correction functions with random amplitudes are added to the log of the energy. The first five
mostly change the first planes and the sixth mostly changes the last planes.
"""
import numpy as np

from .geometry import SPECIES
from .profile import gaisser_hillas

N_FUNCTIONS = 6
MIN_PLANES = 10      # a species with energy on fewer planes gets no corrections


def add_fluctuations(profiles, depths, energy, params, rng):
    """Energy in GeV of each species on each plane."""
    smooth = {s: gaisser_hillas(depths, profiles[s]) for s in SPECIES}
    summary = {s: describe_profile(profiles[s], smooth[s], depths, energy) for s in SPECIES}
    means = mean_amplitudes(summary, energy, params)
    noise = correlated_noise(params, rng)

    energies = {}
    for s in SPECIES:
        lit = np.isfinite(smooth[s])
        ln_energy = smooth[s].copy()
        if lit.sum() >= MIN_PLANES:
            amplitudes = means[s] + fluctuation_size(s, summary, energy, params[s]) * noise[s]
            correction = correction_functions(depths[lit], profiles[s]) @ amplitudes
            ln_energy[lit] += limit_corrections(correction, smooth[s][lit], params[s])
        energies[s] = np.exp(ln_energy)
    return energies


def correction_functions(depths, profile):
    """Six orthonormal functions of the plane, one per column.

    Changes that a different E_max, X_max, L or R would also produce are projected out.
    """
    nu = np.arange(len(depths)) / 0.4
    raw = np.column_stack([nu**n * np.exp(-nu) for n in range(5)] + [np.exp(-nu[::-1])])

    # Derivatives of the smooth profile with respect to its four parameters.
    R = profile["R"]
    tau = (depths - profile["X_max"]) / profile["L"]
    u = 1 + R * tau
    derivatives = np.column_stack([np.ones_like(tau), tau / u, tau**2 / u,
                                   (R * tau + R * tau / u - 2 * np.log1p(R * tau)) / R**3])
    basis = np.linalg.qr(derivatives)[0]
    functions, r = np.linalg.qr(raw - basis @ (basis.T @ raw))
    return functions * np.sign(np.diag(r))


def describe_profile(profile, smooth, depths, energy):
    """Quantities of the smooth profile that set the amplitudes. Y are log energies relative to the primary."""
    tau = (depths - profile["X_max"]) / profile["L"]
    lit = np.flatnonzero(np.isfinite(smooth))
    Y = np.clip(smooth - np.log(energy), -35, 3)
    return {
        "Y_max": profile["ln_E_max"] - np.log(energy),
        "Y_1": Y[lit[0]] if len(lit) > 0 else -35.0,
        "Y_5": Y[lit[4]] if len(lit) > 4 else -35.0,
        "tau_start": (profile["X_start"] - profile["X_max"]) / profile["L"],
        "tau_first": tau[lit[0]] if len(lit) > 0 else tau[0],
        "tau_last": tau[-1],
        "R": profile["R"],
        "X_max": profile["X_max"] / 1000,      # in 1000 g/cm2
    }


def mean_amplitudes(summary, energy, params):
    """Mean of the six amplitudes of each species."""
    terms = {"EM": em_terms, "hadronic": hadronic_terms}[params["terms"]]
    means = {}
    for s in SPECIES:
        mu = np.zeros(N_FUNCTIONS)
        mu[:2] = np.clip(params[s]["mu"] @ terms(s, summary, energy), params[s]["mu_min"], params[s]["mu_max"])
        for n in range(2, 5):
            mu[n] = params["K"][0] * mu[n - 1] + params["K"][1] * mu[n - 2]
        means[s] = params[s]["offset"] + mu
    return means


def em_terms(species, summary, energy):
    """Terms of the mean amplitudes for EM showers."""
    d, electron, photon = summary[species], summary["electron"], summary["photon"]
    rise = d["Y_5"] - d["Y_1"]
    return np.array([
        -(electron["Y_max"] - electron["Y_1"]) * d["tau_start"],
        d["tau_last"] * d["tau_first"],
        d["tau_first"] * np.sqrt(abs(rise)),
        photon["Y_max"] * np.tanh(electron["Y_max"]),
        d["tau_last"] / (1 + abs(1 + d["R"] * d["tau_last"])),
        d["Y_5"],
        rise,
    ])


def hadronic_terms(species, summary, energy):
    """Terms of the mean amplitudes for hadronic showers."""
    d = summary[species]
    rise = d["Y_5"] - d["Y_1"]
    drop = d["Y_max"] - d["Y_5"]
    return np.array([
        d["tau_last"] * drop**2,
        np.log(energy / 1e6) * drop,
        rise**2 * drop,
        rise**2 * d["tau_first"],
        drop**2,
        rise**2,
        rise,
    ])


def fluctuation_size(species, summary, energy, params):
    """Factor that multiplies the random part of the amplitudes."""
    electron, muon, photon = (summary[s] for s in SPECIES)
    terms = np.array([
        np.log(energy / 1e6) / (1 + muon["X_max"]**2) + muon["Y_5"],
        abs(electron["X_max"]) + photon["X_max"],
        summary[species]["Y_1"],
        summary[species]["Y_max"],
    ])
    return np.exp(np.clip(params["chi"] @ terms, params["chi_min"], params["chi_max"]))


def correlated_noise(params, rng):
    """Six normal random numbers per species, correlated between the functions and the species."""
    # mixing[a, :, b, :] connects the functions of species a with those of species b.
    mixing = np.zeros((3, 6, 3, 6))
    for matrix in params["matrices"]:
        block = matrix["coefficient"] * pattern(matrix["function"], matrix["distance"])
        for pair in matrix["pairs"].split():
            a, b = ("emp".index(letter) for letter in pair)      # electron, muon, photon
            mixing[a, :, b] += block
            if a != b:
                mixing[b, :, a] += block
    mixing = mixing.reshape(18, 18)
    np.fill_diagonal(mixing, 1)

    n = np.arange(1, N_FUNCTIONS + 1)
    design = np.column_stack([np.ones(N_FUNCTIONS), n - 3.5, (n - 3.5)**2, n == 1, n == 6])
    std = np.exp(np.concatenate([design @ params[s]["v"] for s in SPECIES]))
    rows = std[:, None] * mixing / np.linalg.norm(mixing, axis=1, keepdims=True)
    covariance = rows @ rows.T
    z = np.linalg.cholesky(covariance) @ rng.standard_normal(18)
    return dict(zip(SPECIES, z.reshape(3, 6)))


def pattern(name, distance):
    """6 x 6 matrix over the functions n and m, optionally only for pairs with |n - m| = distance."""
    n, m = np.indices((6, 6)) + 1
    d = abs(n - m)
    centre = (n + m - 7) / 5
    values = {
        "all": np.ones((6, 6)),
        "first": np.minimum(n, m) == 1,
        "last": np.maximum(n, m) == 6,
        "early": np.maximum(n, m) < 6,
        "distant": d >= 3,
        "lag": 1 / (1 + d),
        "product": (n - 1) * (m - 1) / 25,
        "trend": centre,
        "near trend": (d <= 1) * centre,
        "curve": centre**2,
    }[name]
    return values if distance is None else values * (d == distance)


def limit_corrections(correction, smooth, params):
    """Scale the correction down if it raises the energy more than allowed."""
    room = np.maximum(smooth.max() + params["V"] - smooth, 0)
    allowed = np.minimum(params["U"], room)
    up = correction > 0
    return correction * np.min(allowed[up] / correction[up], initial=1)
