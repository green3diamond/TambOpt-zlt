"""Generate one air shower.

    python -m symbolic_new.generate --class EM --energy 1e6 --zenith 80 --seed 1 --out shower.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .cells import MAX_CELLS, keep_brightest, project_to_ground, remove_farthest, sum_into_cells
from .fluctuations import add_fluctuations
from .geometry import PLANES, SPECIES, moliere_radius, plane_depths
from .lateral import plane_features, reference_shares, sample_widths, stretch_shares
from .particles import E_CUT, mean_energy, sample_energies, sample_positions, sample_times
from .profile import ends_early, sample_parameters, shower_age


def load_parameters():
    """Fitted numbers of both shower classes, with lists as arrays."""
    def lists_to_arrays(node):
        return {key: np.array(value) if isinstance(value, list) else value for key, value in node.items()}

    text = Path(__file__).with_name("parameters.json").read_text()
    return json.loads(text, object_hook=lists_to_arrays)


def generate_shower(energy, zenith, azimuth, shower_class, seed, parameters=None, limit_zenith=False):
    """Energy on the planes and ground cells of each species.

    energy        energy of the primary in GeV, 1e5 to 1e7
    zenith        direction of travel in degrees from up, 60 to 100
    azimuth       direction of travel in degrees from East to North
    shower_class  "EM" or "hadronic"
    parameters    output of load_parameters(), to avoid reading the file for every shower
    limit_zenith  if True, a zenith angle outside the range is allowed. The shower is generated for the
                  nearest angle in the range, and its cells are placed along the true direction.
    """
    nearest = min(max(zenith, 60), 100)
    if not 1e5 <= energy <= 1e7 or (zenith != nearest and not limit_zenith):
        raise ValueError("the model is fitted for 1e5 to 1e7 GeV and zenith angles of 60 to 100 degrees")
    params = (parameters or load_parameters())[shower_class]
    theta, phi = np.radians([zenith, azimuth])
    direction = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    cos_zenith = np.cos(np.radians(nearest))
    depths = plane_depths(cos_zenith)

    # Separate random numbers for the profile and the particles.
    profile_seed, particle_seed = np.random.SeedSequence(seed).spawn(2)
    profiles, energies = plane_energies(energy, cos_zenith, depths, params, np.random.default_rng(profile_seed))
    rng = np.random.default_rng([particle_seed.generate_state(1)[0], 0])
    shower = {}
    for species in SPECIES:
        ages = shower_age(depths, profiles[species]["X_max"])
        cells = ground_cells(species, energy, cos_zenith, direction, energies[species], ages, params, rng)
        shower[species] = {"plane_energy": energies[species], "cells": cells}
    return shower


def plane_energies(energy, cos_zenith, depths, params, rng):
    """Profile parameters of one shower, and the energy of each species on each plane."""
    profiles = sample_parameters(energy, cos_zenith, params["profile"], rng)
    while any(ends_early(profile, depths[-1]) for profile in profiles.values()):
        profiles = sample_parameters(energy, cos_zenith, params["profile"], rng)
    return profiles, add_fluctuations(profiles, depths, energy, params["fluctuations"], rng)


def ground_cells(species, energy, cos_zenith, direction, plane_energy, ages, params, rng):
    """Cells of one species: energy on each plane -> rings -> particles -> arrival times -> cells."""
    widths = sample_widths(energy, ages, params["width"][species], rng)
    cells = [np.zeros((0, 5))]
    for plane, E, age, width in zip(PLANES, plane_energy, ages, widths):
        if E == 0:
            continue
        features = plane_features(energy, cos_zenith, E, age, moliere_radius(plane, cos_zenith))
        shares = stretch_shares(reference_shares(features, params["lateral"][species]), width)

        mean = mean_energy(plane, features, params["mean_energy"][species])
        ring, particle_energy = sample_energies(E * shares, mean, params["burr"][species], E_CUT[species], rng)
        if len(ring) == 0:
            continue
        across, along = sample_positions(ring, rng)
        time = sample_times(plane, ring, params["times"][species], rng)

        position = project_to_ground(plane, across, along, direction)
        keep = remove_farthest(position)
        cells.append(sum_into_cells(plane, position[keep], particle_energy[keep], time[keep]))
    return keep_brightest(np.concatenate(cells), MAX_CELLS[species])


def main():
    parser = argparse.ArgumentParser(description="Generate one air shower.")
    parser.add_argument("--class", dest="shower_class", choices=("EM", "hadronic"), required=True)
    parser.add_argument("--energy", type=float, required=True, help="GeV, 1e5 to 1e7")
    parser.add_argument("--zenith", type=float, required=True, help="degrees from up, 60 to 100")
    parser.add_argument("--azimuth", type=float, default=0.0, help="degrees from East to North")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="output .npz file")
    args = parser.parse_args()

    shower = generate_shower(args.energy, args.zenith, args.azimuth, args.shower_class, args.seed)
    np.savez_compressed(args.out, **{f"{species}.{name}": array for species in SPECIES
                                     for name, array in shower[species].items()})
    for species in SPECIES:
        cells = shower[species]["cells"]
        print(f"{species}: {len(cells)} cells, {cells[:, 3].sum():.4g} GeV")


if __name__ == "__main__":
    main()
