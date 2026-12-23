"""Checks of the model. Run with: python -m symbolic_new.test_model"""
import numpy as np

from .cells import MAX_CELLS, sum_into_cells
from .fluctuations import correction_functions
from .generate import generate_shower, load_parameters
from .geometry import N_RINGS, RING_EDGES, SPECIES, plane_depths
from .lateral import stretch_shares
from .particles import sample_energies, sample_positions
from .profile import gaisser_hillas

PROFILE = {"ln_E_max": 10.0, "X_max": 500.0, "L": 200.0, "R": 0.3, "X_start": 100.0}


def test_profile_has_its_maximum_at_X_max():
    ln_energy = gaisser_hillas(np.array([50.0, 400.0, 500.0, 600.0]), PROFILE)
    assert ln_energy[0] == -np.inf
    assert np.isclose(ln_energy[2], 10) and max(ln_energy[1], ln_energy[3]) < 10


def test_correction_functions_are_orthonormal():
    q = correction_functions(plane_depths(0.2), PROFILE)
    assert np.allclose(q.T @ q, np.eye(6))
    assert np.allclose(q.sum(axis=0), 0)      # orthogonal to a change of E_max


def test_stretching_moves_energy_outwards():
    shares = np.full(N_RINGS, 1 / N_RINGS)
    assert np.allclose(stretch_shares(shares, 1.0), shares)
    wide = stretch_shares(shares, 2.0)
    assert np.isclose(wide.sum(), 1) and np.all(np.cumsum(wide)[:-1] < np.cumsum(shares)[:-1])


def test_particles_keep_the_ring_energy_and_position():
    rng = np.random.default_rng(1)
    ring_energy = np.full(N_RINGS, 100.0)
    burr = np.tile([1.0, 3.0], (N_RINGS, 1))
    ring, energy = sample_energies(ring_energy, np.full(N_RINGS, 0.5), burr, 0.01, rng)
    assert np.allclose(np.bincount(ring, energy), ring_energy) and energy.min() >= 0.01
    r = np.hypot(*sample_positions(ring, rng))
    assert np.all((r >= RING_EDGES[ring]) & (r <= RING_EDGES[ring + 1]))


def test_cells_sum_energy_and_keep_the_first_time():
    position = np.array([[1.0, 1.0], [9.0, 9.0], [-1.0, 5.0]])
    cells = sum_into_cells(3, position, np.array([1.0, 2.0, 4.0]), np.array([5.0, 3.0, 1.0]))
    assert np.array_equal(cells, [[-5, 5, 2, 4, 1], [5, 5, 2, 3, 3]])


def test_full_shower():
    parameters = load_parameters()
    # Total energy in the cells of electrons, muons and photons in GeV.
    expected = {"EM": [502066.8676, 2081.1077, 649663.9566], "hadronic": [214578.9186, 292055.0700, 353888.6703]}
    for shower_class, energies in expected.items():
        shower = generate_shower(1e5, 80, 30, shower_class, seed=1, parameters=parameters)
        for species, energy in zip(SPECIES, energies):
            cells = shower[species]["cells"]
            assert len(cells) <= MAX_CELLS[species]
            assert np.isclose(cells[:, 3].sum(), energy, rtol=1e-6)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
