"""Ground cells: energy and first arrival time of the particles in 10 m cells."""
import numpy as np

from .geometry import PLANE_SPACING

CELL_SIZE = 10.0                                                      # m
MAX_CELLS = {"electron": 4096, "muon": 25088, "photon": 8064}         # per shower


def project_to_ground(plane, across, along, direction):
    """Horizontal position in m, East and North of the start of the shower."""
    heading = direction[:2] / np.linalg.norm(direction[:2])
    sideways = np.array([-heading[1], heading[0]])
    axis = plane * PLANE_SPACING * direction[:2]
    return axis + across[:, None] * sideways + along[:, None] * abs(direction[2]) * heading


def remove_farthest(position):
    """Mask that leaves out the 10% of the particles farthest from the start of the shower."""
    distance = np.hypot(position[:, 0], position[:, 1])
    return distance <= np.percentile(distance, 90)


def sum_into_cells(plane, position, energy, time):
    """One row per cell: East and North of its centre in m, plane index from 0, energy in GeV, first time in s."""
    index = np.floor(position.astype(np.float32) / CELL_SIZE).astype(int)     # float32 as for the CORSIKA cells
    low = index.min(axis=0)
    n_north = np.ptp(index[:, 1]) + 1
    number = (index[:, 0] - low[0]) * n_north + index[:, 1] - low[1]
    number, cell = np.unique(number, return_inverse=True)

    centre = (np.column_stack(np.divmod(number, n_north)) + low + 0.5) * CELL_SIZE
    first_time = np.full(len(number), np.inf)
    np.minimum.at(first_time, cell, time)
    return np.column_stack([centre, np.full(len(number), plane - 1), np.bincount(cell, energy), first_time])


def keep_brightest(cells, n_max):
    """The n_max cells with the highest energy, still ordered by plane."""
    brightest = np.argsort(-cells[:, 3])[:n_max]
    return cells[np.sort(brightest)]
