"""Observation planes, rings around the shower axis, and the atmosphere."""
import numpy as np

SPECIES = ("electron", "muon", "photon")

N_PLANES = 24
PLANES = np.arange(1, N_PLANES + 1)     # plane number k, counted from the start of the shower
PLANE_SPACING = 500.0                   # m, along the axis

# Ring edges in m. The last ring has no outer edge, and 12600 m is used where one is needed.
RING_EDGES = np.array([0, 1, 2, 5, 10, 20, 30, 50, 70, 100, 140, 200, 280, 400, 560, 800, 1100,
                       1600, 2300, 3200, 4500, 6400, 9000, 12600], dtype=float)
N_RINGS = len(RING_EDGES) - 1
# Geometric mean of the two edges, with 0.5 m as the inner edge of the first ring.
RING_RADII = np.sqrt(np.maximum(RING_EDGES[:-1], 0.5) * RING_EDGES[1:])

EARTH_RADIUS = 6371000.0                # m
START_ALTITUDE = 2500.0                 # m
MOLIERE_UNIT = 9.6                      # g/cm2


def air_density(altitude):
    """Air density in g/cm3 for altitudes below 11.4 km."""
    lower = 1183.6071 / 954248.34 * np.exp(-altitude / 9542.4834)
    upper = 1143.0425 / 800005.34 * np.exp(-altitude / 8000.0534)
    return np.where(altitude < 7000, lower, upper)


def altitude(distance, cos_zenith):
    """Altitude in m after a distance in m along the axis."""
    start = EARTH_RADIUS + START_ALTITUDE
    return np.sqrt(start**2 + distance**2 + 2 * start * distance * cos_zenith) - EARTH_RADIUS


def plane_depths(cos_zenith):
    """Slant depth of each plane in g/cm2, integrated in steps of 1 m."""
    steps = np.arange(N_PLANES * PLANE_SPACING) + 0.5
    depth = np.cumsum(air_density(altitude(steps, cos_zenith))) * 100    # 1 m = 100 cm
    return depth[(PLANES * PLANE_SPACING).astype(int) - 1]


def moliere_radius(plane, cos_zenith):
    """Moliere radius in m at a plane."""
    return MOLIERE_UNIT / air_density(altitude(plane * PLANE_SPACING, cos_zenith)) / 100
