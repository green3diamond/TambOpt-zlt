"""Hybrid Malata layouts for the structure-utility test (99 detectors, as the fixed layouts of
plots/analysis/run19/triplets/make_triplets.py): writes <out>/<name>.pt and <out>/layouts.txt.

    core<R>_<k>_grid<n>      k detectors on a sunflower disk of radius R at the region centre + an even grid of n
    core<R>_<k>_disk<R2>     k in the core + the rest on the sunflower annulus R..R2
    graded_R<R>              golden-angle spiral with r = R i / n (density ~ 1 / r)
    clu<K>x<M>_r<r>          K cluster centres on an even grid, M detectors on a sunflower disk of radius r around each
    clu<K>x<M>_r<r>_grid<n>  the same plus an even grid of n
Detectors off the region snap to its nearest face, as everywhere in the pipeline.

    python scripts/paper2/make_hybrids.py <out dir>      (under slurm/run20_guard.sh)
"""
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import modules.constants as C  # noqa: E402
from modules.geometry import load_tr_mountain, sample_initial_layout_ne, project_to_mountain_ne  # noqa: E402

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
m = load_tr_mountain(C.GEOMETRY_PATH_RESOLVED, C.GEOMETRY_GROUP, C.DET_KEY, east_entry=C.EAST_ENTRY,
                     layer_east_dx=C.LAYER_EAST_DX, n_planes=C.N_PLANES)
centre = np.asarray(m.centroids_ENU)[:, :2].mean(0)
GA = np.pi * (3 - np.sqrt(5))
N = 99
lines = []


def grid(n):
    torch.manual_seed(0)
    e, nn = (np.asarray(t, float) for t in sample_initial_layout_ne(m, n_units=n, scheme="grid"))
    assert e.size == n, (n, e.size)
    return e, nn


def sunflower(n, R, r0=0.0, c=centre):
    i = np.arange(n) + 0.5
    r, th = np.sqrt(r0 ** 2 + (R ** 2 - r0 ** 2) * i / n), i * GA
    return c[0] + r * np.cos(th), c[1] + r * np.sin(th)


def cat(*parts):
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def save(name, en):
    assert len(en[0]) == N, (name, len(en[0]))
    e, n = project_to_mountain_ne(m, torch.as_tensor(en[0]).float(), torch.as_tensor(en[1]).float())
    p = os.path.join(OUT, f"{name}.pt")
    torch.save(dict(x=e.float(), y=n.float()), p)
    lines.append(f"{name}={p}")
    d = np.hypot(e.numpy() - centre[0], n.numpy() - centre[1])
    print(f"{name}: r from centre min {d.min():.0f} median {np.median(d):.0f} max {d.max():.0f} m", flush=True)


for R, k in ((50, 21), (100, 33), (100, 50), (200, 33), (200, 50)):
    save(f"core{R}_{k}_grid{N - k}", cat(sunflower(k, R), grid(N - k)))
save("core100_33_disk400", cat(sunflower(33, 100), sunflower(66, 400, r0=100)))
for R in (250, 400):
    i = np.arange(N) + 0.5
    save(f"graded_R{R}", (centre[0] + R * i / N * np.cos(i * GA), centre[1] + R * i / N * np.sin(i * GA)))


def clusters(K, M, r):
    ce, cn = grid(K)
    return cat(*[sunflower(M, r, c=(ce[j], cn[j])) for j in range(K)])


for K, M, r in ((9, 11, 50), (9, 11, 100), (11, 9, 50)):
    save(f"clu{K}x{M}_r{r}", clusters(K, M, r))
save("clu9x7_r50_grid36", cat(clusters(9, 7, 50), grid(36)))
open(os.path.join(OUT, "layouts.txt"), "w").write("\n".join(lines) + "\n")
print(f"{len(lines)} layouts -> {OUT}/layouts.txt")
