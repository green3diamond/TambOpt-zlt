"""Generate a shower file for the detector pipeline.

Every shower of an existing pipeline file is generated again with this model, for the same energy, direction
and class. The new file has the same format and order, so the pipeline can read it without changes.

    python -m symbolic_new.shower_set draw  --source old.pt --out new.pt                (as a Slurm array)
    python -m symbolic_new.shower_set merge --source old.pt --out new.pt --tasks 400    (after all 400 tasks)
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import showerdata
import torch

from .generate import generate_shower
from .geometry import SPECIES

CLASSES = {0: "EM", 1: "hadronic"}      # stored in the "pdg" field of the pipeline files


def read_primaries(source, limit=None):
    """Energy, direction and class of every shower. The file holds all electron rows, then muons, then photons."""
    data = showerdata.load_inc_particles(source)
    n_source = len(data.energies) // len(SPECIES)
    n = min(n_source, limit or n_source)
    rows = np.concatenate([s * n_source + np.arange(n) for s in range(len(SPECIES))])
    for values in (data.energies, data.directions, data.pdg):
        blocks = values.reshape(len(SPECIES), n_source, -1)
        if not np.allclose(blocks, blocks[0]):
            raise ValueError("the three species in the source file do not belong to the same showers")

    direction = data.directions[:n].astype(float)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return {
        "rows": rows,
        "energy": data.energies[:n].ravel().astype(float),
        "zenith": np.degrees(np.arccos(direction[:, 2])),
        "azimuth": np.degrees(np.arctan2(direction[:, 1], direction[:, 0])),
        "class": [CLASSES[int(c)] for c in data.pdg[:n].ravel()],
    }


def draw_one(primary):
    """Cells of one shower as a list with one array per species."""
    energy, zenith, azimuth, shower_class, seed = primary
    shower = generate_shower(energy, zenith, azimuth, shower_class, seed, limit_zenith=True)
    return [shower[species]["cells"].astype(np.float32) for species in SPECIES]


def draw(args):
    """Generate the showers of one Slurm task and save them as one part."""
    p = read_primaries(args.source, args.limit)
    mine = np.array_split(np.arange(len(p["energy"])), args.tasks)[args.task]
    # The seed depends only on the shower, not on the number of tasks.
    primaries = [(p["energy"][i], p["zenith"][i], p["azimuth"][i], p["class"][i], (args.seed, i)) for i in mine]
    with Pool(args.workers) as pool:
        showers = pool.map(draw_one, primaries, chunksize=1)

    part = {}
    for species, cells in zip(SPECIES, zip(*showers)):
        part[f"{species}.cells"] = np.concatenate(cells)
        part[f"{species}.counts"] = [len(c) for c in cells]
    path = part_path(args.out, args.task)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".tmp.npz"), first=mine[0], **part)
    path.with_suffix(".tmp.npz").rename(path)      # a part with its final name is always complete
    print(f"task {args.task}: {len(mine)} showers written to {path}")


def merge(args):
    """Join all parts into one file and check it against the source."""
    p = read_primaries(args.source, args.limit)
    n = len(p["energy"])
    parts = [np.load(part_path(args.out, task)) for task in range(args.tasks)]
    if sum(len(part["electron.counts"]) for part in parts) != n:
        raise ValueError(f"the parts do not contain {n} showers, use the same --tasks and --limit as for draw")

    source = showerdata.load_inc_particles(args.source)
    with h5py.File(args.source, "r") as file:
        shower_ids = file["shower_ids"][:]
    most_cells = max(part[f"{species}.counts"].max() for part in parts for species in SPECIES)
    n_cells = max(showerdata.get_file_shape(args.source)[1], most_cells)
    showerdata.create_empty_file(args.out, shape=(len(p["rows"]), n_cells, 5), overwrite=False)
    for s, species in enumerate(SPECIES):
        for part in parts:
            counts = part[f"{species}.counts"]
            points = np.zeros((len(counts), n_cells, 5), np.float32)
            points[np.arange(n_cells) < counts[:, None]] = part[f"{species}.cells"]
            start = s * n + int(part["first"])
            rows = p["rows"][start:start + len(counts)]
            batch = showerdata.Showers(points=points, energies=source.energies[rows], pdg=source.pdg[rows],
                                       directions=source.directions[rows], shower_ids=shower_ids[rows])
            showerdata.save_batch(batch, args.out, start=start)

    # The positions and species of the rows are stored in separate files.
    for name in ("_positions", "_species"):
        values = torch.load(beside(args.source, name + ".pt"))
        torch.save(values[torch.as_tensor(p["rows"])], beside(args.out, name + ".pt"))
    np.save(beside(args.out, "_zenith_limited.npy"), (p["zenith"] < 60) | (p["zenith"] > 100))

    new = showerdata.load_inc_particles(args.out)
    for name in ("energies", "directions", "pdg"):
        if not np.array_equal(getattr(new, name), getattr(source, name)[p["rows"]]):
            raise ValueError(f"{name} differ between the new file and the source")
    print(f"{n} showers written to {args.out}")


def beside(path, ending):
    """Path next to a shower file: name.pt -> name<ending>."""
    return Path(path).with_name(Path(path).stem + ending)


def part_path(out, task):
    return beside(out, "_parts") / f"{task:04d}.npz"


def main():
    parser = argparse.ArgumentParser(description="Generate a shower file for the detector pipeline.")
    parser.add_argument("step", choices=("draw", "merge"))
    parser.add_argument("--source", required=True, help="existing pipeline shower file (.pt)")
    parser.add_argument("--out", required=True, help="new shower file (.pt)")
    parser.add_argument("--tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)),
                        help="number of draw tasks, the same for both steps")
    parser.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    parser.add_argument("--limit", type=int, help="only the first showers, for a test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    {"draw": draw, "merge": merge}[args.step](args)


if __name__ == "__main__":
    main()
