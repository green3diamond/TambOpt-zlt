# Parametric air-shower model

Generates the air shower of a tau decay in a few seconds, with formulas fitted to CORSIKA 8.
For a given energy, direction and shower class it returns the energy and arrival time of electrons, muons and
photons in 10 m ground cells, on 24 planes along the shower axis.

## Use

Needs Python 3 with NumPy and SciPy. Run from the folder that contains `symbolic_new/`.

```bash
python -m symbolic_new.generate --class EM --energy 1e6 --zenith 80 --azimuth 30 --seed 1 --out shower.npz
```

```python
from symbolic_new.generate import generate_shower, load_parameters

parameters = load_parameters()
shower = generate_shower(energy=1e6, zenith=80, azimuth=30, shower_class="EM", seed=1, parameters=parameters)
shower["electron"]["plane_energy"]     # GeV on each of the 24 planes
shower["electron"]["cells"]            # one row per ground cell
```

| Input | Range |
|---|---|
| energy of the primary | 1e5 to 1e7 GeV |
| zenith, direction of travel from up | 60 to 100 degrees (above 90 is downwards) |
| azimuth, direction of travel from East to North | any, in degrees |
| shower class | `EM` (electron or neutral pion) or `hadronic` (charged pion) |

The same seed always gives the same shower. Use different seeds for the variation between showers.

| Column of `cells` | Content |
|---|---|
| 0, 1 | East and North of the cell centre in m, from the start of the shower |
| 2 | plane, 0 to 23, at 500 m, 1000 m, ... along the axis |
| 3 | energy in GeV |
| 4 | arrival time of the first particle in s, from the start of the shower |

In the `.npz` file the arrays are called `electron.plane_energy`, `electron.cells` and so on.

## Showers for the detector pipeline

`shower_set.py` takes an existing pipeline shower file and generates every shower in it again, for the same energy,
direction and class. The new file has the same format and order. This step also needs h5py, PyTorch and showerdata.

```bash
sbatch --array=0-399 -c 8 --mem=55g -t 1:00:00 \
    --wrap "python -m symbolic_new.shower_set draw --source old.pt --out new.pt"
python -m symbolic_new.shower_set merge --source old.pt --out new.pt --tasks 400      # after all tasks, in a job
```

- Add `--limit 100` to both steps for a test with the first 100 showers.
- Showers with a zenith angle outside 60 to 100 degrees are generated for the nearest angle in the range and placed
  along their true direction. They are marked in `new_zenith_limited.npy`.
- The parts in `new_parts/` can be deleted after the merge.

## Files

The steps of the model are listed in the order in which they run.

| File | Content |
|---|---|
| `generate.py` | runs the steps below for one shower |
| `geometry.py` | planes, rings around the axis, atmosphere |
| `profile.py` | smooth energy profile of each species along the axis |
| `fluctuations.py` | random deviations of the planes from the smooth profile |
| `lateral.py` | energy in each ring around the axis |
| `particles.py` | number, energy, position and arrival time of the particles |
| `cells.py` | sum of the particles in ground cells |
| `shower_set.py` | shower file for the detector pipeline |
| `parameters.json` | all fitted numbers, by shower class, step and species |
| `test_model.py` | checks of the steps and of a full shower, run with `python -m symbolic_new.test_model` |

In `parameters.json`, coefficients that several species or classes share are written out for each of them, and
unused coefficients are 0. The letters in `pairs` stand for electrons (e), muons (m) and photons (p).
