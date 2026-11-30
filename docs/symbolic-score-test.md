# Paper-2 layouts on symbolic showers (test, 29 Nov)

Not in the paper or the status md. Jay's symbolic model (`symbolic/`, frozen folder
`jagarwal/v6_runs/symbolic_model`) drawn with `symbolic/corpus.py` at the first 5,000 events of run 20's held-out
flow-matching corpus (same primaries, positions and species as the flow-matching scoring; 9 of 15,000 species rows
empty, 2 in 20 zeniths clamped in the smoke test). Scored with `score_all.py HELDOUT_PATH=...` (DeepSets: the run's
flow-matching recon) and LlhamaFit v1 / v3 on the dumped hits (`ana_fit_hits.py`). CORSIKA 8 columns are the
CORSIKA 8 test showers (a different shower set) with the C8 fine-tuned DeepSets. Tables: `scripts/paper2/sym_compare.py`;
files in `tmp_rings/symscore/`. Cost: draws 10 x 15 min (serial_requeue), scoring 1.5 h (gpu_test), fits 8 min (test).

## Findings

- **Triggering**: symbolic showers trigger like CORSIKA 8, not like flow matching (grid 65 % vs 50 % / 91 %; disk
  100 m 13 % vs 12 % / 43 %), though they sit at the flow-matching primaries.
- **Analytical fit**: on symbolic showers LlhamaFit v1 behaves like on CORSIKA 8, slightly better (grid within 1° 56 %
  vs 51 %; disk 100 m 91 % vs 86 %), and its layout ranking agrees with CORSIKA 8 (rank correlation 0.96 within 1°,
  0.95 within 5°). On flow matching it is far worse (grid 21 %). So the flow-matching showers, not CORSIKA 8, are the
  outlier for the analytical fit.
- **DeepSets** (flow-matching recon, not retrained): on symbolic showers it is close to flow matching on grids (grid
  39 % vs 37 %) and better on disks (disk 400 m 43 % vs 28 %); its ranking agrees with CORSIKA 8 at 0.73 and with flow
  matching at 0.55.
- **Caveats**: one draw per primary; the symbolic model's hadronic showers light about 20 % too many detectors (Jay's
  check), and it was fitted on energy cells; CORSIKA 8 uses other showers and another DeepSets.


### DS: within 1 deg [%] / within 5 deg [%] / median [deg], triggered showers

| Layout | flow matching | CORSIKA 8 | symbolic |
|---|---|---|---|
| grid | 37 / 97 / 1.26 | 33 / 94 / 1.38 | 39 / 98 / 1.22 |
| ugrid | 38 / 98 / 1.25 | 35 / 95 / 1.34 | 38 / 98 / 1.26 |
| disk_r100 | 13 / 85 / 2.47 | 15 / 86 / 2.16 | 30 / 98 / 1.55 |
| disk_r150 | 16 / 87 / 2.23 | 21 / 90 / 1.86 | 30 / 98 / 1.48 |
| disk_r200 | 17 / 89 / 2.06 | 22 / 91 / 1.71 | 32 / 98 / 1.41 |
| disk_r300 | 23 / 93 / 1.77 | 31 / 94 / 1.47 | 38 / 98 / 1.28 |
| disk_r400 | 28 / 95 / 1.56 | 36 / 95 / 1.35 | 43 / 98 / 1.14 |
| tri33_r25 | 34 / 96 / 1.37 | 32 / 94 / 1.48 | 36 / 97 / 1.37 |
| tri33disk_R150_r25 | 17 / 88 / 2.14 | 23 / 89 / 1.88 | 30 / 98 / 1.44 |
| SGD Orig. centre | 38 / 98 / 1.25 | 34 / 95 / 1.40 | 40 / 98 / 1.19 |
| SGD Orig. ugrid | 39 / 97 / 1.24 | 33 / 95 / 1.37 | 38 / 98 / 1.26 |
| Adam Trig5 P centre | 38 / 98 / 1.24 | 32 / 94 / 1.45 | 36 / 98 / 1.27 |
| Adam Trig5 P grid | 38 / 98 / 1.25 | 34 / 95 / 1.37 | 35 / 98 / 1.32 |
| Adam Trig5 step centre | 37 / 98 / 1.26 | 35 / 94 / 1.41 | 37 / 98 / 1.28 |
| Adam Trig5 step grid | 37 / 97 / 1.29 | 32 / 94 / 1.41 | 36 / 98 / 1.29 |

### v1: within 1 deg [%] / within 5 deg [%] / median [deg], triggered showers

| Layout | flow matching | CORSIKA 8 | symbolic |
|---|---|---|---|
| grid | 21 / 65 / 2.96 | 51 / 88 / 0.96 | 56 / 94 / 0.86 |
| ugrid | 20 / 65 / 2.99 | 48 / 85 / 1.04 | 53 / 90 / 0.93 |
| disk_r100 | 35 / 64 / 2.56 | 86 / 95 / 0.18 | 91 / 100 / 0.19 |
| disk_r150 | 30 / 63 / 2.96 | 81 / 94 / 0.24 | 87 / 99 / 0.23 |
| disk_r200 | 27 / 61 / 3.22 | 82 / 94 / 0.28 | 87 / 99 / 0.23 |
| disk_r300 | 24 / 62 / 3.28 | 80 / 94 / 0.35 | 87 / 98 / 0.25 |
| disk_r400 | 23 / 63 / 3.06 | 74 / 93 / 0.52 | 82 / 97 / 0.33 |
| tri33_r25 | 17 / 63 / 3.29 | 54 / 92 / 0.93 | 57 / 97 / 0.90 |
| tri33disk_R150_r25 | 29 / 62 / 3.05 | 79 / 95 / 0.28 | 86 / 97 / 0.24 |
| SGD Orig. centre | 19 / 66 / 3.06 | 49 / 89 / 1.04 | 54 / 95 / 0.92 |
| SGD Orig. ugrid | 20 / 65 / 3.00 | 50 / 89 / 0.99 | 55 / 95 / 0.92 |
| Adam Trig5 P centre | 21 / 65 / 2.96 | 50 / 90 / 0.99 | 53 / 96 / 0.92 |
| Adam Trig5 P grid | 20 / 66 / 3.01 | 51 / 90 / 0.97 | 53 / 96 / 0.93 |
| Adam Trig5 step centre | 21 / 66 / 2.87 | 52 / 91 / 0.94 | 55 / 95 / 0.91 |
| Adam Trig5 step grid | 21 / 65 / 3.00 | 55 / 92 / 0.89 | 56 / 96 / 0.88 |

### v3: within 1 deg [%] / within 5 deg [%] / median [deg], triggered showers

| Layout | flow matching | CORSIKA 8 | symbolic |
|---|---|---|---|
| grid | 18 / 61 / 3.54 | 39 / 82 / 1.36 | 50 / 93 / 0.99 |
| ugrid | 18 / 61 / 3.51 | 39 / 82 / 1.43 | 49 / 88 / 1.03 |
| disk_r100 | 17 / 60 / 3.51 | 57 / 88 / 0.67 | 66 / 94 / 0.46 |
| disk_r150 | 17 / 60 / 3.51 | 51 / 87 / 0.92 | 64 / 94 / 0.51 |
| disk_r200 | 18 / 60 / 3.64 | 53 / 87 / 0.83 | 69 / 94 / 0.42 |
| disk_r300 | 20 / 62 / 3.42 | 59 / 89 / 0.66 | 71 / 94 / 0.38 |
| disk_r400 | 20 / 63 / 3.27 | 55 / 89 / 0.81 | 71 / 95 / 0.41 |
| tri33_r25 | 15 / 59 / 3.78 | 36 / 85 / 1.41 | 45 / 92 / 1.09 |
| tri33disk_R150_r25 | 17 / 60 / 3.63 | 53 / 88 / 0.77 | 64 / 91 / 0.39 |
| SGD Orig. centre | 19 / 62 / 3.32 | 39 / 83 / 1.48 | 46 / 91 / 1.09 |
| SGD Orig. ugrid | 18 / 61 / 3.44 | 38 / 85 / 1.42 | 49 / 92 / 1.03 |
| Adam Trig5 P centre | 18 / 61 / 3.41 | 41 / 86 / 1.35 | 49 / 93 / 1.02 |
| Adam Trig5 P grid | 18 / 61 / 3.60 | 42 / 84 / 1.29 | 48 / 93 / 1.04 |
| Adam Trig5 step centre | 18 / 62 / 3.37 | 41 / 86 / 1.32 | 50 / 92 / 1.01 |
| Adam Trig5 step grid | 19 / 61 / 3.48 | 41 / 86 / 1.27 | 49 / 94 / 1.02 |

### Rank correlation of the 15 layouts, symbolic vs flow matching / CORSIKA 8

| Recon | metric | Sym vs FM | Sym vs C8 | FM vs C8 |
|---|---|---|---|---|
| DS | w1° | 0.55 | 0.73 | 0.70 |
| DS | w5° | 0.53 | 0.73 | 0.63 |
| v1 | w1° | 0.75 | 0.96 | 0.81 |
| v1 | w5° | -0.72 | 0.95 | -0.70 |
| v3 | w1° | 0.24 | 0.82 | 0.32 |
| v3 | w5° | 0.25 | 0.64 | -0.02 |

### Trigger share (>= 3 detectors with mu >= 1) [%]

| Layout | flow matching | CORSIKA 8 | symbolic |
|---|---|---|---|
| grid | 91 | 50 | 65 |
| ugrid | 91 | 49 | 64 |
| disk_r100 | 43 | 12 | 13 |
| disk_r150 | 50 | 18 | 19 |
| disk_r200 | 57 | 24 | 25 |
| disk_r300 | 69 | 34 | 39 |
| disk_r400 | 76 | 42 | 50 |
| tri33_r25 | 91 | 53 | 66 |
| tri33disk_R150_r25 | 51 | 19 | 19 |
| SGD Orig. centre | 91 | 51 | 64 |
| SGD Orig. ugrid | 91 | 49 | 64 |
| Adam Trig5 P centre | 92 | 50 | 67 |
| Adam Trig5 P grid | 92 | 51 | 67 |
| Adam Trig5 step centre | 92 | 53 | 70 |
| Adam Trig5 step grid | 92 | 52 | 69 |

## Run 21: Adam Trig. 5° P optimized on symbolic showers (30 Nov, stopped at step 375)

Run 20 (Malata) with the Step-0 corpus redrawn by the symbolic model at the same 464,024 primaries
(`detector_optimization_v6/21_malata_symbolic`; inputs, DeepSets recon and `ugrid.pt` are links to run 20). Chain:
`slurm/run21sym_submit.sh` (guard `slurm/run21sym_guard.sh`), paper settings of the r20 Trig. 5° P block.

- **Corpus**: 400 draw tasks on serial_requeue (8 CPUs). 65 tasks timed out at 1 h / 55 GB (slowest completed
  59:42, peak 52 GB) and were rerun with 3 h / 64 GB. Merge 23 min, row checks against run 20 passed; 225 GB.
- **Kernel widths**: 3 species, done (longest 4.5 h).
- **Optimization**: grid and centre, steps 0-325 on gpu_requeue (preempted), resumed from the step-325 checkpoint on
  gpu_test (A100 3g.20gb, 64 GB) to step 375, then stopped. On the small GPU the scoring chunk fell to 104; about
  48 steps per 50 min. Non-finite gradients from step 1 (nan-guard skips: 183 grid / 171 centre before the
  preemption, ~25 each after), not caused by the GPU change; not checked against run 20 (logs gone).
- **Utility on the optimizer's scoring set** (run 21, not comparable in value to run 20):

| Start | run 21 start → step 375 | run 20 (FM) start → final |
|---|---|---|
| grid | 21.50 → 23.12 | 26.82 → 27.05 |
| centre | 3.72 → 23.06 | 10.19 → 27.05 |

- **Layouts**: both spread over the whole slope (no ring); start vs step 375 in
  `tmp_rings/symscore/layouts/run21_start_vs_now.png` (`plot.py` there).
- **Scores on the 5k symbolic held-out showers** (DeepSets of run 20, triggered showers; files
  `tmp_rings/symscore/r21/`):

| Layout | within 1° | within 5° | Trig. 5° P | Trig. 1° P | trig1_l0p1 |
|---|---|---|---|---|---|
| run 21 Adam from grid (step 375) | 37 % | 98 % | 0.802 | 0.451 | 0.362 |
| run 21 Adam from centre (step 375) | 38 % | 98 % | 0.799 | 0.450 | 0.362 |
| run 20 Adam Trig5 P grid (FM) | 35 % | 98 % | 0.757 | 0.420 | 0.335 |
| run 20 Adam Trig5 P centre (FM) | 36 % | 98 % | 0.757 | 0.423 | 0.340 |
| grid | 39 % | 98 % | 0.744 | 0.427 | 0.346 |
| ugrid | 38 % | 98 % | 0.740 | 0.421 | 0.340 |
| disk_r400 | 43 % | 98 % | 0.535 | 0.316 | 0.259 |

trig1_l0p1: Trig. 1° P with width 0.25, Q_ref 5, λ 0.1 (per triggered shower 0.5° 0.89, 1° 0.53, 2° 0.10, 5° 0.05);
`score_r21_utils.json` (gpu_test). The run-21 layouts lead on every trigger utility, also on this 1°-focused one.

Optimizing on symbolic showers raises the Trig. 5° P utility on symbolic showers by 0.045 over the flow-matching
optimized layouts, mostly through triggering; within 1° is not better (disk 400 m leads within 1° but triggers least).
