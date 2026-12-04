# Reconstruction decision and run 22 (2 Dec)

Decision: continue with reconstruction **B**. Next: optimize the layout with B on symbolic showers (run 22). Details
of all tests are in `docs/09_recon-variant-tests.md`. Branch `run22-recon-b`; files in `tmp_rings/symscore/sig/RV`,
`RVS` and `tmp_rings/run22` on lab storage.

## Reconstruction B

- **Seed**: plane fit through the hits (detectors with at least 1 expected particle and a time), one closed-form
  linear solve per shower. Showers with fewer than 3 hits fall back to the fit through all timed detectors; they are
  untriggered and do not count in any score.
- **Network**: DeepSets, 435,588 weights. Output = seed direction + 0.1 × learned correction; log energy as before.
- **Inputs per detector**: the 9 existing ones, both plane-fit directions, time residuals to the fitted planes,
  distance from the count-weighted centre, relative height, hit flag, log(1 + expected count).
- **Training**: angle loss 1 - d / sqrt(angle² + d²), d = 0.5°, plus 0.1 × squared error; 228,000 cached rows
  (28,500 CORSIKA 8 showers × 8 random layouts), nearest-point inputs, 30 passes. Model
  `RV/t5_hits_counts/model.pt`; code `scripts/paper2/rv_plane_seed.py`, variant `seed_hits` with `counts=1`.

## Why B

Validation rows (CORSIKA 8, 8 random layouts, 2,357 triggered showers), share of triggered showers:

| Reconstruction | Median [°] | ≤ 0.25° [%] | ≤ 0.5° [%] | ≤ 1° [%] |
|---|---|---|---|---|
| old DeepSets, continued | 2.17 | 1.5 | 4.9 | 15.7 |
| LlhamaFit v1 | 1.71 | 6.6 | 17.5 | 35.4 |
| network with the old seed | 1.49 | 11.9 | 21.3 | 37.6 |
| plane fit through the hits alone | 1.03 | 25.2 | 35.3 | 49.5 |
| A: hits seed + correction | 0.86 | 25.1 | 37.0 | 53.8 |
| **B: A + hit flag and counts** | 0.86 | 26.1 | 38.0 | 53.4 |
| C: B trained on triggered rows only | 0.80 | 25.9 | 38.8 | 55.6 |
| LlhamaFit plane stage alone | 0.78 | 28.9 | 41.6 | 55.0 |

The 15 fixed layouts, share of all showers within 0.5° [%] (nearest-point inputs):

| Layout | CORSIKA 8: v1 | plane fit | B | Symbolic: v1 | plane fit | B |
|---|---|---|---|---|---|---|
| grid | 5.6 | 7.5 | 8.5 | 11.6 | 10.2 | 11.0 |
| disk 400 m | 7.9 | 8.0 | 9.5 | 14.4 | 12.8 | 13.9 |
| disk 300 m | 7.4 | 7.4 | 8.8 | 13.4 | 11.0 | 13.0 |
| disk 100 m | 3.9 | 3.8 | 4.4 | 5.5 | 5.2 | 5.5 |
| triplets r 25 m | 4.6 | 7.8 | 9.1 | 8.8 | 9.9 | 11.0 |
| run 21 (grid start) | 5.5 | 8.8 | 10.5 | 12.1 | 12.0 | 13.0 |
| run 20 (grid start) | 5.0 | 8.8 | 10.1 | 11.6 | 10.0 | 11.2 |

- On CORSIKA 8, B is the best reconstruction on every layout except the centre blob.
- On symbolic showers B is level with or above the plane fit and close to LlhamaFit v1. B was trained on CORSIKA 8
  only.
- B is the most even of A, B and C across both shower sets; C is better on CORSIKA 8 at 1° and worse on symbolic
  showers.

## Not taken

| Option | Result | Reason |
|---|---|---|
| Old DeepSets, fine-tuned on nearest-point inputs | 1.0 % within 0.5° on the grid | far below every fit |
| Angle loss alone | +3.5 points within 0.5° on validation | kept, as part of B |
| Detector height as an extra input | +0.7 ± 0.5 points | no clear gain |
| Small networks (width 64, 32), Adam or Gauss-Newton | about half the control | too weak without a seed; Gauss-Newton equals Adam |
| Seed through all timed detectors | 21.3 % within 0.5° on validation | hits-only seed is far better |
| C (trained on triggered rows only) | level with B on CORSIKA 8, below on symbolic | B transfers better |
| LlhamaFit v3 | below v1 on every layout | not pursued |

## Open

- LlhamaFit's plane stage alone (two plane fits on the unit sphere, no delay term) is better than B on the validation
  rows and has not been scored on the 15 fixed layouts. It is iterative, so not a drop-in for the optimizer.
- B has not been trained on symbolic showers.
- All of this is on nearest-point inputs without time scatter.

## Run 22: optimization with B

| Setting | Value |
|---|---|
| Showers | symbolic corpus of run 21 (`21_malata_symbolic`, 464,024 primaries), Malata |
| Starts | grid, centre |
| Kernel | nearest point per species, energy weight 1, that point's lag, no noise (as B was trained); soft edge of ±5 m at the point's width (`TAMBOPT_KERNEL_NEAREST_SOFT=5`), see below |
| Reconstruction | B, frozen (`scripts/paper2/variant_recon.py`, `--recon-type variant`) |
| Utility | (at least 3 detectors with 1 or more expected particles) × angle reward centred on 0.25° (width 0.1°, no tail); first choice was the Poisson trigger probability × reward at 1°, replaced, see "Utility" below |
| Optimizer | Adam, lr 10, 5,120 showers per step, per-shower gradient clipping at the 75th percentile of the active showers, plateau schedule and 10,240 scoring showers as run 21, 400 steps for now |

Known risk: with this kernel a detector's energy is a step function of its position, so the trigger term may give
little gradient. A gradient check runs before the long runs.

## Gradient check

`scripts/paper2/grad_check_variant.py`: gradient of the utility with respect to the 200 detector coordinates, on two
disjoint batches of 5,120 symbolic showers (the size of one optimizer step), for the trigger term alone and the angle
term alone. Reference: run 21's setup (smooth kernel, old DeepSets) with the same Trig. 1° utility. Results in
`tmp_rings/run22/gradcheck_{B,Bsoft,ref}.json`.

| | B, hard edge | B, soft edge ±5 m | Reference |
|---|---|---|---|
| **Grid start** | | | |
| Utility | 7.65 | 7.70 | 8.40 |
| Showers with at least 3 hits [%] | 35.5 | 35.6 | 64.0 |
| Median error of those [°] | 0.92 | 0.92 | 1.50 |
| Trigger term gradient | 0.0006 | 0.0081 | 0.0073 |
| Angle term gradient | 19.2 | 15.1 | 0.012 |
| Full gradient, batch 1 / batch 2 | 14.7 / 10.7 | 15.1 / 81.3 | 0.0098 / 0.0108 |
| Cosine between the batches | 0.28 | 0.29 | 0.06 |
| **Centre start** | | | |
| Utility | 2.67 | 2.69 | 0.87 |
| Showers with at least 3 hits [%] | 9.6 | 9.5 | 8.4 |
| Median error of those [°] | 0.84 | 0.86 | 2.41 |
| Trigger term gradient | 0.00008 | 0.0036 | 0.0035 |
| Angle term gradient | 0.15 | 0.16 | 0.023 |
| Full gradient, batch 1 / batch 2 | 0.018 / 5.3 | 0.021 / 5.3 | 0.0080 / 0.0077 |
| Cosine between the batches | 0.09 | 0.06 | 0.12 |

- **Hard edge**: the trigger term has no usable gradient (10 to 40 times below the reference). With the kernel as
  trained, a detector reads the nearest point's full energy inside the point's width and nothing outside.
- **Soft edge** (`TAMBOPT_KERNEL_NEAREST_SOFT=5`): the cut becomes a smooth step of ±5 m with compact support. The
  trigger gradient then equals the reference for both starts; utility, trigger share and angles are unchanged.
- **Angle term**: 40 to 2,000 times larger than the trigger term, and its size changes by up to a factor of 250
  between two batches (centre start). In the reference the two batches agree in size within 10 %.
- **Centre start does not pass**: the two batches agree on the sign of a coordinate in 50 % of cases.
- The reference's own cosine between batches is 0.06 to 0.12, so a threshold of 0.2 is stricter than what runs 20 and
  21 worked with.

No long run was started.

## Remedies for the angle-term gradient

Per-shower gradients (`scripts/paper2/grad_per_shower.py`, analysis `grad_per_shower_ana.py`): one backward pass per
shower, with the chosen 0.25° utility and the soft edge, grid start, two batches of 5,120 symbolic showers, each also
with the seed detached. The batch gradient is the mean of the per-shower gradients, so every remedy below is evaluated
exactly from the stored arrays (`tmp_rings/run22/ps025_grid_{A,B}.npz`).

Findings, grid start:
- The 10 largest of 5,120 showers carry essentially 100 % of the batch gradient. Per-shower gradient norm: median
  2.5e-9, 90th percentile 0.4, 99th 5.5, maximum 12,300.
- 61.5 % of showers have no gradient: the reward at 0.25° has no tail.
- Unmodified, the two batches do not agree (cosine 0.00) and differ in size by a factor of 3.4.
- The outliers have several causes (41 % of the top 1 % have a seed completed close to grazing, 18 % nearly coplanar
  hits, 12 % three-hit showers), so no single rule on the seed's fit removes them.

Variants (clip p q: each shower's gradient clipped to the q-th percentile of the per-shower norms; clip cp q: the same
per sub-batch of 8 showers; cut: no gradient through the seed for showers matching the rule):

| Variant | \|g\| A | \|g\| B | cos(A, B) | same sign [%] | per-detector cos | showers changed [%] | cos to trigger-only | \|trigger-only\| / \|g\| |
|---|---|---|---|---|---|---|---|---|
| base | 2.4 | 8.22 | -0.00 | 50 | -0.02 | 0.0 | 0.02 | 0.0034 |
| clip p 80 | 0.000104 | 0.00016 | 0.54 | 62 | 0.50 | 20.0 | 0.11 | 79 |
| clip p 90 | 0.00248 | 0.00245 | 0.42 | 61 | 0.43 | 10.0 | 0.10 | 3.3 |
| clip p 95 | 0.00497 | 0.00488 | 0.33 | 56 | 0.27 | 5.0 | 0.09 | 1.7 |
| clip p 99 | 0.0118 | 0.0104 | 0.08 | 48 | -0.08 | 1.0 | 0.11 | 0.7 |
| clip cp 80 | 0.00668 | 0.00604 | 0.17 | 55 | 0.30 | 20.0 | 0.07 | 1.2 |
| clip cp 95 | 0.0134 | 0.0116 | 0.02 | 49 | 0.07 | 5.0 | 0.12 | 0.62 |
| cut disc<0.05 + clip p 95 | 0.00374 | 0.00378 | 0.41 | 54 | 0.22 | 22.5 | 0.11 | 2.2 |
| cut disc<0.05 + clip p 99 | 0.00891 | 0.00878 | 0.11 | 52 | 0.08 | 22.5 | 0.10 | 0.93 |
| cut disc<0.2 + clip p 99 | 0.00386 | 0.00438 | 0.05 | 54 | 0.18 | 59.6 | 0.17 | 2.1 |
| cut all | 0.00537 | 0.00438 | 0.02 | 44 | -0.07 | 100.0 | 0.41 | 1.5 |
| cut disc<0.05 | 2.4 | 8.22 | -0.00 | 52 | 0.12 | 22.5 | 0.02 | 0.0034 |
| cut disc<0.2 | 0.0113 | 0.0129 | 0.64 | 55 | 0.18 | 59.6 | 0.24 | 0.73 |
| cut cond<1e-4 | 0.0204 | 0.0156 | -0.41 | 53 | 0.17 | 20.3 | 0.14 | 0.41 |
| cut mid<1e-2 | 0.03 | 0.016 | -0.44 | 50 | -0.01 | 9.2 | 0.10 | 0.28 |
| cut nuse<=3 | 0.0212 | 8.22 | 0.01 | 50 | -0.14 | 11.6 | 0.15 | 0.39 |
| cut disc<0.05 + clip s 10 | 9.28e-09 | 1.23e-08 | 0.82 | 64 | 0.59 | 39.0 | 0.15 | 8.9e+05 |
| cut cond<1e-4 + clip s 10 | 9.57e-09 | 1.27e-08 | 0.87 | 62 | 0.51 | 39.0 | 0.17 | 8.6e+05 |
| cut all + clip s 10 | 7.3e-10 | 8.31e-10 | 0.15 | 52 | 0.14 | 100.0 | 0.30 | 1.1e+07 |

- **Remedy 1 (no gradient through unstable fits)** does not work with a narrow rule; only cutting the seed gradient
  for the 60 % of showers with disc < 0.2 gives agreement between the batches.
- **Remedy 2 as first proposed (clipping per sub-batch of 8)** does not work: one shower dominates its sub-batch.
- **Clipping per shower works**: at the 90th percentile the batches agree in size within 1 % and in direction with
  cosine 0.42, and the trigger-only gradient is 3.3 times the clipped gradient, so the trigger term carries weight.
- Centre start (analysed 3 Dec, after the runs were submitted; 9.5 % of showers triggered, 10.7 % with a gradient
  above 1e-6): unclipped the two batches disagree (cosine 0.01); clipped at the 95th percentile of all showers the
  cosine is 0.65, at the 99th 0.23. The run's setting (75 % of the active showers) is about the 97th percentile of
  all showers there, so between the two.

**Decision (user, 2 Dec): optimize with per-shower clipping.** Implemented in `scripts/04_optimize_lbfgs_kernel.py`
(`--clip-shower-pct`, `pool_utility_clipped`): one pass without gradients for the per-shower utilities, then one
backward pass per active shower (utility above 1e-6), each shower's gradient clipped to a percentile of the active
showers' norms. The percentile is taken over the active showers so that it also works where few showers trigger: 75 %
of the active showers corresponds to the 90th percentile of all showers on the grid (38.5 % active). A two-step smoke
run (256 showers) clipped 9 % of the showers and ran at 8-9 s per step, about 3 minutes per step at 5,120 showers.

## Run 22 as submitted

`slurm/run22_submit.sh opt 400` (2 Dec, 16:15): grid and centre start, 400 steps, gpu_requeue, chains of 3 jobs of
10 h (jobs 65647382-65647391), settings of the table in "Run 22: optimization with B" plus `--clip-shower-pct 75`,
plateau schedule and 10,240 scoring showers as run 21, checkpoint every 10 steps. Output folders
`21_malata_symbolic/test_v6_run_04_optimize_lbfgs_kernel_run22_reconB_hit3_th0p25_nearsoft5_clip75_lr10_{grid,center}_b5120`.
In the smoke run (256 showers, lr 10) the scoring-set utility fell from 2.20 to 1.46 in two steps; with 256 showers
this is not conclusive, the first scoring points of the real runs (every 25 steps) will show.

## Run 22 result: stopped at step 275 (3 Dec)

Both runs were stopped by the user at step 275 of 400 (about 80 s per step; each preempted once and resumed from its
checkpoint; no non-finite gradients; about 9 % of showers clipped per step). Utility on the 10,240 scoring showers:

| Step | Grid start | Centre start |
|---|---|---|
| 0 | 1.43 | 0.52 |
| 25 | 1.45 | 1.66 |
| 50 | 1.45 | **2.05** |
| 75 | **1.50** | 2.03 |
| 100 | 1.45 | 1.95 |
| 125 | 1.47 | 1.82 |
| 150 | 1.39 | 1.79 |
| 175 | 1.50 | 1.85 |
| 200 | 1.49 | 1.84 |
| 225 | 1.43 | 1.83 |
| 250 | 1.48 | 1.87 |
| 275 | 1.50 | 1.80 |

- **Grid start**: flat within the scatter between scoring points; the rows of the grid dissolve into an irregular
  spread over the same area. Step size halved at steps 175 and 275.
- **Centre start**: fast rise to 2.05 at step 50, a compact cluster of rms radius 253 m, then a steady spread over
  the mountain and a fall to 1.80. Step size halved at steps 150 and 250.
- While the centre run spread, the trigger share rose (33 % at step 51, 36 % at step 200) and the share of triggered
  showers within 0.25 deg fell (21 % to 16.5 %; from the batch values of the log).
- The best layouts are in `opt_state.pt` (`best_x`, `best_y`) of the two output folders; the step-50 cluster also as
  `tmp_rings/run22/center_best50.pt`. Layout plot: `tmp_rings/run22/layouts_now.png` (`scripts/paper2/plot_run22_layouts.py`).

### Why the optimizer leaves the compact cluster

Per-shower gradients at the step-50 cluster, two batches of 5,120 showers (`grad_per_shower.py` with the layout
file as start, `tmp_rings/run22/ps025_best50_{A,B}.npz`; table by `scripts/paper2/grad_outward.py`). Expansion
cosine: +1 = pure scaling up of the layout about its centroid, -1 = pure contraction.

| Gradient | cos(A, B) | Expansion cosine A / B | Detectors stepping outwards [%] |
|---|---|---|---|
| Trigger only | -0.01 | +0.14 / -0.01 | 59 / 45 |
| Unclipped | 0.08 | +0.05 / +0.07 | 51 / 58 |
| Clipped at 50 % of active | 0.20 | +0.27 / +0.27 | 60 / 65 |
| Clipped at 75 % of active (the run) | 0.17 | +0.21 / +0.19 | 60 / 60 |
| Clipped at 90 % of active | 0.18 | +0.19 / +0.10 | 59 / 61 |
| Clipped at 99 % of active | 0.11 | +0.14 / +0.07 | 56 / 58 |

- The clipped gradient points outwards consistently in both batches, and the batches agree only at cosine 0.17, so
  most of each Adam step is noise.
- The outward component comes from the gradient through the plane-fit seed: the seed part alone has expansion cosine
  +0.23 / +0.22, the gradient with the seed detached +0.01 / +0.03. The trigger-only gradient is noise here.
- Along pure scaling the gradient predicts a gain of +1.1 to +1.5 utility per unit of scale.
- At this layout, of the triggered showers (31 %, median 7 hits): within 0.25 deg are 12 % of those with 3 hits,
  23 % with 4-5, 29 % with 6-10, 24 % with 11-20 and 14 % with more than 20.

### Scale scan of the step-50 cluster

`scripts/paper2/scale_scan.py` (job 65789615, `tmp_rings/run22/scan_best50.npz`): the cluster scaled about its
centroid, forward passes only, 10,240 scoring showers, run 22's kernel, reconstruction and utility.

| Scale | rms radius [m] | Utility | Triggered [%] | Within 0.25 deg, of triggered [%] | Hits per triggered shower (mean) |
|---|---|---|---|---|---|
| 0.8 | 202 | 2.000 | 29.1 | 23.1 | 14.6 |
| 0.9 | 227 | 2.035 | 30.8 | 21.5 | 13.5 |
| 0.95 | 240 | 2.038 | 30.9 | 21.6 | 13.2 |
| 0.98 | 248 | 2.074 | 30.7 | 23.0 | 13.1 |
| 0.99 | 250 | 2.043 | 31.0 | 21.8 | 12.9 |
| 0.995 | 251 | 2.053 | 31.1 | 22.4 | 12.9 |
| 0.999 | 252 | 2.033 | 31.1 | 21.2 | 12.8 |
| 1 | 253 | 2.049 | 31.0 | 21.7 | 12.9 |
| 1.001 | 253 | 2.028 | 31.1 | 21.8 | 12.8 |
| 1.005 | 254 | 1.988 | 31.0 | 20.7 | 12.9 |
| 1.01 | 255 | 2.001 | 31.2 | 21.4 | 12.7 |
| 1.02 | 258 | 2.069 | 31.4 | 21.3 | 12.6 |
| 1.05 | 265 | 1.964 | 31.4 | 20.5 | 12.4 |
| 1.1 | 277 | 1.877 | 31.9 | 19.5 | 12.1 |
| 1.2 | 298 | 1.928 | 32.3 | 19.1 | 11.6 |

At scales 1.1 and 1.2 some detectors left the mountain and were snapped back (moves up to 95 m and 131 m), so these
two rows are not pure scalings.

- **Sign opposite to the gradient**: the measured slope from the pairs +-5 % and +-10 % is -0.74 and -0.79 per unit
  of scale; backpropagation on the same showers (unclipped batch gradient) gives +0.50.
- **Mechanism**: enlarging raises the trigger share slightly and lowers the hits per shower and the share within
  0.25 deg.
- **Where the loss sits**: in showers whose hit set changed (scale 1.05: -0.082 of -0.085; scale 1.1: -0.163 of
  -0.171).
- **The utility is rough at the metre scale**: a 0.1 % change of scale (moves below 0.5 m) changes the hit set in
  10 % of the showers and the shower point read by some detector in 84 %; neighbouring scales differ by +-0.03 in
  utility, and slopes from steps below 5 % are not meaningful (-2.8, -6.4, -2.1, -0.1 for +-0.1, 0.5, 1, 2 %).
- **Not achieved**: backpropagation's own part could not be isolated, because almost no shower keeps identical
  signals between two scales (0.4 % of the showers with non-zero utility at +-0.1 %).

Reading: backpropagation sees the gain of a longer baseline at fixed hits and not the cost of a detector losing its
hit, which is a jump. The plan to limit the drift is in `docs/11_drift-limiter-plan.md`.

### Drift limiter: gate and 100-step tests (3 Dec, branch `run22`)

Two additions to stage 4 (`scripts/04_optimize_lbfgs_kernel.py`), both off by default:
- **Revert to best** (`--plateau-revert --revert-tol 0.1`): at a scoring point, if the scoring-set utility is below
  the best by more than the tolerance, the best layout is restored, Adam restarts and the step size is halved.
- **Hit-boundary term** (`--hit-boundary <b>`): for every detector whose hit status differs between the readings at
  its axis distance minus b and plus b, the reconstruction and the utility are evaluated twice on that shower with
  only this detector's signal swapped; the difference over 2b is the slope with respect to that detector's axis
  distance, carried to the position by backpropagation and added, unclipped, to the clipped gradient.
  G_hb = (30 / N) sum_s sum_i [u_s(rho_si + b) - u_s(rho_si - b)] / (2b) * d rho_si / d x_i.

**Gate at the step-50 cluster** (`grad_per_shower.py --boundary 10,20`, two batches of 5,120 showers,
`tmp_rings/run22/bnd_best50_{A,B}.npz`). Predicted slope of the utility along scale; measured: about -0.75.

| Gradient | Predicted dU/dscale, batch A / B | cos(A, B) |
|---|---|---|
| Backpropagation, clipped at 75 % | +1.36 / +1.13 | 0.17 |
| Boundary term alone, b = 10 m | -1.36 / -0.39 | 0.08 |
| Boundary term alone, b = 20 m | -1.10 / -1.38 | 0.19 |
| Clipped + boundary, b = 10 m | +0.00 / +0.73 | 0.10 |
| Clipped + boundary, b = 20 m | +0.26 / -0.25 | 0.14 |

- The boundary term has the sign of the measured slope and cancels backpropagation's outward push at b = 20 m.
- The gate as defined in doc 11 (sum within a factor 2 of -0.75) is not passed: the sum is about zero. The two
  batches still agree only at cosine 0.14.
- The gate was run at the step-50 cluster only, not at the spread layout or the grid.
- Cost: about 70 s per step of 5,120 showers on top of about 80 s.
- Smoke test (job 65807101, 256 showers, 3 steps, step size 200): two reverts, as intended.

**Test runs**: 100 steps, b = 20 m, revert tolerance 0.1, otherwise run 22's settings (`slurm/run22_submit.sh btest`,
outputs `21_malata_symbolic/test_v6_run_04_optimize_lbfgs_kernel_run22b_bnd20_revert_clip75_lr10_{best,grid,center}_b5120`).
Utility on the 10,240 scoring showers:

| Step | Step-50 cluster start | Grid start | Centre start |
|---|---|---|---|
| 0 | 2.05 | 1.43 | 0.52 |
| 10 | 2.21 | 1.71 | 0.64 |
| 20 | 2.22 | 1.76 | 0.76 |
| 30 | 2.28 | 1.76 | 1.17 |
| 40 | 2.18 | 1.86 | 1.67 |
| 50 | 2.13 (reverted) | 1.94 | 1.97 |
| 60 | 2.31 | 1.91 | 2.12 |
| 70 | 2.28 | **2.01** | 2.24 |
| 80 | 2.34 | 1.96 | 2.16 |
| 90 | 2.27 | 1.99 | **2.25** |
| 100 | **2.36** | 2.00 | 2.21 |

| Start | Best utility | Run 22 without the limiter | rms radius start / best [m] | Median nearest-neighbour distance start / best [m] | Mean move start to best [m] |
|---|---|---|---|---|---|
| Step-50 cluster | 2.36 | 2.05 (the start itself) | 253 / 282 | 44 / 37 | 92 |
| Grid | 2.01 | 1.50 | 513 / 495 | 67 / 47 | 141 |
| Centre | 2.25 | 2.05, then 1.80 | 23 / 255 | 3 / 40 | 240 |

- All three criteria of the plan are met: the cluster start holds and rises, the grid start rises, and the centre
  start reaches the cluster's level and has not fallen by step 100.
- One revert in the three runs (cluster start, step 50: 2.13 against a best of 2.28; step size 10 -> 5). The grid
  and centre runs kept step size 10.
- The centre run ends at an rms radius of 255 to 261 m, the size at which run 22 peaked; run 22 only began to
  spread after step 50, so 100 steps do not yet show whether the limiter holds this size.
- The cluster start grew from 253 to 282 m while gaining utility, so the gain is not a pure scaling (a pure scaling
  to 277 m lost 0.17 in the scan).
- Not separated: which part of the gain comes from the boundary term and which from the revert; there is no run
  with only one of the two. One run per start, and neighbouring scoring points scatter by about 0.05 to 0.1.
- Statistics of the layouts: `tmp_rings/run22/b_final_stats.py`; plot of the cluster start against its step-10
  layout: `tmp_rings/run22/b_best_vs_start.png` (`plot_b_best.py`).

The angle tables of the step-100 layouts (symbolic and CORSIKA 8) were replaced by those of the step-200 layouts
below; they are in git history (commit 0213020).

### Continuation to 200 steps (3-4 Dec)

The three runs resumed from their step-100 checkpoints, plus a new run from the uniform grid of paper 1 (119 m
spacing), all to 200 steps with the same settings (`STARTS="best grid center ugrid" bash slurm/run22_submit.sh btest 200`).
Utility on the 10,240 scoring showers:

| Start | Step 0 | Best by step 100 | Best by step 200 (step) | Step 200 | Reverts (step: new step size) |
|---|---|---|---|---|---|
| Step-50 cluster | 2.05 | 2.36 | **2.44** (120) | 2.38 | 50: 5; 130: 2.5 |
| Centre | 0.52 | 2.25 | **2.45** (200) | 2.45 | none |
| Grid | 1.43 | 2.01 | 2.17 (190) | 2.09 | none |
| Uniform grid | 1.49 | 2.09 | 2.16 (180) | 2.13 | 100: 5 |

![First, best and last layout of the four 200-step runs](figures/run22_limiter_200steps_layouts.png)

First, best and last layout of each run (`scripts/paper2/plot_run22_limiter_layouts.py`, best layouts saved as
`tmp_rings/run22/b200_<start>.pt`); grey: the region the optimizer allows (within 91 m of a mesh triangle centre).

- No run fell back below its best by more than the tolerance at the end; the centre run, which in run 22 fell from
  2.05 to 1.80, rose to 2.45.
- Two end states: the compact starts (cluster, centre) reach about 2.44, the spread starts (grid, uniform grid) about
  2.16, with detectors in loose groups over the whole slope.
- The centre run kept growing in size: rms radius 255 m at step 100, 315 m at step 200, while its utility rose.

**Utility and reconstructability at step 200, symbolic scoring showers** (`scripts/paper2/score_layouts_angles.py`,
job 66035400, `tmp_rings/run22/angles_b200.npz`): the best layouts of the four runs, the uniform grid of paper 1
(119 m spacing) and the 400 m disk (99 detectors); the run's 10,240 scoring showers, kernel, reconstruction B and
utility. Within theta = share of all showers that trigger (>= 3 hits) and are reconstructed within theta. The run
layouts were chosen as best on these showers, which favours them slightly.

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 2.439 | 36.1 | **2.38** | **8.28** | 15.98 | 24.03 | 29.86 | 33.95 | **0.58** |
| Centre start, step 200 best | 315 | **2.447** | 38.3 | 2.19 | 8.04 | **16.46** | **26.07** | 31.95 | 36.15 | 0.59 |
| Grid start, step 200 best | 506 | 2.167 | **39.4** | 2.03 | 6.85 | 15.11 | 24.65 | **32.02** | **37.03** | 0.68 |
| Uniform grid start, step 200 best | 513 | 2.155 | **39.4** | 1.80 | 6.80 | 15.15 | 24.58 | 31.54 | 36.59 | 0.70 |
| Uniform grid | 538 | 1.487 | 35.1 | 1.28 | 4.57 | 10.82 | 19.31 | 26.08 | 31.62 | 0.87 |
| Disk 400 m | 283 | 1.957 | 33.2 | 1.46 | 6.26 | 13.96 | 22.43 | 27.41 | 31.17 | 0.62 |

As share of the triggered showers [%]:

| Layout | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg |
|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 6.6 | 22.9 | 44.3 | 66.6 | 82.7 | 94.0 |
| Centre start, step 200 best | 5.7 | 21.0 | 43.0 | 68.1 | 83.5 | 94.5 |
| Grid start, step 200 best | 5.2 | 17.4 | 38.4 | 62.6 | 81.3 | 94.0 |
| Uniform grid start, step 200 best | 4.6 | 17.3 | 38.5 | 62.4 | 80.1 | 92.9 |
| Uniform grid | 3.6 | 13.0 | 30.9 | 55.1 | 74.4 | 90.2 |
| Disk 400 m | 4.4 | 18.9 | 42.1 | 67.6 | 82.6 | 94.0 |

**Same on CORSIKA 8 showers** (`SRC=c8`, job 66035405, `tmp_rings/run22/angles_b200_c8.npz`): Hamza's CORSIKA 8 test
showers (read in place), each placed at the decay vertex of the run's tau with the closest direction; 2,798 of the
6,141 test showers have a tau within 3 deg; the run never saw them. With 2,798 showers a share of 6 % carries about
+-0.45 % and a utility of 1.8 about +-0.1 (binomial, per layout; differences between layouts on the same showers are
less uncertain, not estimated).

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | **2.023** | 24.9 | **4.07** | **7.01** | **11.40** | 16.15 | 20.55 | 23.84 | **0.57** |
| Centre start, step 200 best | 315 | 1.908 | 26.3 | 3.25 | 6.50 | 11.37 | **16.65** | 21.37 | 25.05 | 0.64 |
| Grid start, step 200 best | 506 | 1.670 | 27.8 | 3.40 | 5.58 | 9.61 | 16.19 | **22.37** | 26.13 | 0.78 |
| Uniform grid start, step 200 best | 513 | 1.666 | **28.0** | 3.40 | 5.50 | 9.47 | 15.65 | 21.77 | **26.23** | 0.82 |
| Uniform grid | 538 | 1.685 | 26.3 | 3.11 | 5.50 | 9.76 | 14.72 | 19.26 | 24.05 | 0.82 |
| Disk 400 m | 283 | 1.792 | 24.4 | 3.54 | 5.93 | 10.01 | 14.83 | 20.05 | 23.27 | 0.72 |

As share of the triggered showers [%]:

| Layout | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg |
|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 16.4 | 28.1 | 45.8 | 64.8 | 82.5 | 95.7 |
| Centre start, step 200 best | 12.4 | 24.7 | 43.2 | 63.3 | 81.2 | 95.2 |
| Grid start, step 200 best | 12.2 | 20.1 | 34.6 | 58.2 | 80.5 | 94.0 |
| Uniform grid start, step 200 best | 12.1 | 19.6 | 33.8 | 55.9 | 77.7 | 93.6 |
| Uniform grid | 11.8 | 20.9 | 37.0 | 55.9 | 73.1 | 91.3 |
| Disk 400 m | 14.5 | 24.3 | 40.9 | 60.7 | 82.0 | 95.2 |

- Symbolic showers: the two compact layouts lead (2.44-2.45, 25 % over the disk, 64 % over the uniform grid);
  the spread layouts reach 2.16.
- CORSIKA showers: only the compact layouts beat the fixed ones. The cluster start rose from 1.91 (step 100) to 2.02,
  13 % over the disk, and leads at every angle up to 0.5 deg. The two spread layouts fell from 1.79 (grid, step
  100) to 1.67, level with the uniform grid they started from (1.69) and below the disk (1.79): their gain on the
  symbolic showers between steps 100 and 200 does not carry over to CORSIKA.
- The spread layouts' advantage is the trigger share (28 % against 25 %), which pays at 1 deg and wider; per
  triggered shower they are the least precise of the optimized layouts.

**Same CORSIKA 8 showers, analytical fits** (job 66040070: hit dumps of the six layouts with run 22's kernel,
`score_all.py RECO=dump`, `tmp_rings/run22/anac8/hits`; job 66040076: fits; table `scripts/paper2/anac8_table.py`,
`tmp_rings/run22/anac8/tables.md`). Hits = expected count >= 1 and a time; a shower without a fit counts as 180 deg;
utility = run 22's (step trigger on the dumped expected counts, reward centred on 0.25 deg).

LlhamaFit v1 (`ana_fit_hits.py v1`, `TAMBOPT_ANA_MODEL=llhama`):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 1.180 | 24.9 | 1.00 | 3.65 | 8.54 | 14.55 | 18.58 | 22.02 | 0.80 |
| Centre start, step 200 best | 315 | 1.126 | 26.3 | 0.86 | 3.43 | 8.33 | 14.72 | 19.69 | 22.94 | 0.82 |
| Grid start, step 200 best | 506 | 0.766 | 27.8 | 0.46 | 2.14 | 5.90 | 11.51 | 16.87 | 22.37 | 1.34 |
| Uniform grid start, step 200 best | 513 | 0.764 | 28.0 | 0.50 | 2.36 | 5.90 | 11.94 | 17.33 | 21.84 | 1.25 |
| Uniform grid | 538 | 0.761 | 26.3 | 0.32 | 2.43 | 5.79 | 11.47 | 15.65 | 19.91 | 1.31 |
| Disk 400 m | 283 | 1.168 | 24.4 | 1.22 | 3.61 | 8.15 | 13.87 | 18.23 | 21.94 | 0.82 |

As share of the triggered showers [%]:

| Layout | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg |
|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 4.0 | 14.6 | 34.3 | 58.4 | 74.6 | 88.4 |
| Centre start, step 200 best | 3.3 | 13.0 | 31.7 | 56.0 | 74.9 | 87.2 |
| Grid start, step 200 best | 1.7 | 7.7 | 21.2 | 41.4 | 60.7 | 80.5 |
| Uniform grid start, step 200 best | 1.8 | 8.4 | 21.0 | 42.6 | 61.9 | 77.9 |
| Uniform grid | 1.2 | 9.2 | 22.0 | 43.6 | 59.4 | 75.6 |
| Disk 400 m | 5.0 | 14.8 | 33.3 | 56.7 | 74.6 | 89.8 |

Plane fit through the hits alone (`score_variant_hits.py --plane`, no network; the seed of reconstruction B):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 1.667 | 24.9 | 4.04 | 5.58 | 8.93 | 14.37 | 19.05 | 22.34 | 0.78 |
| Centre start, step 200 best | 315 | 1.655 | 26.3 | 3.29 | 5.47 | 9.58 | 14.94 | 20.16 | 23.37 | 0.80 |
| Grid start, step 200 best | 506 | 1.594 | 27.8 | 3.50 | 5.61 | 8.68 | 14.19 | 20.05 | 23.98 | 0.97 |
| Uniform grid start, step 200 best | 513 | 1.493 | 28.0 | 3.22 | 5.00 | 8.04 | 13.87 | 19.87 | 24.20 | 1.02 |
| Uniform grid | 538 | 1.402 | 26.3 | 2.86 | 4.90 | 7.97 | 13.26 | 17.19 | 21.66 | 0.99 |
| Disk 400 m | 283 | 1.571 | 24.4 | 3.65 | 5.33 | 8.43 | 13.15 | 18.26 | 21.73 | 0.89 |

As share of the triggered showers [%]:

| Layout | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg |
|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 16.2 | 22.4 | 35.9 | 57.7 | 76.5 | 89.7 |
| Centre start, step 200 best | 12.5 | 20.8 | 36.4 | 56.8 | 76.6 | 88.9 |
| Grid start, step 200 best | 12.6 | 20.2 | 31.2 | 51.0 | 72.1 | 86.2 |
| Uniform grid start, step 200 best | 11.5 | 17.9 | 28.7 | 49.5 | 70.9 | 86.4 |
| Uniform grid | 10.9 | 18.6 | 30.3 | 50.3 | 65.3 | 82.2 |
| Disk 400 m | 14.9 | 21.8 | 34.5 | 53.8 | 74.7 | 88.9 |

Check: reconstruction B on the same dumps reproduces the CORSIKA table above to the digit in every angle column; its
utility is 0.01-0.02 lower (1.663-2.009), from the trigger term computed on the stored counts.

- With either analytical fit the compact layouts lead: LlhamaFit v1 1.18 (cluster) and 1.13 (centre) against 1.17 for
  the 400 m disk and 0.76-0.77 for all three spread layouts; the plane fit 1.67 / 1.66 against 1.57 (disk) and
  1.40 (uniform grid).
- The cluster start is level with the disk under LlhamaFit v1 (1.18 against 1.17, within the +-0.1 error): its gain
  over the disk with reconstruction B (2.02 against 1.79) depends on the reconstruction it was optimized with.
- Under LlhamaFit v1 the spread layouts gain nothing over the uniform grid (0.77 against 0.76); under the plane fit
  the grid start gains 0.19 over it.
- Reconstruction B is ahead of both fits on every layout (cluster: 2.02 against 1.67 plane fit and 1.18 LlhamaFit v1),
  most at 0.25 to 0.5 deg; at 0.1 deg the plane fit is level with B (4.0 against 4.1 % for the cluster).

### The same layouts with Poisson counts (4 Dec)

All tables above, and the optimization itself, are noise-free: a hit is an expected count >= 1 with a time (a fixed
threshold on the expectation, not a draw and not the probability 1 - exp(-mu)), and the utility's trigger is the
smoothed version of that threshold. Here the counts are drawn from Poisson (`score_layouts_angles.py COUNTING=poisson`,
Stage 4's counting: E and T zeroed where no particle arrived, hit = a counted particle with a time; for the analytical
fits `ana_fit_hits.py --poisson 7` / `score_variant_hits.py --plane --poisson 7` on the noise-free dumps, same draws for
both fits). Times stay at their expected values (no time noise), no background. The utility's trigger term stays on the
expected counts (as in Stage 4), so the utility moves less than the hit columns; draws are fixed per layout (seed 0 / 7).

Symbolic scoring showers, reconstruction B (job 66046451, `tmp_rings/run22/angles_b200_poisson.npz`):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 1.915 | 59.0 | 2.29 | 6.94 | 14.37 | 24.50 | 34.10 | 45.21 | 1.44 |
| Centre start, step 200 best | 315 | 1.955 | 61.6 | 1.91 | 7.03 | 15.61 | 26.87 | 37.42 | 48.81 | 1.30 |
| Grid start, step 200 best | 506 | 1.760 | 64.1 | 1.92 | 6.34 | 14.19 | 25.70 | 37.61 | 49.83 | 1.44 |
| Uniform grid start, step 200 best | 513 | 1.761 | 64.3 | 1.82 | 6.04 | 14.36 | 25.34 | 36.95 | 49.78 | 1.51 |
| Uniform grid | 538 | 1.084 | 63.1 | 0.96 | 3.68 | 9.54 | 19.55 | 31.37 | 46.02 | 2.03 |
| Disk 400 m | 283 | 1.589 | 56.3 | 1.58 | 5.77 | 12.77 | 22.75 | 32.19 | 42.91 | 1.49 |

As share of the triggered showers [%]:

| Layout | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg |
|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 3.9 | 11.8 | 24.4 | 41.5 | 57.8 | 76.6 |
| Centre start, step 200 best | 3.1 | 11.4 | 25.3 | 43.6 | 60.7 | 79.2 |
| Grid start, step 200 best | 3.0 | 9.9 | 22.1 | 40.1 | 58.7 | 77.8 |
| Uniform grid start, step 200 best | 2.8 | 9.4 | 22.3 | 39.4 | 57.4 | 77.4 |
| Uniform grid | 1.5 | 5.8 | 15.1 | 31.0 | 49.7 | 72.9 |
| Disk 400 m | 2.8 | 10.2 | 22.7 | 40.4 | 57.2 | 76.2 |

CORSIKA 8 showers, reconstruction B (job 66046453, `tmp_rings/run22/angles_b200_c8_poisson.npz`):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 1.663 | 69.4 | 3.93 | 6.15 | 9.76 | 15.55 | 23.62 | 37.31 | 4.37 |
| Centre start, step 200 best | 315 | 1.674 | 70.5 | 3.36 | 6.15 | 10.26 | 16.62 | 24.98 | 39.10 | 4.04 |
| Grid start, step 200 best | 506 | 1.461 | 72.1 | 3.36 | 5.04 | 8.65 | 14.44 | 24.09 | 40.14 | 4.17 |
| Uniform grid start, step 200 best | 513 | 1.472 | 72.3 | 3.75 | 5.54 | 8.54 | 15.62 | 24.02 | 40.35 | 4.07 |
| Uniform grid | 538 | 1.409 | 73.4 | 2.86 | 5.22 | 8.65 | 14.65 | 22.94 | 40.67 | 4.10 |
| Disk 400 m | 283 | 1.475 | 67.5 | 3.47 | 5.25 | 9.22 | 14.44 | 22.19 | 35.20 | 4.59 |

As share of the triggered showers [%]:

| Layout | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg |
|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 5.7 | 8.9 | 14.1 | 22.4 | 34.0 | 53.8 |
| Centre start, step 200 best | 4.8 | 8.7 | 14.6 | 23.6 | 35.4 | 55.5 |
| Grid start, step 200 best | 4.7 | 7.0 | 12.0 | 20.0 | 33.4 | 55.7 |
| Uniform grid start, step 200 best | 5.2 | 7.7 | 11.8 | 21.6 | 33.2 | 55.8 |
| Uniform grid | 3.9 | 7.1 | 11.8 | 20.0 | 31.3 | 55.4 |
| Disk 400 m | 5.1 | 7.8 | 13.7 | 21.4 | 32.9 | 52.1 |

CORSIKA 8 showers, LlhamaFit v1 with Poisson hits (job 66046456, `tmp_rings/run22/anac8p/`):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 0.383 | 69.4 | 0.36 | 1.25 | 3.04 | 7.54 | 15.58 | 31.24 | 6.04 |
| Centre start, step 200 best | 315 | 0.315 | 70.7 | 0.21 | 0.89 | 2.72 | 7.54 | 16.19 | 33.17 | 5.52 |
| Grid start, step 200 best | 506 | 0.258 | 72.3 | 0.21 | 0.75 | 2.64 | 7.15 | 15.55 | 33.63 | 5.53 |
| Uniform grid start, step 200 best | 513 | 0.278 | 73.5 | 0.11 | 0.89 | 2.29 | 6.65 | 15.26 | 34.95 | 5.47 |
| Uniform grid | 538 | 0.228 | 72.9 | 0.11 | 0.71 | 2.64 | 7.58 | 16.55 | 35.63 | 5.17 |
| Disk 400 m | 283 | 0.310 | 68.3 | 0.11 | 1.04 | 2.93 | 6.93 | 14.47 | 30.84 | 5.89 |

As share of the triggered showers [%]:

| Layout | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg |
|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 0.5 | 1.8 | 4.4 | 10.9 | 22.5 | 45.0 |
| Centre start, step 200 best | 0.3 | 1.3 | 3.8 | 10.7 | 22.9 | 46.9 |
| Grid start, step 200 best | 0.3 | 1.0 | 3.7 | 9.9 | 21.5 | 46.5 |
| Uniform grid start, step 200 best | 0.1 | 1.2 | 3.1 | 9.0 | 20.8 | 47.6 |
| Uniform grid | 0.1 | 1.0 | 3.6 | 10.4 | 22.7 | 48.9 |
| Disk 400 m | 0.2 | 1.5 | 4.3 | 10.1 | 21.2 | 45.1 |

CORSIKA 8 showers, plane fit through the Poisson hits:

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 0.665 | 69.4 | 2.00 | 2.57 | 3.82 | 5.68 | 9.83 | 22.62 | 9.17 |
| Centre start, step 200 best | 315 | 0.623 | 70.7 | 1.72 | 2.29 | 3.36 | 5.36 | 9.94 | 22.09 | 8.85 |
| Grid start, step 200 best | 506 | 0.548 | 72.3 | 1.82 | 2.29 | 3.11 | 5.08 | 9.22 | 20.98 | 9.70 |
| Uniform grid start, step 200 best | 513 | 0.585 | 73.5 | 1.93 | 2.43 | 3.50 | 4.97 | 9.76 | 21.87 | 9.44 |
| Uniform grid | 538 | 0.508 | 72.9 | 1.39 | 2.11 | 3.18 | 6.04 | 11.22 | 23.23 | 9.37 |
| Disk 400 m | 283 | 0.608 | 68.3 | 1.93 | 2.57 | 3.47 | 5.61 | 9.79 | 21.09 | 8.97 |

As share of the triggered showers [%]:

| Layout | 0.1 deg | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg |
|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 2.9 | 3.7 | 5.5 | 8.2 | 14.2 | 32.6 |
| Centre start, step 200 best | 2.4 | 3.2 | 4.7 | 7.6 | 14.0 | 31.2 |
| Grid start, step 200 best | 2.5 | 3.2 | 4.3 | 7.0 | 12.7 | 29.0 |
| Uniform grid start, step 200 best | 2.6 | 3.3 | 4.8 | 6.8 | 13.3 | 29.8 |
| Uniform grid | 1.9 | 2.9 | 4.4 | 8.3 | 15.4 | 31.9 |
| Disk 400 m | 2.8 | 3.8 | 5.1 | 8.2 | 14.3 | 30.9 |

- Poisson counting roughly doubles the trigger share (CORSIKA: 24-28 % to 68-73 %; symbolic: 33-39 % to 56-64 %):
  detectors below an expected count of 1 now fire with probability 1 - exp(-mu), and many weak, far-off detectors
  add up to 3 hits. Those showers are poorly reconstructed (median error of the triggered: 1.3-2.0 deg symbolic,
  4-4.6 deg CORSIKA, against 0.6-0.9 deg noise-free).
- Reconstruction B: the optimized layouts still lead on the symbolic showers (1.92-1.96 compact, 1.76 spread, against
  1.59 disk and 1.08 uniform grid). On CORSIKA the compact layouts lead (1.66-1.67) and the spread layouts are level
  with the disk (1.46-1.47 against 1.48) and the uniform grid (1.41); within the +-0.1 error only the compact lead
  over the disk (about 0.19) is clear.
- The centre start is level with or slightly ahead of the cluster start under Poisson counts (symbolic 1.96 against
  1.92, CORSIKA 1.67 against 1.66), the reverse of the noise-free order.
- Analytical fits break down with Poisson hits: LlhamaFit v1 0.23-0.38, the plane fit 0.51-0.67 (noise-free:
  0.76-1.18 and 1.40-1.67). Both use every counted hit with equal weight, so the extra single-particle hits far
  from the axis dominate. The order is unchanged (compact >= disk > spread and uniform grid), but the margins are
  within the error. A hit selection (e.g. >= 2 particles) or count weighting would be needed before these numbers
  say anything about the layouts.

## Soft edge on the fixed layouts

Reconstruction B, nearest-point kernel with the hard cut against the soft edge of ±5 m, scored with `score_all.py`
(`RECON_TYPE=variant`); "Trig. 1° utility" is the first-choice utility (Poisson trigger probability × reward at 1°).
Files `tmp_rings/run22/util_{sym,c8}_w{0,5}.json`.

- The soft edge changes the utility by +0.65 % (symbolic) and +0.97 % (CORSIKA 8) on average, at most 1.9 %.
- Trigger shares rise by 0 to 1 point; B's median error changes by at most 0.03°.
- CORSIKA 8: no layout changes rank. Symbolic: 4 layouts swap neighbouring ranks, their values differ by under 1 %.

#### symbolic (5,000 showers): hard / soft (5 m) kernel edge, reconstruction B

| Layout | Trig. 1° utility | rank | Trigger probability [%] | >= 3 hits [%] | Median, triggered [°] | <= 1° of triggered [%] |
|---|---|---|---|---|---|---|
| grid | 0.2695 / 0.2705 | 3 / 3 | 63.1 / 63.5 | 36.6 / 36.6 | 0.89 / 0.89 | 54.8 / 54.6 |
| uniform grid | 0.2565 / 0.2573 | 8 / 8 | 62.6 / 63.1 | 35.3 / 35.1 | 0.93 / 0.92 | 52.2 / 52.6 |
| centre blob | 0.0850 / 0.0861 | 15 / 15 | 32.8 / 32.9 | 9.4 / 9.3 | 0.85 / 0.88 | 54.3 / 53.7 |
| disk 100 m | 0.1168 / 0.1173 | 14 / 14 | 36.2 / 36.4 | 14.4 / 14.4 | 0.77 / 0.76 | 59.8 / 59.8 |
| disk 150 m | 0.1466 / 0.1473 | 12 / 12 | 40.1 / 40.3 | 18.3 / 18.4 | 0.70 / 0.70 | 62.1 / 61.4 |
| disk 200 m | 0.1769 / 0.1782 | 11 / 11 | 43.7 / 43.9 | 22.2 / 22.4 | 0.61 / 0.62 | 63.9 / 64.0 |
| disk 300 m | 0.2305 / 0.2330 | 10 / 10 | 50.7 / 51.1 | 29.0 / 29.3 | 0.59 / 0.58 | 65.1 / 64.7 |
| disk 400 m | 0.2627 / 0.2628 | 4 / 4 | 55.7 / 56.1 | 32.9 / 33.2 | 0.62 / 0.62 | 65.8 / 65.5 |
| triplets r 10 m | 0.2544 / 0.2578 | 9 / 7 | 63.3 / 64.0 | 38.4 / 38.7 | 0.96 / 0.95 | 51.3 / 51.4 |
| triplets r 25 m | 0.2565 / 0.2571 | 7 / 9 | 63.3 / 63.8 | 37.3 / 37.3 | 0.91 / 0.90 | 53.2 / 53.4 |
| triplets in disk 150 m | 0.1457 / 0.1467 | 13 / 13 | 40.4 / 40.6 | 18.7 / 18.7 | 0.72 / 0.71 | 60.1 / 59.3 |
| run 20 (grid start) | 0.2586 / 0.2617 | 6 / 5 | 63.1 / 63.5 | 35.6 / 35.8 | 0.89 / 0.88 | 54.3 / 54.5 |
| run 21 (grid start) | 0.2993 / 0.3032 | 1 / 1 | 65.6 / 66.2 | 39.9 / 40.1 | 0.80 / 0.80 | 60.2 / 60.5 |
| run 20 (centre start) | 0.2590 / 0.2582 | 5 / 6 | 63.1 / 63.6 | 36.2 / 36.3 | 0.93 / 0.93 | 53.5 / 52.6 |
| run 21 (centre start) | 0.2945 / 0.2961 | 2 / 2 | 65.7 / 66.1 | 39.4 / 39.3 | 0.80 / 0.79 | 58.2 / 58.6 |

Utility change soft against hard: mean +0.65 %, range -0.27 to +1.34 %; layouts whose rank changes: 4 of 15.

#### CORSIKA 8 (2,798 showers): hard / soft (5 m) kernel edge, reconstruction B

| Layout | Trig. 1° utility | rank | Trigger probability [%] | >= 3 hits [%] | Median, triggered [°] | <= 1° of triggered [%] |
|---|---|---|---|---|---|---|
| grid | 0.2857 / 0.2909 | 4 / 4 | 71.6 / 72.2 | 24.7 / 25.6 | 0.76 / 0.76 | 58.4 / 59.4 |
| uniform grid | 0.2727 / 0.2770 | 6 / 6 | 72.2 / 73.0 | 25.4 / 26.3 | 0.83 / 0.82 | 55.5 / 55.9 |
| centre blob | 0.0682 / 0.0678 | 15 / 15 | 51.5 / 51.6 | 7.4 / 7.5 | 1.43 / 1.44 | 38.5 / 38.8 |
| disk 100 m | 0.1110 / 0.1113 | 14 / 14 | 56.0 / 56.1 | 12.4 / 12.6 | 0.91 / 0.90 | 53.2 / 52.7 |
| disk 150 m | 0.1417 / 0.1436 | 13 / 13 | 58.9 / 59.0 | 15.6 / 15.8 | 0.81 / 0.81 | 54.9 / 54.9 |
| disk 200 m | 0.1693 / 0.1715 | 11 / 11 | 61.5 / 61.8 | 18.2 / 18.5 | 0.80 / 0.79 | 56.9 / 56.8 |
| disk 300 m | 0.2160 / 0.2184 | 10 / 10 | 65.3 / 65.7 | 21.4 / 21.9 | 0.67 / 0.68 | 61.9 / 62.5 |
| disk 400 m | 0.2423 / 0.2459 | 8 / 8 | 67.6 / 68.0 | 23.9 / 24.4 | 0.72 / 0.72 | 59.8 / 60.7 |
| triplets r 10 m | 0.2413 / 0.2458 | 9 / 9 | 71.1 / 71.8 | 24.3 / 25.4 | 1.03 / 1.02 | 48.9 / 49.6 |
| triplets r 25 m | 0.2616 / 0.2640 | 7 / 7 | 71.6 / 72.3 | 25.5 / 26.4 | 0.89 / 0.88 | 54.9 / 54.7 |
| triplets in disk 150 m | 0.1452 / 0.1450 | 12 / 12 | 59.1 / 59.2 | 15.0 / 15.2 | 0.79 / 0.79 | 56.7 / 56.2 |
| run 20 (grid start) | 0.2859 / 0.2912 | 3 / 3 | 72.4 / 73.2 | 26.5 / 27.4 | 0.76 / 0.76 | 60.6 / 59.9 |
| run 21 (grid start) | 0.2930 / 0.2945 | 1 / 1 | 72.7 / 73.3 | 27.4 / 28.1 | 0.71 / 0.71 | 60.6 / 59.9 |
| run 20 (centre start) | 0.2807 / 0.2833 | 5 / 5 | 72.0 / 72.6 | 25.4 / 26.4 | 0.84 / 0.81 | 55.6 / 55.4 |
| run 21 (centre start) | 0.2905 / 0.2919 | 2 / 2 | 72.7 / 73.3 | 26.6 / 27.8 | 0.78 / 0.78 | 59.1 / 58.3 |

Utility change soft against hard: mean +0.97 %, range -0.64 to +1.85 %; layouts whose rank changes: 0 of 15.

## Utility

The first-choice utility ranks the fixed layouts by coverage: its trigger term is the Poisson probability that 3
detectors see a particle, 63-72 % on average and high even where no detector expects a full particle, while only
25-37 % of showers have 3 hits and a good reconstruction. Candidate utilities were evaluated on the saved per-shower
results (`tmp_rings/run22/util_alt.py`, soft edge, reconstruction B).

- Moving the reward from 1° to 0.5° with the same trigger term changes little.
- Counting a shower only when it has at least 3 hits reproduces the ranking of the share within 0.5° or 0.25°.
- Chosen (user, 2 Dec): at least 3 hits × reward centred on 0.25°. In the optimizer the hit count is the smooth step
  mode (`TAMBOPT_TRIG_MODE=step`, per detector sigmoid(10 (μ - 1)), per shower sigmoid(5 (sum - 2.5)),
  `TAMBOPT_TRIG_KSTEP=2.5`: exactly 3 hits count 0.92), reward `TRIG_THETA=0.25`, `TRIG_WIDTH=0.1`, lambda 0.
  The tables use a hard count of 3 hits.
- Symbolic showers: the 300-400 m disks lead under the chosen utility, 43-44 % above the uniform grid and ahead of
  run 21. CORSIKA 8: run 20 and run 21 lead, the 400 m disk is 6 % above the uniform grid. The size of the density
  reward depends on the shower set.

#### Symbolic (5,000 showers), % of the uniform grid (rank)

| Layout | current: P(trig) x reward at 1° | P(trig) x reward at 0.5°, no tail | >= 3 hits x reward at 0.5° | >= 3 hits x reward at 0.25° | share within 0.5° (>= 3 hits) | share within 0.25° (>= 3 hits) | trigger probability alone |
|---|---|---|---|---|---|---|--- |
| grid | 105 (3) | 106 (6) | 107 (7) | 106 (8) | 108 (8) | 105 (8) | 101 (7) |
| uniform grid | 100 (8) | 100 (9) | 100 (9) | 100 (10) | 100 (9) | 100 (9) | 100 (8) |
| centre blob | 33 (15) | 38 (15) | 31 (15) | 36 (15) | 32 (15) | 40 (15) | 52 (15) |
| disk 400 m | 102 (4) | 125 (1) | 134 (1) | 144 (1) | 136 (1) | 150 (2) | 89 (9) |
| disk 300 m | 91 (10) | 117 (4) | 125 (4) | 143 (2) | 128 (2) | 157 (1) | 81 (10) |
| disk 200 m | 69 (11) | 86 (11) | 94 (11) | 113 (6) | 96 (11) | 127 (5) | 70 (11) |
| disk 150 m | 57 (12) | 69 (12) | 72 (12) | 88 (13) | 73 (13) | 99 (11) | 64 (13) |
| disk 100 m | 46 (14) | 52 (14) | 53 (14) | 62 (14) | 54 (14) | 68 (14) | 58 (14) |
| triplets r 25 m | 100 (9) | 100 (8) | 108 (6) | 110 (7) | 108 (7) | 115 (7) | 101 (4) |
| triplets r 10 m | 100 (7) | 106 (5) | 115 (5) | 132 (3) | 115 (5) | 144 (3) | 101 (3) |
| triplets in disk 150 m | 57 (13) | 68 (13) | 72 (13) | 88 (12) | 74 (12) | 100 (10) | 64 (12) |
| run 21 (grid start) | 118 (1) | 122 (2) | 127 (2) | 131 (4) | 126 (3) | 131 (4) | 105 (1) |
| run 21 (centre start) | 115 (2) | 120 (3) | 125 (3) | 125 (5) | 125 (4) | 124 (6) | 105 (2) |
| run 20 (grid start) | 102 (5) | 104 (7) | 107 (8) | 106 (9) | 110 (6) | 99 (12) | 101 (6) |
| run 20 (centre start) | 100 (6) | 97 (10) | 98 (10) | 96 (11) | 97 (10) | 92 (13) | 101 (5) |

#### CORSIKA 8 (2,798 showers), % of the uniform grid (rank)

| Layout | current: P(trig) x reward at 1° | P(trig) x reward at 0.5°, no tail | >= 3 hits x reward at 0.5° | >= 3 hits x reward at 0.25° | share within 0.5° (>= 3 hits) | share within 0.25° (>= 3 hits) | trigger probability alone |
|---|---|---|---|---|---|---|--- |
| grid | 105 (4) | 103 (4) | 98 (8) | 99 (9) | 95 (8) | 99 (9) | 99 (7) |
| uniform grid | 100 (6) | 100 (5) | 100 (5) | 100 (7) | 100 (5) | 100 (8) | 100 (4) |
| centre blob | 24 (15) | 25 (15) | 21 (15) | 24 (15) | 21 (15) | 25 (15) | 71 (15) |
| disk 400 m | 89 (8) | 97 (7) | 103 (4) | 106 (4) | 103 (4) | 108 (4) | 93 (9) |
| disk 300 m | 79 (10) | 86 (10) | 93 (9) | 96 (10) | 93 (9) | 94 (10) | 90 (10) |
| disk 200 m | 62 (11) | 65 (11) | 73 (11) | 78 (11) | 71 (11) | 82 (11) | 85 (11) |
| disk 150 m | 52 (13) | 55 (12) | 60 (12) | 66 (12) | 60 (13) | 71 (12) | 81 (13) |
| disk 100 m | 40 (14) | 41 (14) | 46 (14) | 47 (14) | 45 (14) | 46 (14) | 77 (14) |
| triplets r 25 m | 95 (7) | 94 (8) | 98 (7) | 104 (5) | 98 (7) | 106 (7) | 99 (6) |
| triplets r 10 m | 89 (9) | 86 (9) | 89 (10) | 100 (8) | 90 (10) | 108 (5) | 98 (8) |
| triplets in disk 150 m | 52 (12) | 54 (13) | 60 (13) | 65 (13) | 60 (12) | 68 (13) | 81 (12) |
| run 21 (grid start) | 106 (1) | 109 (1) | 114 (1) | 116 (2) | 114 (1) | 119 (2) | 100 (2) |
| run 21 (centre start) | 105 (2) | 105 (3) | 106 (3) | 107 (3) | 104 (3) | 108 (3) | 100 (1) |
| run 20 (grid start) | 105 (3) | 106 (2) | 110 (2) | 120 (1) | 109 (2) | 127 (1) | 100 (3) |
| run 20 (centre start) | 102 (5) | 99 (6) | 99 (6) | 102 (6) | 99 (6) | 107 (6) | 99 (5) |
