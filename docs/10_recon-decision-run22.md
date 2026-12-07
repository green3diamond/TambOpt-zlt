# Reconstruction decision and run 22 (2 Dec)

Decision: reconstruction **B**; run 22 optimizes the layout with it on symbolic showers. Tests of the reconstructions:
`docs/09_recon-variant-tests.md`. Branch `run22`; files in `tmp_rings/symscore/sig/RV`, `RVS` and `tmp_rings/run22`.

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

- B is best on CORSIKA 8 on every layout except the centre blob, level with the plane fit on symbolic showers
  (trained on CORSIKA 8 only), and the most even of A, B and C.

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

- LlhamaFit's plane stage alone beats B on validation; not scored on the fixed layouts (iterative).
- B is not trained on symbolic showers; everything is on nearest-point inputs without time scatter.

## Run 22: optimization with B

| Setting | Value |
|---|---|
| Showers | symbolic corpus of run 21 (`21_malata_symbolic`, 464,024 primaries), Malata |
| Starts | grid, centre |
| Kernel | nearest point per species, energy weight 1, that point's lag, no noise (as B was trained); soft edge of ±5 m at the point's width (`TAMBOPT_KERNEL_NEAREST_SOFT=5`), see below |
| Reconstruction | B, frozen (`scripts/paper2/variant_recon.py`, `--recon-type variant`) |
| Utility | (at least 3 detectors with 1 or more expected particles) × angle reward centred on 0.25° (width 0.1°, no tail); first choice was the Poisson trigger probability × reward at 1°, replaced, see "Utility" below |
| Optimizer | Adam, lr 10, 5,120 showers per step, per-shower gradient clipping at the 75th percentile of the active showers, plateau schedule and 10,240 scoring showers as run 21, 400 steps for now |

## Gradient check

`grad_check_variant.py`: utility gradient on two batches of 5,120 symbolic showers, trigger and angle terms
separately; reference = run 21's setup (`tmp_rings/run22/gradcheck_{B,Bsoft,ref}.json`).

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

- Hard edge: no usable trigger gradient; the soft edge (±5 m) restores it to the reference level, scores unchanged.
- The angle term dominates (40-2,000×) and is unstable between batches; centre start: sign agreement 50 %.

## Remedies for the angle-term gradient

Per-shower gradients (`grad_per_shower.py`), grid start, two batches (`tmp_rings/run22/ps025_grid_{A,B}.npz`).

- 10 of 5,120 showers carry the batch gradient, 61.5 % have none; the batches disagree (cosine 0.00).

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

- Only per-shower clipping works (90th percentile: cosine 0.42, sizes within 1 %).

**Decision (user, 2 Dec):** per-shower clipping at 75 % of the active showers (`--clip-shower-pct 75`).

## Run 22 result: stopped at step 275 (3 Dec)

`run22_submit.sh opt 400`, grid and centre start; stopped by the user at step 275. Utility on the 10,240 scoring
showers:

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

- Grid: flat. Centre: 2.05 at step 50 (compact cluster, rms 253 m), then spreads and falls to 1.80.
- Step-50 cluster: `tmp_rings/run22/center_best50.pt`.

### Why the optimizer leaves the compact cluster

Per-shower gradients at the step-50 cluster (`tmp_rings/run22/ps025_best50_{A,B}.npz`); expansion cosine +1 =
pure enlargement.

| Gradient | cos(A, B) | Expansion cosine A / B | Detectors stepping outwards [%] |
|---|---|---|---|
| Trigger only | -0.01 | +0.14 / -0.01 | 59 / 45 |
| Unclipped | 0.08 | +0.05 / +0.07 | 51 / 58 |
| Clipped at 50 % of active | 0.20 | +0.27 / +0.27 | 60 / 65 |
| Clipped at 75 % of active (the run) | 0.17 | +0.21 / +0.19 | 60 / 60 |
| Clipped at 90 % of active | 0.18 | +0.19 / +0.10 | 59 / 61 |
| Clipped at 99 % of active | 0.11 | +0.14 / +0.07 | 56 / 58 |

- The outward push comes from the gradient through the plane-fit seed; it predicts +1.1 to +1.5 utility per unit
  of scale.

### Scale scan of the step-50 cluster

`scale_scan.py` (`tmp_rings/run22/scan_best50.npz`): the cluster scaled about its centroid, forward passes only.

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

At 1.1 and 1.2 some detectors were snapped back onto the mountain.

- Measured slope -0.75 per unit of scale, backpropagation +0.50: the loss is in showers whose hit set changes.
- The utility is rough at the metre scale (±0.03 between neighbouring scales).

Limiter plan: `docs/11_drift-limiter-plan.md`.

### Drift limiter: gate and 100-step tests (3 Dec, branch `run22`)

Two additions to stage 4 (`scripts/04_optimize_lbfgs_kernel.py`), both off by default:
- **Revert to best** (`--plateau-revert --revert-tol 0.1`): more than 0.1 below the best at a scoring point ->
  restore the best layout, halve the step size.
- **Hit-boundary term** (`--hit-boundary b`): finite-difference slope of the utility for detectors whose hit status
  changes within ±b along the shower radius, added to the clipped gradient.

**Gate at the step-50 cluster** (`tmp_rings/run22/bnd_best50_{A,B}.npz`); measured slope about -0.75:

| Gradient | Predicted dU/dscale, batch A / B | cos(A, B) |
|---|---|---|
| Backpropagation, clipped at 75 % | +1.36 / +1.13 | 0.17 |
| Boundary term alone, b = 10 m | -1.36 / -0.39 | 0.08 |
| Boundary term alone, b = 20 m | -1.10 / -1.38 | 0.19 |
| Clipped + boundary, b = 10 m | +0.00 / +0.73 | 0.10 |
| Clipped + boundary, b = 20 m | +0.26 / -0.25 | 0.14 |

- b = 20 m cancels the outward push but does not reverse it (gate not passed); cost about 70 s per step.

**Test runs**: 100 steps, b = 20 m (`run22_submit.sh btest`). Utility on the scoring showers:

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

- All three pass; one revert. Not separated: boundary term against revert.

### Continuation to 200 steps (3-4 Dec)

Continued to 200 steps, plus a uniform-grid start (`STARTS="best grid center ugrid" ... btest 200`):

| Start | Step 0 | Best by step 100 | Best by step 200 (step) | Step 200 | Reverts (step: new step size) |
|---|---|---|---|---|---|
| Step-50 cluster | 2.05 | 2.36 | **2.44** (120) | 2.38 | 50: 5; 130: 2.5 |
| Centre | 0.52 | 2.25 | **2.45** (200) | 2.45 | none |
| Grid | 1.43 | 2.01 | 2.17 (190) | 2.09 | none |
| Uniform grid | 1.49 | 2.09 | 2.16 (180) | 2.13 | 100: 5 |

![First, best and last layout of the four 200-step runs, and the best after L-BFGS](figures/run22_limiter_200steps_layouts.png)

Columns: first, best, last, best after 10 L-BFGS chunks (`run22_submit.sh blbfgs`, plain backpropagated gradient; utility
+0.004 to +0.055). Grey: the region the optimizer allows. Layouts: `tmp_rings/run22/{b200,lbfgs}_<start>.pt`.

- Compact starts reach 2.44-2.45, spread starts 2.16; the centre run keeps growing (rms 255 -> 315 m).

**Step 200, symbolic scoring showers, reconstruction B** (`angles_b200.npz`; run layouts chosen on these showers):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 2.439 | 36.1 | **2.38** [**6.6**] | **8.28** [**22.9**] | 15.98 [**44.3**] | 24.03 [66.6] | 29.86 [82.7] | 33.95 [94.0] | **0.58** |
| Centre start, step 200 best | 315 | **2.447** | 38.3 | 2.19 [5.7] | 8.04 [21.0] | **16.46** [43.0] | **26.07** [**68.1**] | 31.95 [**83.5**] | 36.15 [**94.5**] | 0.59 |
| Grid start, step 200 best | 506 | 2.167 | **39.4** | 2.03 [5.2] | 6.85 [17.4] | 15.11 [38.4] | 24.65 [62.6] | **32.02** [81.3] | **37.03** [94.0] | 0.68 |
| Uniform grid start, step 200 best | 513 | 2.155 | **39.4** | 1.80 [4.6] | 6.80 [17.3] | 15.15 [38.5] | 24.58 [62.4] | 31.54 [80.1] | 36.59 [92.9] | 0.70 |
| Uniform grid | 538 | 1.487 | 35.1 | 1.28 [3.6] | 4.57 [13.0] | 10.82 [30.9] | 19.31 [55.1] | 26.08 [74.4] | 31.62 [90.2] | 0.87 |
| Disk 400 m | 283 | 1.957 | 33.2 | 1.46 [4.4] | 6.26 [18.9] | 13.96 [42.1] | 22.43 [67.6] | 27.41 [82.6] | 31.17 [94.0] | 0.62 |

Within θ: % of all showers [% of triggered].

**CORSIKA 8 showers, reconstruction B** (`angles_b200_c8.npz`; 2,798 showers, utility ±0.1):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | **2.023** | 24.9 | **4.07** [**16.4**] | **7.01** [**28.1**] | **11.40** [**45.8**] | 16.15 [**64.8**] | 20.55 [**82.5**] | 23.84 [**95.7**] | **0.57** |
| Centre start, step 200 best | 315 | 1.908 | 26.3 | 3.25 [12.4] | 6.50 [24.7] | 11.37 [43.2] | **16.65** [63.3] | 21.37 [81.2] | 25.05 [95.2] | 0.64 |
| Grid start, step 200 best | 506 | 1.670 | 27.8 | 3.40 [12.2] | 5.58 [20.1] | 9.61 [34.6] | 16.19 [58.2] | **22.37** [80.5] | 26.13 [94.0] | 0.78 |
| Uniform grid start, step 200 best | 513 | 1.666 | **28.0** | 3.40 [12.1] | 5.50 [19.6] | 9.47 [33.8] | 15.65 [55.9] | 21.77 [77.7] | **26.23** [93.6] | 0.82 |
| Uniform grid | 538 | 1.685 | 26.3 | 3.11 [11.8] | 5.50 [20.9] | 9.76 [37.0] | 14.72 [55.9] | 19.26 [73.1] | 24.05 [91.3] | 0.82 |
| Disk 400 m | 283 | 1.792 | 24.4 | 3.54 [14.5] | 5.93 [24.3] | 10.01 [40.9] | 14.83 [60.7] | 20.05 [82.0] | 23.27 [95.2] | 0.72 |

Within θ: % of all showers [% of triggered].

- Compact layouts lead on both shower sets; on CORSIKA the spread layouts drop to the uniform grid (1.67).

**CORSIKA 8 showers, analytical fits** (`tmp_rings/run22/anac8/`; no fit = 180°):

<span style="color:red">**LlhamaFit v1 (`ana_fit_hits.py v1`, `TAMBOPT_ANA_MODEL=llhama`):**</span>

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | **1.180** | 24.9 | 1.00 [4.0] | **3.65** [14.6] | **8.54** [**34.3**] | 14.55 [**58.4**] | 18.58 [74.6] | 22.02 [88.4] | **0.80** |
| Centre start, step 200 best | 315 | 1.126 | 26.3 | 0.86 [3.3] | 3.43 [13.0] | 8.33 [31.7] | **14.72** [56.0] | **19.69** [**74.9**] | **22.94** [87.2] | 0.82 |
| Grid start, step 200 best | 506 | 0.766 | 27.8 | 0.46 [1.7] | 2.14 [7.7] | 5.90 [21.2] | 11.51 [41.4] | 16.87 [60.7] | 22.37 [80.5] | 1.34 |
| Uniform grid start, step 200 best | 513 | 0.764 | **28.0** | 0.50 [1.8] | 2.36 [8.4] | 5.90 [21.0] | 11.94 [42.6] | 17.33 [61.9] | 21.84 [77.9] | 1.25 |
| Uniform grid | 538 | 0.761 | 26.3 | 0.32 [1.2] | 2.43 [9.2] | 5.79 [22.0] | 11.47 [43.6] | 15.65 [59.4] | 19.91 [75.6] | 1.31 |
| Disk 400 m | 283 | 1.168 | 24.4 | **1.22** [**5.0**] | 3.61 [**14.8**] | 8.15 [33.3] | 13.87 [56.7] | 18.23 [74.6] | 21.94 [**89.8**] | 0.82 |

Within θ: % of all showers [% of triggered].

Plane fit through the hits alone (`score_variant_hits.py --plane`, no network; the seed of reconstruction B):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | **1.667** | 24.9 | **4.04** [**16.2**] | 5.58 [**22.4**] | 8.93 [35.9] | 14.37 [**57.7**] | 19.05 [76.5] | 22.34 [**89.7**] | **0.78** |
| Centre start, step 200 best | 315 | 1.655 | 26.3 | 3.29 [12.5] | 5.47 [20.8] | **9.58** [**36.4**] | **14.94** [56.8] | **20.16** [**76.6**] | 23.37 [88.9] | 0.80 |
| Grid start, step 200 best | 506 | 1.594 | 27.8 | 3.50 [12.6] | **5.61** [20.2] | 8.68 [31.2] | 14.19 [51.0] | 20.05 [72.1] | 23.98 [86.2] | 0.97 |
| Uniform grid start, step 200 best | 513 | 1.493 | **28.0** | 3.22 [11.5] | 5.00 [17.9] | 8.04 [28.7] | 13.87 [49.5] | 19.87 [70.9] | **24.20** [86.4] | 1.02 |
| Uniform grid | 538 | 1.402 | 26.3 | 2.86 [10.9] | 4.90 [18.6] | 7.97 [30.3] | 13.26 [50.3] | 17.19 [65.3] | 21.66 [82.2] | 0.99 |
| Disk 400 m | 283 | 1.571 | 24.4 | 3.65 [14.9] | 5.33 [21.8] | 8.43 [34.5] | 13.15 [53.8] | 18.26 [74.7] | 21.73 [88.9] | 0.89 |

Within θ: % of all showers [% of triggered].

Check: B on the same dumps reproduces the table above.

- Compact layouts lead with both fits; under LlhamaFit v1 the cluster is level with the disk (1.18 against 1.17).
- B beats both fits on every layout.

![Noiseless results, all tests](figures/run22_composite_noiseless.png)

Noiseless: symbolic reco B, CORSIKA 8 reco B and CORSIKA 8 LlhamaFit v1 (`scripts/paper2/plot_run22_composite.py`, parsed from this doc).

### The same layouts with Poisson counts (4 Dec)

Poisson-drawn counts (hit = a counted particle with a time); no time noise, no background; the utility's trigger
term stays on expected counts.

Symbolic scoring showers, reconstruction B (job 66046451, `tmp_rings/run22/angles_b200_poisson.npz`; *italic*: the L-BFGS layouts, job 66061778):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 1.915 | 59.0 | **2.29** [**3.9**] | 6.94 [**11.8**] | 14.37 [24.4] | 24.50 [41.5] | 34.10 [57.8] | 45.21 [76.6] | 1.44 |
| *Cluster start, after L-BFGS* | 284 | 1.893 | 59.0 | 2.28 [**3.9**] | 6.80 [11.5] | 14.21 [24.1] | 24.58 [41.7] | 34.03 [57.7] | 45.23 [76.7] | 1.44 |
| Centre start, step 200 best | 315 | 1.955 | 61.6 | 1.91 [3.1] | 7.03 [11.4] | 15.61 [25.3] | 26.87 [43.6] | 37.42 [60.7] | 48.81 [79.2] | 1.30 |
| *Centre start, after L-BFGS* | 315 | **1.973** | 61.6 | 1.97 [3.2] | **7.09** [11.5] | **15.77** [**25.6**] | **27.53** [**44.7**] | 37.77 [**61.4**] | 48.95 [**79.5**] | **1.24** |
| Grid start, step 200 best | 506 | 1.760 | 64.1 | 1.92 [3.0] | 6.34 [9.9] | 14.19 [22.1] | 25.70 [40.1] | 37.61 [58.7] | 49.83 [77.8] | 1.44 |
| *Grid start, after L-BFGS* | 506 | 1.767 | 64.1 | 1.90 [3.0] | 6.20 [9.7] | 14.14 [22.1] | 25.82 [40.3] | **38.11** [59.4] | **50.30** [78.5] | 1.44 |
| Uniform grid start, step 200 best | 513 | 1.761 | **64.3** | 1.82 [2.8] | 6.04 [9.4] | 14.36 [22.3] | 25.34 [39.4] | 36.95 [57.4] | 49.78 [77.4] | 1.51 |
| *Uniform grid start, after L-BFGS* | 513 | 1.753 | **64.3** | 1.78 [2.8] | 6.13 [9.5] | 14.19 [22.1] | 25.25 [39.3] | 36.84 [57.3] | 49.74 [77.3] | 1.53 |
| *Cluster start, after CORSIKA fine-tuning* | 297 | 1.715 | 59.7 | 1.70 [2.8] | 6.11 [10.2] | 13.99 [23.4] | 24.36 [40.8] | 34.21 [57.3] | 45.36 [75.9] | 1.46 |
| *Centre start, after CORSIKA fine-tuning* | 316 | 1.836 | 61.7 | 1.85 [3.0] | 6.35 [10.3] | 14.73 [23.9] | 26.85 [43.5] | 37.32 [60.5] | 48.71 [78.9] | 1.28 |
| *Grid start, after CORSIKA fine-tuning* | 516 | 1.501 | 64.0 | 1.22 [1.9] | 5.07 [7.9] | 12.53 [19.6] | 24.20 [37.8] | 36.14 [56.5] | 49.34 [77.1] | 1.54 |
| *Uniform grid start, after CORSIKA fine-tuning* | 515 | 1.724 | 64.1 | 1.88 [2.9] | 6.05 [9.4] | 13.74 [21.4] | 24.95 [38.9] | 36.51 [57.0] | 49.72 [77.6] | 1.54 |
| Uniform grid | 538 | 1.084 | 63.1 | 0.96 [1.5] | 3.68 [5.8] | 9.54 [15.1] | 19.55 [31.0] | 31.37 [49.7] | 46.02 [72.9] | 2.03 |
| Disk 400 m | 283 | 1.589 | 56.3 | 1.58 [2.8] | 5.77 [10.2] | 12.77 [22.7] | 22.75 [40.4] | 32.19 [57.2] | 42.91 [76.2] | 1.49 |

Within θ: % of all showers [% of triggered].

CORSIKA 8 showers, reconstruction B (job 66046453, `tmp_rings/run22/angles_b200_c8_poisson.npz`):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 1.663 | 69.4 | **3.93** [**5.7**] | **6.15** [**8.9**] | 9.76 [14.1] | 15.55 [22.4] | 23.62 [34.0] | 37.31 [53.8] | 4.37 |
| Centre start, step 200 best | 315 | **1.674** | 70.5 | 3.36 [4.8] | **6.15** [8.7] | **10.26** [**14.6**] | **16.62** [**23.6**] | **24.98** [**35.4**] | 39.10 [55.5] | **4.04** |
| Grid start, step 200 best | 506 | 1.461 | 72.1 | 3.36 [4.7] | 5.04 [7.0] | 8.65 [12.0] | 14.44 [20.0] | 24.09 [33.4] | 40.14 [55.7] | 4.17 |
| Uniform grid start, step 200 best | 513 | 1.472 | 72.3 | 3.75 [5.2] | 5.54 [7.7] | 8.54 [11.8] | 15.62 [21.6] | 24.02 [33.2] | 40.35 [**55.8**] | 4.07 |
| Uniform grid | 538 | 1.409 | **73.4** | 2.86 [3.9] | 5.22 [7.1] | 8.65 [11.8] | 14.65 [20.0] | 22.94 [31.3] | **40.67** [55.4] | 4.10 |
| Disk 400 m | 283 | 1.475 | 67.5 | 3.47 [5.1] | 5.25 [7.8] | 9.22 [13.7] | 14.44 [21.4] | 22.19 [32.9] | 35.20 [52.1] | 4.59 |

Within θ: % of all showers [% of triggered].

<span style="color:red">**CORSIKA 8 showers, LlhamaFit v1 with Poisson hits (job 66046456, `tmp_rings/run22/anac8p/`; *italic*: the L-BFGS layouts, `anac8lb/`):**</span>

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | **0.383** | 69.4 | 0.36 [0.5] | 1.25 [1.8] | 3.04 [4.4] | 7.54 [10.9] | 15.58 [22.5] | 31.24 [45.0] | 6.04 |
| *Cluster start, after L-BFGS* | 284 | 0.360 | 68.7 | **0.43** [**0.6**] | **1.32** [**1.9**] | **3.15** [**4.6**] | 7.43 [10.8] | 15.62 [22.7] | 32.06 [46.7] | 5.68 |
| Centre start, step 200 best | 315 | 0.315 | 70.7 | 0.21 [0.3] | 0.89 [1.3] | 2.72 [3.8] | 7.54 [10.7] | 16.19 [22.9] | 33.17 [46.9] | 5.52 |
| *Centre start, after L-BFGS* | 315 | 0.346 | 70.5 | 0.18 [0.3] | 1.07 [1.5] | 3.04 [4.3] | **8.18** [**11.6**] | **16.65** [**23.6**] | 33.85 [48.0] | 5.33 |
| Grid start, step 200 best | 506 | 0.258 | 72.3 | 0.21 [0.3] | 0.75 [1.0] | 2.64 [3.7] | 7.15 [9.9] | 15.55 [21.5] | 33.63 [46.5] | 5.53 |
| *Grid start, after L-BFGS* | 506 | 0.248 | 72.2 | 0.18 [0.2] | 0.86 [1.2] | 2.14 [3.0] | 6.33 [8.8] | 14.55 [20.2] | 33.45 [46.4] | 5.63 |
| Uniform grid start, step 200 best | 513 | 0.278 | **73.5** | 0.11 [0.1] | 0.89 [1.2] | 2.29 [3.1] | 6.65 [9.0] | 15.26 [20.8] | 34.95 [47.6] | 5.47 |
| *Uniform grid start, after L-BFGS* | 513 | 0.259 | 72.7 | 0.18 [0.2] | 0.82 [1.1] | 2.57 [3.5] | 6.75 [9.3] | 15.98 [22.0] | 33.49 [46.1] | 5.63 |
| *Cluster start, after CORSIKA fine-tuning* | 297 | 0.243 | 69.6 | 0.18 [0.3] | 0.75 [1.1] | 2.86 [4.1] | 7.36 [10.6] | 14.97 [21.5] | 31.06 [44.6] | 5.96 |
| *Centre start, after CORSIKA fine-tuning* | 316 | 0.304 | 70.8 | 0.18 [0.3] | 0.93 [1.3] | 2.75 [3.9] | 7.36 [10.4] | 16.58 [23.4] | 33.67 [47.6] | 5.45 |
| *Grid start, after CORSIKA fine-tuning* | 516 | 0.256 | 73.0 | 0.18 [0.2] | 0.75 [1.0] | 2.50 [3.4] | 6.58 [9.0] | 16.58 [22.7] | 33.13 [45.4] | 5.86 |
| *Uniform grid start, after CORSIKA fine-tuning* | 515 | 0.229 | 72.1 | 0.14 [0.2] | 0.64 [0.9] | 2.36 [3.3] | 7.01 [9.7] | 14.94 [20.7] | 33.42 [46.3] | 5.58 |
| Uniform grid | 538 | 0.228 | 72.9 | 0.11 [0.1] | 0.71 [1.0] | 2.64 [3.6] | 7.58 [10.4] | 16.55 [22.7] | **35.63** [**48.9**] | **5.17** |
| Disk 400 m | 283 | 0.310 | 68.3 | 0.11 [0.2] | 1.04 [1.5] | 2.93 [4.3] | 6.93 [10.1] | 14.47 [21.2] | 30.84 [45.1] | 5.89 |

Within θ: % of all showers [% of triggered].

CORSIKA 8 showers, plane fit through the Poisson hits:

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | **0.665** | 69.4 | **2.00** [**2.9**] | **2.57** [3.7] | **3.82** [**5.5**] | 5.68 [8.2] | 9.83 [14.2] | 22.62 [**32.6**] | 9.17 |
| Centre start, step 200 best | 315 | 0.623 | 70.7 | 1.72 [2.4] | 2.29 [3.2] | 3.36 [4.7] | 5.36 [7.6] | 9.94 [14.0] | 22.09 [31.2] | **8.85** |
| Grid start, step 200 best | 506 | 0.548 | 72.3 | 1.82 [2.5] | 2.29 [3.2] | 3.11 [4.3] | 5.08 [7.0] | 9.22 [12.7] | 20.98 [29.0] | 9.70 |
| Uniform grid start, step 200 best | 513 | 0.585 | **73.5** | 1.93 [2.6] | 2.43 [3.3] | 3.50 [4.8] | 4.97 [6.8] | 9.76 [13.3] | 21.87 [29.8] | 9.44 |
| Uniform grid | 538 | 0.508 | 72.9 | 1.39 [1.9] | 2.11 [2.9] | 3.18 [4.4] | **6.04** [**8.3**] | **11.22** [**15.4**] | **23.23** [31.9] | 9.37 |
| Disk 400 m | 283 | 0.608 | 68.3 | 1.93 [2.8] | **2.57** [**3.8**] | 3.47 [5.1] | 5.61 [8.2] | 9.79 [14.3] | 21.09 [30.9] | 8.97 |

Within θ: % of all showers [% of triggered].

- The trigger share roughly doubles, but the extra showers are poorly reconstructed.
- Reconstruction B: compact layouts still lead (CORSIKA: +0.19 over the disk); spread layouts level with the disk.
- Analytical fits break down (every counted hit weighted equally).

### With Poisson counts and cosmic background (4 Dec)

Poisson counts as above plus cosmic background (1,826 /m²/s, paper 2's rate) in one readout window of 1 µs or 10 µs
around the shower's earliest hit, then the kNN 2-of-3 gate (a detector is kept iff >= 2 of it and its 2 nearest
neighbours have a hit); hit = kept with a time. Symbolic: `score_layouts_angles.py COUNTING=poisson BG_NS=<ns>`
(`tmp_rings/run22/bg/sym_bg*.npz`); CORSIKA 8: `ana_fit_hits.py --poisson 7 --bg <ns>` on the noise-free dumps
(`tmp_rings/run22/bg/llhama_bg*`). *Italic*: the L-BFGS layouts.

Symbolic scoring showers, reconstruction B, background 1 µs (job 66066581):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | **1.594** | 43.1 | **2.22** [**5.1**] | **5.75** [**13.3**] | 11.19 [26.0] | 18.60 [43.2] | 26.31 [61.0] | 33.80 [78.4] | 1.30 |
| *Cluster start, after L-BFGS* | 284 | 1.555 | 43.0 | 2.16 [5.0] | 5.52 [12.8] | 11.09 [25.8] | 18.63 [43.3] | 26.25 [61.0] | 33.74 [78.5] | 1.29 |
| Centre start, step 200 best | 315 | 1.479 | 45.0 | 1.48 [3.3] | 5.03 [11.2] | 11.46 [25.5] | 20.29 [45.1] | 28.30 [62.9] | 36.09 [80.3] | **1.18** |
| *Centre start, after L-BFGS* | 315 | 1.502 | 45.0 | 1.53 [3.4] | 4.85 [10.8] | **11.78** [**26.2**] | **20.41** [**45.3**] | **28.83** [**64.0**] | 36.40 [**80.9**] | **1.18** |
| Grid start, step 200 best | 506 | 1.363 | **46.3** | 1.46 [3.2] | 4.55 [9.8] | 10.52 [22.7] | 19.36 [41.8] | 27.81 [60.1] | 36.16 [78.1] | 1.35 |
| *Grid start, after L-BFGS* | 506 | 1.313 | 45.8 | 1.46 [3.2] | 4.40 [9.6] | 10.22 [22.3] | 19.00 [41.4] | 27.78 [60.6] | 36.07 [78.7] | 1.35 |
| Uniform grid start, step 200 best | 513 | 1.377 | 46.1 | 1.34 [2.9] | 4.56 [9.9] | 10.66 [23.1] | 19.21 [41.6] | 27.96 [60.6] | 36.40 [78.9] | 1.35 |
| *Uniform grid start, after L-BFGS* | 513 | 1.367 | 46.1 | 1.33 [2.9] | 4.69 [10.2] | 10.53 [22.8] | 19.14 [41.5] | 28.08 [60.9] | **36.54** [79.3] | 1.33 |
| *Cluster start, after CORSIKA fine-tuning* | 297 | 1.387 | 43.2 | 1.66 [3.8] | 4.63 [10.7] | 10.64 [24.7] | 18.23 [42.2] | 25.99 [60.2] | 33.79 [78.3] | 1.32 |
| *Centre start, after CORSIKA fine-tuning* | 316 | 1.437 | 45.3 | 1.36 [3.0] | 4.84 [10.7] | 11.17 [24.7] | 19.49 [43.0] | 28.28 [62.4] | 36.22 [80.0] | 1.25 |
| *Grid start, after CORSIKA fine-tuning* | 516 | 1.243 | **46.3** | 1.17 [2.5] | 4.10 [8.9] | 9.88 [21.4] | 18.90 [40.8] | 27.93 [60.4] | 36.19 [78.2] | 1.36 |
| *Uniform grid start, after CORSIKA fine-tuning* | 515 | 1.397 | 46.0 | 1.41 [3.1] | 4.74 [10.3] | 10.76 [23.4] | 19.11 [41.6] | 27.83 [60.6] | 36.49 [79.4] | 1.34 |
| Uniform grid | 538 | 0.726 | 40.0 | 0.53 [1.3] | 2.14 [5.3] | 6.28 [15.7] | 13.02 [32.6] | 20.86 [52.2] | 29.59 [74.0] | 1.85 |
| Disk 400 m | 283 | 1.194 | 39.5 | 1.33 [3.4] | 4.21 [10.7] | 9.23 [23.4] | 16.95 [42.9] | 24.34 [61.6] | 31.36 [79.4] | 1.29 |

Within θ: % of all showers [% of triggered].

Symbolic scoring showers, reconstruction B, background 10 µs (job 66066585):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | **0.954** | 47.8 | **1.34** [**2.8**] | **3.44** [**7.2**] | 6.89 [14.4] | 11.26 [23.6] | 15.75 [33.0] | 20.53 [43.0] | 8.69 |
| *Cluster start, after L-BFGS* | 284 | 0.934 | 47.7 | 1.31 [2.7] | 3.29 [6.9] | 6.88 [14.4] | 11.31 [23.7] | 15.66 [32.8] | 20.49 [43.0] | 8.67 |
| Centre start, step 200 best | 315 | 0.870 | 49.7 | 0.96 [1.9] | 2.99 [6.0] | 6.93 [13.9] | 12.45 [25.0] | 17.34 [34.9] | 22.90 [46.0] | 6.89 |
| *Centre start, after L-BFGS* | 315 | 0.928 | 49.7 | 0.98 [2.0] | 3.12 [6.3] | **7.28** [**14.7**] | **12.72** [**25.6**] | 17.76 [**35.8**] | 23.04 [**46.4**] | **6.63** |
| Grid start, step 200 best | 506 | 0.876 | **51.8** | 0.96 [1.8] | 3.02 [5.8] | 6.65 [12.8] | 12.03 [23.2] | 17.48 [33.7] | 23.58 [45.5] | 7.12 |
| *Grid start, after L-BFGS* | 506 | 0.842 | 51.1 | 0.88 [1.7] | 2.81 [5.5] | 6.48 [12.7] | 11.64 [22.8] | 17.30 [33.9] | 23.21 [45.4] | 7.32 |
| Uniform grid start, step 200 best | 513 | 0.904 | **51.8** | 0.93 [1.8] | 3.07 [5.9] | 7.11 [13.7] | 12.43 [24.0] | **17.87** [34.5] | 23.91 [46.2] | 6.86 |
| *Uniform grid start, after L-BFGS* | 513 | 0.894 | **51.8** | 0.92 [1.8] | 3.14 [6.1] | 6.94 [13.4] | 12.39 [23.9] | 17.86 [34.5] | **23.98** [46.3] | 6.94 |
| *Cluster start, after CORSIKA fine-tuning* | 297 | 0.812 | 48.2 | 0.96 [2.0] | 2.79 [5.8] | 6.22 [12.9] | 10.81 [22.4] | 15.60 [32.3] | 21.34 [44.2] | 8.09 |
| *Centre start, after CORSIKA fine-tuning* | 316 | 0.877 | 49.9 | 0.87 [1.7] | 2.92 [5.9] | 6.93 [13.9] | 12.16 [24.4] | 17.37 [34.8] | 22.85 [45.8] | 7.16 |
| *Grid start, after CORSIKA fine-tuning* | 516 | 0.779 | 51.4 | 0.73 [1.4] | 2.53 [4.9] | 6.17 [12.0] | 12.00 [23.3] | 17.81 [34.6] | 23.46 [45.6] | 6.93 |
| *Uniform grid start, after CORSIKA fine-tuning* | 515 | 0.916 | 51.1 | 0.87 [1.7] | 3.20 [6.3] | 6.97 [13.7] | 12.02 [23.5] | 17.38 [34.0] | 23.56 [46.2] | 6.84 |
| Uniform grid | 538 | 0.442 | 46.3 | 0.29 [0.6] | 1.41 [3.0] | 3.81 [8.2] | 7.91 [17.1] | 12.95 [28.0] | 18.86 [40.7] | 9.76 |
| Disk 400 m | 283 | 0.683 | 44.1 | 0.75 [1.7] | 2.33 [5.3] | 5.26 [11.9] | 9.79 [22.2] | 14.23 [32.2] | 19.23 [43.6] | 7.81 |

Within θ: % of all showers [% of triggered].

CORSIKA 8 showers, LlhamaFit v1, background 1 µs (job 66066587):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 0.370 | 38.3 | 0.36 [0.9] | 1.07 [2.8] | 3.15 [8.2] | 6.61 [17.3] | 11.90 [31.1] | 20.55 [53.6] | 4.32 |
| *Cluster start, after L-BFGS* | 284 | **0.372** | 38.8 | **0.43** [**1.1**] | **1.11** [**2.9**] | **3.22** [**8.3**] | 6.22 [16.0] | 11.90 [30.7] | 20.59 [53.0] | 4.36 |
| Centre start, step 200 best | 315 | 0.301 | 39.9 | 0.21 [0.5] | 0.79 [2.0] | 2.82 [7.1] | 6.58 [16.5] | **12.47** [**31.3**] | **21.98** [55.1] | **4.01** |
| *Centre start, after L-BFGS* | 315 | 0.341 | 38.8 | 0.25 [0.6] | **1.11** [**2.9**] | 2.79 [7.2] | **6.75** [**17.4**] | 11.90 [30.7] | 21.41 [55.2] | 4.03 |
| Grid start, step 200 best | 506 | 0.260 | **41.1** | 0.18 [0.4] | 0.79 [1.9] | 1.93 [4.7] | 5.79 [14.1] | 10.61 [25.8] | 20.12 [49.0] | 5.17 |
| *Grid start, after L-BFGS* | 506 | 0.239 | 40.2 | 0.07 [0.2] | 0.89 [2.2] | 2.18 [5.4] | 5.72 [14.2] | 11.47 [28.6] | 20.87 [52.0] | 4.57 |
| Uniform grid start, step 200 best | 513 | 0.270 | 40.6 | 0.14 [0.4] | 0.89 [2.2] | 2.25 [5.5] | 5.47 [13.5] | 11.19 [27.5] | 20.84 [51.3] | 4.81 |
| *Uniform grid start, after L-BFGS* | 513 | 0.239 | 40.9 | 0.11 [0.3] | 0.71 [1.7] | 2.47 [6.0] | 5.75 [14.1] | 11.12 [27.2] | 20.91 [51.1] | 4.85 |
| *Cluster start, after CORSIKA fine-tuning* | 297 | 0.331 | 38.0 | 0.36 [0.9] | 1.00 [2.6] | 2.54 [6.7] | 5.58 [14.7] | 11.69 [30.7] | 20.55 [54.0] | 4.27 |
| *Centre start, after CORSIKA fine-tuning* | 316 | 0.305 | 39.2 | 0.07 [0.2] | 0.89 [2.3] | 2.64 [6.8] | 6.43 [16.4] | 11.76 [30.0] | 20.48 [52.3] | 4.62 |
| *Grid start, after CORSIKA fine-tuning* | 516 | 0.244 | 40.7 | 0.11 [0.3] | 0.57 [1.4] | 2.32 [5.7] | 5.33 [13.1] | 11.01 [27.0] | 20.30 [49.8] | 5.04 |
| *Uniform grid start, after CORSIKA fine-tuning* | 515 | 0.226 | 40.6 | 0.11 [0.3] | 0.64 [1.6] | 2.14 [5.3] | 6.15 [15.1] | 12.04 [29.7] | 21.52 [53.0] | 4.35 |
| Uniform grid | 538 | 0.248 | 35.3 | 0.18 [0.5] | 0.68 [1.9] | 2.54 [7.2] | 5.47 [15.5] | 10.36 [29.4] | 19.69 [**55.8**] | 4.19 |
| Disk 400 m | 283 | 0.230 | 34.8 | 0.11 [0.3] | 0.61 [1.7] | 2.29 [6.6] | 5.33 [15.3] | 10.04 [28.8] | 18.30 [52.5] | 4.58 |

Within θ: % of all showers [% of triggered].

CORSIKA 8 showers, LlhamaFit v1, background 10 µs (job 66066587):

| Layout | rms radius [m] | Utility | Triggered [%] | Within 0.1 deg [%] | 0.25 deg | 0.5 deg | 1 deg | 2 deg | 5 deg | Median angle of triggered [deg] |
|---|---|---|---|---|---|---|---|---|---|---|
| Cluster start, step 200 best | 284 | 0.129 | 46.5 | **0.21** [**0.5**] | 0.29 [0.6] | 1.22 [2.6] | 2.79 [6.0] | 5.40 [11.6] | 9.47 [20.4] | 35.76 |
| *Cluster start, after L-BFGS* | 284 | **0.157** | 46.5 | 0.14 [0.3] | 0.43 [0.9] | **1.43** [**3.1**] | 2.97 [6.4] | 5.36 [11.5] | 9.40 [20.2] | 38.14 |
| Centre start, step 200 best | 315 | 0.085 | 48.0 | 0.04 [0.1] | 0.21 [0.4] | 0.96 [2.0] | 2.50 [5.2] | 5.61 [11.7] | 10.65 [22.2] | 34.18 |
| *Centre start, after L-BFGS* | 315 | 0.132 | 47.6 | 0.14 [0.3] | 0.32 [0.7] | 1.36 [2.9] | **3.15** [**6.6**] | 5.90 [12.4] | 10.76 [22.6] | 33.76 |
| Grid start, step 200 best | 506 | 0.140 | 49.2 | 0.18 [0.4] | 0.43 [0.9] | 1.18 [2.4] | 2.75 [5.6] | 5.75 [11.7] | 10.69 [21.7] | 30.93 |
| *Grid start, after L-BFGS* | 506 | 0.090 | 47.8 | 0.00 [0.0] | 0.18 [0.4] | 1.25 [2.6] | 2.79 [5.8] | 5.54 [11.6] | 10.69 [22.3] | 29.54 |
| Uniform grid start, step 200 best | 513 | 0.110 | 49.7 | 0.14 [0.3] | 0.43 [0.9] | 0.93 [1.9] | 2.47 [5.0] | 5.08 [10.2] | 10.36 [20.8] | 34.06 |
| *Uniform grid start, after L-BFGS* | 513 | 0.110 | **49.8** | 0.00 [0.0] | 0.25 [0.5] | 1.14 [2.3] | 2.64 [5.3] | 5.47 [11.0] | 10.90 [21.9] | 31.09 |
| *Cluster start, after CORSIKA fine-tuning* | 297 | 0.111 | 47.2 | 0.07 [0.2] | 0.39 [0.8] | 1.00 [2.1] | 2.50 [5.3] | 5.04 [10.7] | 9.47 [20.0] | 38.21 |
| *Centre start, after CORSIKA fine-tuning* | 316 | 0.111 | 46.7 | 0.07 [0.2] | 0.39 [0.8] | 0.93 [2.0] | 2.79 [6.0] | 5.15 [11.0] | 10.36 [22.2] | 33.71 |
| *Grid start, after CORSIKA fine-tuning* | 516 | 0.153 | 49.6 | 0.07 [0.1] | 0.43 [0.9] | 1.22 [2.4] | 2.82 [5.7] | 5.79 [11.7] | **11.33** [22.8] | 31.91 |
| *Uniform grid start, after CORSIKA fine-tuning* | 515 | 0.126 | 48.7 | 0.18 [0.4] | **0.54** [**1.1**] | 1.00 [2.1] | 3.07 [6.3] | **6.08** [**12.5**] | 11.19 [**23.0**] | 32.52 |
| Uniform grid | 538 | 0.081 | 46.2 | 0.00 [0.0] | 0.25 [0.5] | 0.68 [1.5] | 2.43 [5.3] | 4.72 [10.2] | 10.19 [22.0] | **28.55** |
| Disk 400 m | 283 | 0.095 | 43.9 | 0.11 [0.2] | 0.25 [0.6] | 0.86 [2.0] | 2.18 [5.0] | 4.65 [10.6] | 9.08 [20.7] | 40.79 |

Within θ: % of all showers [% of triggered].

- Reconstruction B: the optimized layouts keep their lead over the disk and the uniform grid at both windows (1 µs:
  1.31-1.59 against 1.19 and 0.73; 10 µs: 0.84-0.95 against 0.68 and 0.44); the cluster start stays first.
- The gate removes isolated hits, so the trigger share falls below the Poisson-only value (symbolic 56-64 % ->
  40-46 % at 1 µs); at 10 µs background hits ruin the timing (median error of the triggered 7-10°).
- LlhamaFit v1 (utility error about ±0.06): at 1 µs the compact layouts lead (0.30-0.37 against 0.23 disk, 0.25
  uniform grid, 0.24-0.27 spread); at 10 µs all layouts are within the error (0.08-0.16).
- L-BFGS against step 200: within ±0.06 everywhere.

![Noisy results, all tests](figures/run22_composite_noisy.png)

Noisy: symbolic reco B and CORSIKA 8 LlhamaFit v1, Poisson and + 1 / 10 µs background; hatched: the same run after L-BFGS.

### CORSIKA 8 fine-tuning (4-5 Dec)

The four runs continued for 100 Adam steps (limiter on) on CORSIKA 8 training showers (`run22_submit.sh bc8`, `--pool
c8`: 30,000 of the 58,643 training showers within 3° of a tau, read in place; disjoint from the 2,798 test showers),
from each run's last step-200 layout, fresh optimizer, new `_c8ft` folders. Held-out CORSIKA training showers (4,096):
cluster 2.03 -> 2.07, centre 2.17 -> 2.25, grid 2.01 -> 2.02, uniform grid 2.05 -> 2.09; 1-4 reverts each.
*Italic* rows "after CORSIKA fine-tuning" in the six noisy tables above (symbolic reco B and CORSIKA LlhamaFit v1).

![Step 200 against CORSIKA fine-tuning, noisy tests](figures/run22_composite_c8ft.png)

Cross-hatched: the same run after CORSIKA fine-tuning.

- Fine-tuning gains nothing on the noisy tests: the fine-tuned layouts are level with or below their step-200 layouts
  (symbolic Poisson: cluster 1.92 -> 1.72; CORSIKA LlhamaFit Poisson: cluster 0.38 -> 0.24), most at 0.1-0.25°.

## Soft edge on the fixed layouts

Hard against soft (±5 m) kernel edge, reconstruction B, first-choice utility (`tmp_rings/run22/util_{sym,c8}_w{0,5}.json`):
the utility changes by under 2 %, no rank change on CORSIKA 8.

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

## Utility

The first-choice utility (Poisson trigger probability × reward at 1°) ranks by coverage. Chosen (user, 2 Dec):
>= 3 hits × reward at 0.25° (`TRIG_MODE=step`, `TRIG_THETA=0.25`, `TRIG_WIDTH=0.1`, lambda 0); the tables use a
hard 3-hit count (`tmp_rings/run22/util_alt.py`).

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
