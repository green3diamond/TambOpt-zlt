# Plan (3 Dec): limit the outward drift in the backpropagation optimizer (run 22)

Status (3 Dec, later): steps 1 to 5 done, results in `docs/10_recon-decision-run22.md`, "Drift limiter: gate and
100-step tests". Deviations from the plan below: the gate was run at the step-50 cluster only and was not passed as
defined (the outward push is cancelled, not reversed), and the test runs were started anyway at the user's request;
the boundary term lives in `scripts/04_optimize_lbfgs_kernel.py` (no separate `hit_boundary.py`); it costs about
70 s per step, not 20 %; the toy single-shower check and the separate 20-step revert test were skipped (a 3-step
smoke test with a large step size showed the reverts). Open: 400-step runs.

## Context
Run 22 (reconstruction B, nearest-point kernel, per-shower clipping) was stopped at step 275. From the centre start the
utility peaked at 2.05 (step 50, compact cluster, rms radius 253 m) and then fell to 1.80 while the layout spread; the
grid start stayed flat near 1.45-1.50. Aim: keep backpropagation, no smooth 8-neighbour kernel, and stop the drift to
a uniform spread.

Measured on 3 Dec from the existing per-shower gradient files at the step-50 layout
(`tmp_rings/run22/ps025_best50_{A,B}.npz`, two batches of 5,120 showers):
- The outward push comes from the gradient through the plane fit: expansion cosine +0.23 / +0.22 (two batches); with
  the fit's gradient removed it is +0.01 / +0.03. The trigger-only gradient is noise.
- The gradient predicts a GAIN of about +1.1 to +1.5 utility per unit of scale (about +0.12 for a 10 % larger layout),
  while the run LOST utility as it expanded.
- While spreading, the trigger share rose (33 -> 36 %) and the share of triggered showers within 0.25 deg fell
  (21 -> 16.5 %). Share within 0.25 deg by number of hits: 3 hits 12 %, 4-5 hits 23 %, 6-10 hits 29 %,
  11-20 hits 24 %, more than 20 hits 14 %.

Diagnosis to be confirmed in step 1: backpropagation sees the gain of a longer baseline at fixed hits, but not the
cost of a detector losing its hit, because a detector's signal is constant inside a shower ring's cell (a jump has no
derivative). Making the hit weight "soft" in the backward pass does not repair this: for a hit already in the fit the
first-order sensitivity to its weight is about zero on average (the fit's weights are near-optimal), so the cost of
losing a hit only shows as a finite difference.

## Approach
1. **Measure the truth first (forward passes only).** New `scripts/paper2/scale_scan.py`: scale a layout about its
   centroid by 0.8 ... 1.2 (0.98 and 1.02 included), project to the mountain, score on the 10,240 scoring showers with
   run 22's kernel, reconstruction and utility, recording per shower the utility, trigger value, angle and hit set.
   Output per layout: utility, trigger share, share within 0.25 deg and hits per triggered shower against scale; the
   true slope at scale 1; and its split into showers whose hit set is unchanged and showers whose hit set changed.
   Layouts: step-50 cluster first (reduced version, run on 3 Dec, job 65789615); the centre run at step 275 (spread)
   and the uniform grid start only if step 4 needs them.
   Check: the unchanged-hit-set part should match the backpropagation prediction, and the changed-hit-set part should
   be the negative remainder. If not, stop and report: the diagnosis is wrong and steps 3-4 do not apply.
   **Result (3 Dec, doc 10, "Scale scan"):** the measured slope over +-5 % and +-10 % is about -0.75 per unit of
   scale, backpropagation gives +0.50 on the same showers; the loss sits in showers whose hit set changed. The utility
   is rough at the metre scale (neighbouring scales differ by +-0.03), and almost no shower keeps identical signals
   even at +-0.1 %, so backpropagation's part could not be isolated. Consequences: the gate of step 4 compares with
   the +-5 % and +-10 % slopes only, the 5 m window is dropped, and the revert tolerance of step 2 is 0.1.
2. **Safeguard in the optimizer: revert to best** (`--plateau-revert`, about 15 lines in the scoring block of
   `scripts/04_optimize_lbfgs_kernel.py`). At a scoring point, if the scoring-set utility is below the best by more
   than the tolerance: restore the best layout, reset Adam's moments, halve the step size. This bounds the damage
   whatever the gradient does; it reuses `best_x`, `best_y` and the plateau schedule.
3. **Add the missing cost to the gradient: a hit-boundary term** (`--hit-boundary <b metres>`, default off).
   - For every shower, read each detector's signal also at its distance from the shower axis minus and plus b
     (same depth, same position): new optional `rho_shift` in `GetCounts_planeaware` / `compute_labels_batch` /
     `BatchKernel`, default 0 = unchanged.
   - Candidates: detectors whose hit status (count >= 1 and timed) differs between the two shifted readings.
   - For each candidate, run reconstruction B and the utility twice on that shower with only this detector's signal
     swapped (reading at minus b, reading at plus b); the difference divided by 2b is the utility's slope with
     respect to that detector's axis distance. No gradients are needed for these passes, and B sees only normal
     hard-hit inputs.
   - Backpropagation carries that slope from the axis distance to the detector position (`detectors_in_frames`), and
     the result is added to the clipped gradient in `pool_utility_clipped`. The term is bounded (utility per shower
     is between 0 and 1), so it is not clipped.
   - This is the exact gradient of the utility with each detector's signal averaged over +-b along the shower
     radius; the forward pass, the scores and B are untouched. It uses forward differences only for detectors at a
     hit boundary, a few per shower. Expected cost: about +20 % per step (estimate, not measured).
   - New `scripts/paper2/hit_boundary.py` holds the term once, used by the optimizer and by the gradient harness.
4. **Gate before any optimization** (gpu_test): `scripts/paper2/grad_per_shower.py --boundary 10,20` stores the
   boundary term for two batches of 5,120 showers at the three layouts of step 1. Pass if, at all three layouts, the
   predicted slope along scale (backpropagation + boundary term) has the sign of the measured slope and is within a
   factor 2, and the two batches agree no worse than now. b is chosen here. Report and wait for a go.
5. **Short test runs after the go** (100 steps, scoring every 10 steps, gpu_requeue chains, notifier job): starts
   from the step-50 cluster, the grid and the centre, with steps 2 and 3 on. Pass: the utility holds at 2.05 or rises
   from the cluster, and rises from the grid. Then decide on 400-step runs.
6. **Document**: findings, the two limiters and the gate results in `docs/10_recon-decision-run22.md`; commit and
   push `run22-recon-b`.

Fallback if the gate of step 4 fails: keep step 2 and add a scale search at scoring points (score the layout at 0.9,
0.95, 1.05, 1.1 of its size and adopt the best), which fixes the drift along the overall size only.

## Files
- New: `scripts/paper2/scale_scan.py`, `scripts/paper2/hit_boundary.py`.
- Changed: `modules/showers/kernel.py` (`rho_shift`), `modules/data/dataset_builder.py` (`compute_labels_batch`
  passes it), `scripts/04_optimize_lbfgs_kernel.py` (`BatchKernel` argument, `--plateau-revert`, `--hit-boundary`,
  call in `pool_utility_clipped`), `scripts/paper2/grad_per_shower.py` (`--boundary`), `slurm/run22_submit.sh`
  (test mode with a layout file as start), `docs/10_recon-decision-run22.md`.
- Reused: `MainPool`, `init_layout` (accepts a layout file), `project_to_mountain_ne`, `pool_utility(collect=...)`,
  `objective.LAST["u"]`, the `Rec` recorder of `grad_per_shower.py`, `VariantRecon.bind`, `tmp_rings/run22/pershower.sh`,
  existing files `ps025_{grid,center,best50}_{A,B}.npz` and `center_best50.pt`.
- Untouched: reconstruction B, the nearest-point forward values, the scoring.

## Compute covered by this plan
gpu_test only, until the go of step 4: one scale-scan job (about 15 min), two per-shower jobs at the step-275 layout
(about 20 min each), one boundary-term job per layout (a few minutes each). Nothing on gpu_requeue before the go.

## Verification
- `rho_shift = 0` reproduces the current kernel output bit for bit; a run without the new flags reproduces a run 22
  step (same `[clip]` line).
- Boundary term on a toy case: one shower, one detector moved across a hit boundary; the term's sign and size match
  the utility difference of two real forward passes.
- Step 1's check and step 4's gate, as above.
- Revert: a 20-step test with a deliberately large step size shows `[revert]` lines and a scoring-set utility that
  never ends below the best.
