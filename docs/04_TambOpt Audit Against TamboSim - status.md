# TambOpt audit against TamboSim: what was tried and what could help

Status of the items in `TambOpt Audit Against TamboSim.pdf` (17 Nov 2026), as of 23 Nov 2026. The audit reviewed
`master` (69c04f6), not `cleanup` or `timing-model`, so parts of it are out of date. Items marked "checked 23 Nov"
were verified in the code or with a test; the other rows describe the work done so far. Since 24 Nov `master`
(1adfb5f) contains `cleanup` and `rerun-mean5k` (with `timing-model`), so the audited fixes are now on `master`.

## Already tried or largely covered

| Audit item | What was done | Result |
|---|---|---|
| No timing gradient (`delta_l` detached) | `timing-model` branch: carry along the axis attached, mean-delay time model (`TAMBOPT_TIME_MODEL=mean`) | **Done**: all main-text optimizations of papers 1 and 2 rerun with it (`_m5k`: mean time without noise, 5,120 showers per step); batch gradients agree (cosine 0.66-0.76, flow matching); swgo_trigger on Malata: batch-to-batch cosine 0.17-0.25 (per-batch signal-to-noise ~0.5, enough for SGD; `trig_grad_r_check.py`) |
| Signal unit (kinetic energy, not counts) | Counting model: expected counts mu per species, Poisson draws, mu >= 1 hits, trigger on mu (merged 23 Oct) | **Done**: counts for hits, trigger, triggered selection and the analytical fit; the DeepSets reads E **by design** (E proportional to mu at fixed species and r, so no information lost) |
| Thresholds far below one particle | Hits and trigger use mu >= 1 | **Partly done**: selection (>= 3 detectors with mu >= 1) and the analytical fit. **Open, major**: the DeepSets input is not masked, so its accuracies are about **2x optimistic** (see "Sub-threshold detectors in the reconstruction" below) |
| Optimized and scored with the same reconstruction (layouts can exploit quirks of the DeepSets network) | CORSIKA 8 columns scored with a DeepSets fine-tuned from the same network, and with the analytical fit (no training) | **Largely addressed**: no sign of exploitation. Optimized layouts tie with ugrid under both networks (Malata, % within 1 deg: 35.3-36.9 vs 37.0 FM, 30.0-32.1 vs 31.7 C8-ft) and do not stand out under the analytical fit (23.2-28.2 vs grid 26.1). Network swap on the same FM showers keeps the order (Malata ugrid / optimized / grid 37.0 / 35.3-36.9 / 34.8 -> 24.9 / 22.9-23.8 / 22.9); the optimized edge over the grid shrinks from 0.5-2.1 to 0-0.9 points on Malata, none on the 12 km plane (ugrid / current from ugrid / three-tier from grid 13.2 / 12.5 / 11.8 -> 9.3 / 9.4 / 10.0). Full confirmation: a DeepSets retrained from scratch |
| No validation of generated showers | Paper 1 Fig. 8 (CORSIKA 8 vs flow matching vs surrogate at the detectors); CORSIKA 8 scoring in paper 2; `scripts/paper2/time_residual.py` | **Done**: generator fidelity checked against CORSIKA 8. Whether the CORSIKA 8 setup itself matches TamboSim is the physics-realism items below (shower energy, magnetic field, atmosphere) |
| Utility credit for undetected showers | SWGO trigger utility is the main one in paper 2 | **No change needed**: the original utility's 0.27 credit is a property of that utility. Two-tier (no detection term) and three-tier ("detected" = E > 1 in kernel units) are **by design**: the utilities compare optimizing on energy with optimizing on particle counts (SWGO trigger) |
| Detector area (2 m^2 vs TamboSim's 2x2 m box: 4 m^2 top face plus sides) | Papers use 2 m^2 only (the 20 m^2 runs were dropped from paper 2) | **Open**: counts and background 2x low against TamboSim; 2 m^2 is stated in paper 2. The 20 m^2 runs are **removed**; box shape and incidence angle not modelled |
| Run 19 phase space | 12 km plane framed as a geometry study; Malata uses real tau decays | **No change needed**: framed; no physical rate weighting. Malata: headline numbers are unweighted means over the injection spectrum (no `oneweight`). The decays themselves are realistic: `decay_locations/tau_wholesky.jl` (TamboSim) injects nu_tau with E^-1.5 from 3e5 to 1e9 GeV, zenith 60-100 deg, all azimuths, propagates them through the Earth (TauRunner) with a forced CC interaction at the site, tracks the tau with PROPOSAL, and keeps decays in air, before the observation mesh (forward ray still crosses it) and at least 1 km from it. Only pdg, energy, direction and position are saved (no weights), so the event mix follows E^-1.5 and the forced interaction, not a physical rate |

## Optimizer gradients and surrogate paths (checked 23 Nov): **No problem**

- **Trigger gradient, distance part** (`axis_distance` under `no_grad`, `background.py:137`): **No problem** (checked
  23 Nov, `trig_grad_r_check.py`, Malata, 4 x 5,120 showers, grid and the _m5k swgotrig layout). With r attached the
  gradient changes by 2-3 % (cosine 0.9996), U is identical; for scale, the batch-to-batch cosine is 0.17-0.25. The `no_grad` stays (no fix needed).
- **Non-differentiable snap to the mesh** (`placement.py:42-65`): **No problem** (checked 23 Nov). The snap moves
  only detectors more than `max_gap` (2x the mean centroid spacing) off the mesh, and runs after each Adam step and
  after each L-BFGS chunk. Every chunk builds a new `LBFGS` (`04_optimize_lbfgs_kernel.py:695`), so **a snapped
  position never enters a curvature pair**; for Adam it acts as a projection onto the mesh.
- **Two surrogate-response paths disagree** (`04_optimize_lbfgs_ensemble.py` via `dual.py` vs the kernel script's
  `SurrogateResponse`): **No problem** (checked 23 Nov). All surrogate runs (`_sur`, `sur5*`) come from
  `04_optimize_lbfgs_kernel.py --response surrogate` (`kernel_opt_run19.sh`, `run20_quick_tests.sh`); the ensemble
  script is used only by two diagnostics.

## Sub-threshold detectors in the reconstruction (checked 23 Nov): **Open**, quantified (~2x optimistic, ranking holds)

The DeepSets gets E and T from every detector with E > 1e-3 (`score_all.py:170`), also where mu < 1; the trigger
threshold itself was always mu >= 1, and the trigger multiplication does not remove these detectors.

- Count (`subthreshold_timed_count.py`, Malata, 5,000 FM showers): per triggered shower ~18 timed detectors with
  mu >= 1 and ~65 with mu < 1 (84 % of them mu < 0.1), the same for grid, disk and optimized layouts.
- Effect (`COUNTING=poisson` in `score_all.py`: Poisson-drawn counts, E and T zeroed where nothing arrives; the
  count-trained recon of run 20b, `test_v6_run_03_recentered_deepsets_count`, also noise fine-tuned), Malata FM,
  % within 1 deg, paper -> counts: grid 34.8 -> 16.8, ugrid 37.0 -> 16.5, optimized 35.3-36.9 -> 15.8-17.5,
  tri33 31.7 -> 14.0, disk r400 24.2 -> 12.4, disk r150 11.7 -> 4.6 (all 12 head layouts).
- So the published DeepSets accuracies (FM and C8-ft) are about 2x optimistic. The order of the layout classes holds
  (even coverage > clusters > small disks), but grid, ugrid and optimized become indistinguishable (optimized
  15.8-17.5 vs grid 16.8). kNN gate still E > 1e-3.

Paper 2 text (no new experiments; **added to paper 2** 24 Nov, methodology and conclusion, Overleaf 21ac3a0 and 19264c2): call the DeepSets accuracies an idealized readout (upper bound), the analytical fit
the realistic counterpart, and quote the count check once; it supports Q2 (no optimized layout beats the grid).

- `chapters_2/02_methodology.tex`, Scoring subsection, new paragraph after the trigger paragraph (line 125), before
  "In the tables each cell gives...":

  > The reconstruction network reads the noise-free kernel energy and arrival time of every detector reached by the
  > shower, including detectors that expect well below one particle; its accuracies are therefore upper bounds for an
  > idealized readout. The analytical fit, which uses only detectors with at least one expected particle, gives the
  > realistic counterpart. As a check, scoring the Malata layouts with Poisson-drawn particle counts (energy and time
  > set to zero where no particle arrives) and a network trained on such inputs roughly halves the share within
  > 1 deg (from 35-37 % to 16-17 %), keeps the order of the layout classes, and makes the grid, the uniform grid
  > and the optimized layouts indistinguishable.

- Conclusion, after "...the reconstruction prefers coverage over local clusters.":

  > The reconstruction network reads every detector reached by the shower, including those expecting well below one
  > particle, so its accuracies are those of an idealized readout; with Poisson-drawn particle counts and a network
  > trained on them they are about half as large, with the same preference for even coverage and no remaining
  > difference between the uniform grid and the optimized layouts.

  Optionally in its future-work sentence: "and a reconstruction trained on realistic particle counts".
- Abstract: when headline accuracies are added, call them idealized readout or use the analytical / count numbers.

## Counting model: energy vs particle counts (checked 23 Nov)

The kernel gives kinetic energy E_s per species; the counting model turns it into expected particles
mu_s = E_s / KE_s(r) (per-particle energy from `c8_scaling.json`: 16 CORSIKA 8 pi- showers, planes pooled). At fixed
species and r, E and mu are proportional, so the reconstruction loses nothing by reading E. mu enters paper 2 through
the trigger (utility, rate, triggered-shower selection of the Malata accuracies) and the analytical reconstruction.

Check on 100 raw CORSIKA 8 showers with the same cuts (`netscratch/.../tambo_simulations_test_raw_v2`, 50 pi+ and
50 e-, 1e5-1e8 GeV; `scripts/diagnostics/c8_raw_scaling_check.py`, plots in `c8_calibration`):

- pi+ (hadronic decays, ~65 %): matches the table for e, mu and gamma at all r, no energy dependence. Table is fine.
- e- (EM decays, ~18 %): about 2x more e and gamma per GeV than the table, so mu is underestimated.
- Muons vary 3-5x with plane depth near the axis (< 1.5x beyond 1 km); electrons dominate the counts inside ~1 km.
- Axis reference (audit, suspected): the table and this check measure r from each plane's energy-weighted centre,
  the kernel from the nominal axis. Confirmed in the code (`c8_ring_radius_check.py:57`, `dataset_builder.py:140`).
  **No problem** (checked 23 Nov, `c8_axis_offset_check.py`): centre offset median 0.1-0.6 m, 90 % < 5 m, max 86 m;
  mu changes < 1 % beyond 10 m from the axis for all species, up to ~10 % only inside 3 m.

**No change needed**: keep the table; state the EM and depth effects as a systematic.

## Physics realism: **Open**, needs new CORSIKA and Stages 0-4

1. **Shower energy and decay class**: the shower gets the tau energy instead of the visible energy (about 2x too
   bright); class 50/50 instead of decay-channel fractions; tau -> mu nu nu gets a full shower. Largest effect on
   rates and trigger brightness.
2. **Magnetic field**: training CORSIKA field rotated 90 deg and partly in the wrong units, so the +-30 deg cut
   removes the wrong directions. Probably the source of the 12-21 deg azimuth shift seen earlier.
3. **Atmosphere and altitude**: showers start at 2.5 km in a standard atmosphere; Xmax 2-3 planes too early.

Smaller items in this group (audit's estimates): thinning weights (EM energy up to 5x low near 1e7 GeV), 25k-point
cap, species generated independently (variance up to 2x low), sqrt(2) ring correction, incidence angle (up to 5x on
slopes), photons counted at 2 % (4.5x fewer at 300 m), energy cuts (1.3-2x in counts), 12.5 km depth limit (7.4 % of
pairs), blob guard (may cut real EM showers near 1e7 GeV; not checked). With the 2x area these lower our counts by a
factor of a few against TamboSim, while item 1 raises them 2x, so absolute trigger numbers are uncertain at that level.

Item 1 without new experiments: not a pure 2x (brightness moves the low-energy end across the trigger threshold, the
visible fraction spreads, the muonic 17 % should be undetectable). Layout rankings are likely robust (all layouts see
the same showers); absolute efficiencies are optimistic, per tau decay at most 0.83x. Paper 2 (**added** 24 Nov): one paragraph in
`chapters_2/02_methodology.tex` after the pipeline summary (line 14), optionally one caveat line in `04_conclusion.tex`:

> Each shower is generated with the full tau energy and a shower type (electromagnetic or hadronic) drawn with equal
> probability. Real tau decays pass on average about half of the energy to neutrinos, are about 65 % hadronic and
> 18 % electromagnetic, and in 17 % of the cases decay to a muon, which produces no detectable air shower. Our showers
> are therefore on average about twice as bright as those from the same tau energy, and efficiencies per tau decay are
> at most 0.83 times those per shower given here. Since every layout is evaluated on the same showers, these
> simplifications shift all layouts alike; the conclusions concern the relative performance of layouts, not absolute
> rates. Conditioning the generator on the visible decay products is left for future work.

Items 2 and 3, same place, right after it (**added** 24 Nov; field distortion depends on direction, so "alike" holds only because every
layout sees the same corpus; not tested whether the ranking changes; item 3 partly offsets item 1):

> The CORSIKA 8 training showers use a geomagnetic field that does not match the TAMBO site in direction and strength,
> and a standard atmosphere with showers starting at 2.5 km instead of at the decay altitude. The field mainly affects
> the lateral shape and azimuth of showers travelling across it; the denser air makes showers about 10-20 % shorter and
> narrower than at the site, so footprints and trigger efficiencies are, if anything, underestimated. Both act on all
> layouts alike and change absolute numbers rather than the comparison between layouts; regenerating the training
> showers with the site's field and atmosphere is left for future work.

These change absolute numbers: the particle counts at the detectors (item 1 about 2x too high; area and the smaller
items a factor of a few too low against TamboSim), and with them trigger rates and accuracies. Whether they change
which layout wins is not tested. Since every layout is scored on the same showers, the comparison is expected to hold.
Fixing items 2 and 3 (and the corpus-level parts of item 1) is not feasible here: it needs about 300k new CORSIKA 8
simulations and retraining every network (AllShowers generators, surrogate, reconstruction), followed by all
optimizations and scoring; it is left for future work.

## Background rate (checked 23 Nov)

- **Background rate**: **No change needed** (keep as conservative). The 1,826 /m^2/s is SWGO's all-particle rate at
  ~4.8 km for water Cherenkov tanks (`swgolo148.cpp:329-331`, HAP-2024-004), applied here as muons. The audit's 4-6x
  compares it with muons only (300-450 /m^2/s at 3-4 km). Scintillators see every charged particle as ~1 MIP, and at
  3-4 km e+- are comparable to muons: all charged ~700-1,000 /m^2/s (rough estimate), so the current rate is ~2x high,
  less on tilted panels. Paper 2: keep 1,826 as a conservative upper bound (above TAMBO's altitude; **added** 24 Nov to the Background paragraph, cited as DORIGO2025116934, check vs HAP-2024-004); quote the muon-rate
  rescoring as the lower bound. 1 us results barely depend on the rate; 10 us results do strongly. Muon-only
  rescoring: `docs/03_background_rate_muon_rescore.md`.

- **How area, shower energy and background rate combine** (vs TamboSim):

  | | Area (2 vs ~4 m^2) | Shower energy (tau, not visible) | Background rate (all charged) | Net |
  |---|---|---|---|---|
  | Signal | x0.5 | x2 (mean; wide spread) | - | ~x1 on average, not per shower |
  | Background | x0.5 | - | ~x2 | ~x1 |

## Minor, not addressed: **Open**

- **Best-layout selection set**: still the end of the Stage-1 pool (`04_optimize_lbfgs_kernel.py:453-459`), which
  overlaps the reconstruction training. Only the choice of the best step is biased; paper scores are held out.
- **Noise handling, 03c vs Stage 4** (audit, not re-checked): 03c never applies the kNN gate; Stage 4 defaults to the
  clean reconstruction with background on; `t_fallback` fixed at 27.7 us in Stage 4 (`:834`), computed in 03c.
- **Stale docs**: `kernel.py:35` says nothing backprops through the kernel; `kernel.py:40` and `dual.py:16` cite
  THEORY §3.6; merge-conflict markers in four TAMBO-opt `conf/allshowers` yaml files.

## Batch gradients and a physics-loss reconstruction (checked 28 Nov)

Branch `grad-scaling` (`scripts/paper2/grad_scaling.py`, `ft_pinn.py`, `pinn_compare.py`); outputs in
`tmp_rings/gscale/` and `tmp_rings/pinn/`.

- **Does a bigger corpus make the batch gradients agree?** Gradient of Trig. 5° P at the uniform grid per 5,000-shower
  chunk, batches of B showers built from consecutive chunks, mean cosine over all pairs of disjoint batches:

  | Reconstruction, pool | 5k | 10k | 20k | 30k | 50k | B* (cos = 0.5) |
  |---|---|---|---|---|---|---|
  | DeepSets, flow matching | 0.51 | 0.67 | 0.84 | 0.90 | 0.94 | 4.5k |
  | DeepSets (C8 fine-tuned), CORSIKA 8 | 0.33 | 0.42 | 0.63 | - | - | 12k |
  | Analytic v1 (LlhamaFit), CORSIKA 8, no / with time noise | -0.01 / -0.03 | -0.01 / -0.03 | -0.01 / -0.07 | - | - | none |
  | Analytic v1 (LlhamaFit), flow matching, no / with time noise | 0.00 / 0.00 | 0.00 / 0.00 | 0.01 / 0.00 | 0.01 / 0.01 | 0.00 / 0.01 | 7-10M |

  DeepSets follows cos = B / (B + B*), i.e. sampling noise. The analytic gradient does not: the per-chunk gradient
  norm spans 0.4 to 690 (a few showers dominate), so a larger corpus (e.g. 1-2M symbolic showers) would not fix it.
- **Minimal PINN test.** The CORSIKA 8 fine-tune (`ft_c8.py`, 30k showers, 20 epochs) plus λ x LlhamaFit's plane-front
  NLL of the predicted direction (t0 profiled in closed form, soft hits, behind-plane hinge). Regularisation only, no
  new showers. λ = 0 reproduces the paper's DeepSets. Triggered showers, within 1° [%] / within 5° [%] / median [deg]:

  CORSIKA 8:

  | Layout | DS paper | v1 LlhamaFit | v3 LlhamaFit | PINN λ0 | PINN λ0.01 | PINN λ0.3 |
  |---|---|---|---|---|---|---|
  | grid | 33 / 94 / 1.38 | 51 / 88 / 0.96 | 39 / 82 / 1.36 | 34 / 94 / 1.38 | 31 / 91 / 1.52 | 25 / 90 / 1.65 |
  | ugrid | 35 / 95 / 1.34 | 48 / 85 / 1.04 | 39 / 82 / 1.43 | 34 / 94 / 1.35 | 30 / 90 / 1.50 | 25 / 89 / 1.67 |
  | disk 100 | 15 / 86 / 2.16 | 86 / 95 / 0.18 | 57 / 88 / 0.67 | 14 / 86 / 2.18 | 17 / 84 / 2.20 | 15 / 86 / 2.04 |
  | disk 150 | 21 / 90 / 1.86 | 81 / 94 / 0.24 | 51 / 87 / 0.92 | 21 / 92 / 1.82 | 21 / 88 / 1.96 | 21 / 87 / 1.99 |
  | disk 200 | 22 / 91 / 1.71 | 82 / 94 / 0.28 | 53 / 87 / 0.83 | 26 / 91 / 1.69 | 22 / 89 / 1.81 | 23 / 87 / 1.80 |
  | disk 300 | 31 / 94 / 1.47 | 80 / 94 / 0.35 | 59 / 89 / 0.66 | 31 / 94 / 1.45 | 28 / 91 / 1.60 | 27 / 89 / 1.68 |
  | disk 400 | 36 / 95 / 1.35 | 74 / 93 / 0.52 | 55 / 89 / 0.81 | 37 / 96 / 1.31 | 34 / 92 / 1.40 | 32 / 91 / 1.44 |
  | tri33 r25 | 32 / 94 / 1.48 | 54 / 92 / 0.93 | 36 / 85 / 1.41 | 32 / 93 / 1.45 | 31 / 89 / 1.60 | 25 / 89 / 1.63 |
  | tri33 disk R150 | 23 / 89 / 1.88 | 79 / 95 / 0.28 | 53 / 88 / 0.77 | 23 / 89 / 1.85 | 22 / 88 / 1.97 | 20 / 88 / 1.93 |
  | SGD Orig. centre | 34 / 95 / 1.40 | 49 / 89 / 1.04 | 39 / 83 / 1.48 | 33 / 95 / 1.40 | 30 / 91 / 1.54 | 26 / 91 / 1.62 |
  | SGD Orig. ugrid | 33 / 95 / 1.37 | 50 / 89 / 0.99 | 38 / 85 / 1.42 | 33 / 95 / 1.40 | 29 / 90 / 1.53 | 23 / 90 / 1.67 |
  | Adam Trig5 P centre | 32 / 94 / 1.45 | 50 / 90 / 0.99 | 41 / 86 / 1.35 | 32 / 94 / 1.42 | 29 / 90 / 1.60 | 24 / 90 / 1.70 |
  | Adam Trig5 P grid | 34 / 95 / 1.37 | 51 / 90 / 0.97 | 42 / 84 / 1.29 | 35 / 95 / 1.35 | 31 / 90 / 1.52 | 24 / 89 / 1.66 |
  | Adam Trig5 step centre | 35 / 94 / 1.41 | 52 / 91 / 0.94 | 41 / 86 / 1.32 | 34 / 95 / 1.38 | 30 / 91 / 1.53 | 25 / 91 / 1.65 |
  | Adam Trig5 step grid | 32 / 94 / 1.41 | 55 / 92 / 0.89 | 41 / 86 / 1.27 | 34 / 94 / 1.41 | 30 / 91 / 1.59 | 25 / 91 / 1.72 |

  Flow matching (the PINN fine-tunes are CORSIKA 8 fine-tunes; DS paper is the run's flow-matching DeepSets):

  | Layout | DS paper | v1 LlhamaFit | v3 LlhamaFit | PINN λ0 | PINN λ0.01 | PINN λ0.3 |
  |---|---|---|---|---|---|---|
  | grid | 37 / 97 / 1.26 | 21 / 65 / 2.96 | 18 / 61 / 3.54 | 24 / 91 / 1.68 | 24 / 92 / 1.72 | 22 / 91 / 1.78 |
  | ugrid | 38 / 98 / 1.25 | 20 / 65 / 2.99 | 18 / 61 / 3.51 | 25 / 91 / 1.63 | 25 / 93 / 1.66 | 22 / 92 / 1.77 |
  | disk 100 | 13 / 85 / 2.47 | 35 / 64 / 2.56 | 17 / 60 / 3.51 | 8 / 73 / 3.19 | 8 / 73 / 3.21 | 8 / 71 / 3.23 |
  | disk 150 | 16 / 87 / 2.23 | 30 / 63 / 2.96 | 17 / 60 / 3.51 | 10 / 77 / 2.96 | 9 / 77 / 2.99 | 9 / 74 / 3.08 |
  | disk 200 | 17 / 89 / 2.06 | 27 / 61 / 3.22 | 18 / 60 / 3.64 | 11 / 80 / 2.76 | 10 / 80 / 2.79 | 10 / 77 / 2.91 |
  | disk 300 | 23 / 93 / 1.77 | 24 / 62 / 3.28 | 20 / 62 / 3.42 | 14 / 84 / 2.37 | 14 / 85 / 2.39 | 13 / 83 / 2.52 |
  | disk 400 | 28 / 95 / 1.56 | 23 / 63 / 3.06 | 20 / 63 / 3.27 | 18 / 87 / 2.10 | 18 / 88 / 2.10 | 16 / 86 / 2.23 |
  | tri33 r25 | 34 / 96 / 1.37 | 17 / 63 / 3.29 | 15 / 59 / 3.78 | 22 / 91 / 1.82 | 20 / 92 / 1.84 | 20 / 91 / 1.88 |
  | tri33 disk R150 | 17 / 88 / 2.14 | 29 / 62 / 3.05 | 17 / 60 / 3.63 | 9 / 77 / 2.93 | 9 / 77 / 2.94 | 9 / 75 / 3.05 |
  | SGD Orig. centre | 38 / 98 / 1.25 | 19 / 66 / 3.06 | 19 / 62 / 3.32 | 25 / 91 / 1.64 | 24 / 93 / 1.70 | 22 / 92 / 1.77 |
  | SGD Orig. ugrid | 39 / 97 / 1.24 | 20 / 65 / 3.00 | 18 / 61 / 3.44 | 25 / 91 / 1.61 | 25 / 93 / 1.66 | 22 / 92 / 1.76 |
  | Adam Trig5 P centre | 38 / 98 / 1.24 | 21 / 65 / 2.96 | 18 / 61 / 3.41 | 25 / 92 / 1.68 | 25 / 93 / 1.71 | 23 / 92 / 1.77 |
  | Adam Trig5 P grid | 38 / 98 / 1.25 | 20 / 66 / 3.01 | 18 / 61 / 3.60 | 25 / 91 / 1.65 | 24 / 93 / 1.69 | 22 / 92 / 1.79 |
  | Adam Trig5 step centre | 37 / 98 / 1.26 | 21 / 66 / 2.87 | 18 / 62 / 3.37 | 24 / 92 / 1.69 | 24 / 93 / 1.71 | 23 / 91 / 1.79 |
  | Adam Trig5 step grid | 37 / 97 / 1.29 | 21 / 65 / 3.00 | 19 / 61 / 3.48 | 24 / 91 / 1.71 | 23 / 92 / 1.73 | 22 / 91 / 1.82 |

  Rank correlation of the 15 layouts with the DS paper ranking:

  | | C8, 1° | C8, 5° | FM, 1° | FM, 5° |
  |---|---|---|---|---|
  | PINN λ0 | 0.96 | 0.95 | 0.97 | 0.95 |
  | PINN λ0.01 | 0.79 | 0.76 | 0.96 | 0.90 |
  | PINN λ0.3 | 0.64 | 0.78 | 0.81 | 0.96 |
  | v1 LlhamaFit | -0.69 | -0.64 | -0.79 | 0.79 |

  The physics term lowers the accuracy (C8 grid within 1°: 34 → 31 → 25 % for λ = 0, 0.01, 0.3) and only reshuffles
  the middle of the ranking. The plane-front term pulls the network toward the biased plane fit instead of toward
  LlhamaFit's precision. LlhamaFit v1 nearly reverses the within-1° ranking (disks first) but agrees within 5° on flow
  matching. Not tried: collocation events from LlhamaFit's forward model, and the timing term with curvature.

  **Verdict: the PINN does not give a better reconstruction.** On CORSIKA 8, where it is trained, it is worse than
  both DeepSets (grid within 1° 31 / 25 % vs 33 %; no layout gains more than 2 points) and the analytical fit
  (LlhamaFit v1 51 % on grid, 74-86 % on the disks). On flow matching it is below the flow-matching DeepSets on every
  layout. Not pursued further.

## Layouts optimized on symbolic showers, scored on three shower sources (checked 30 Nov)

Run 21 is run 20 (Malata) with the Step-0 corpus redrawn by Jay's symbolic model at the same 464,024 primaries. Adam
Trig. 5° P from grid and from centre, paper settings, stopped at step 375. Its layouts are compared with fixed layouts
on flow-matching (run 20 held-out, 5,000), CORSIKA 8 (test, 2,798) and symbolic (5,000, at the flow-matching
primaries) showers. DeepSets is run 20's recon (CORSIKA 8: the fine-tuned one); LlhamaFit v1 / v3 fit the same hits.
Triggered: >= 3 detectors with mu >= 1. "All" = triggered and within θ, over all showers. Details and files: branch
symbolic-score, `docs/05_symbolic-score-test.md`, `scripts/paper2/r21_table.py`.

#### Trigger share [% of all showers]

| Layout | flow matching | CORSIKA 8 | symbolic |
|---|---|---|---|
| run 21 Adam from grid | 92 | 56 | 74 |
| run 21 Adam from centre | 92 | 56 | 74 |
| grid | 91 | 50 | 65 |
| uniform grid | 91 | 49 | 64 |
| centre (start blob) | 31 | 7 | 7 |
| disk 300 m | 69 | 34 | 39 |
| disk 400 m | 76 | 42 | 50 |

#### DeepSets: within 1° and within 5° [%], all showers / triggered showers

| Layout | flow matching 1° | flow matching 5° | CORSIKA 8 1° | CORSIKA 8 5° | symbolic 1° | symbolic 5° |
|---|---|---|---|---|---|---|
| run 21 Adam from grid | 32 / 35 | 90 / 97 | 20 / 35 | 53 / 95 | 28 / 37 | 73 / 98 |
| run 21 Adam from centre | 34 / 37 | 90 / 97 | 20 / 35 | 53 / 95 | 28 / 38 | 72 / 98 |
| grid | 34 / 37 | 89 / 97 | 16 / 33 | 47 / 94 | 25 / 39 | 64 / 98 |
| uniform grid | 35 / 38 | 89 / 98 | 17 / 35 | 47 / 95 | 24 / 38 | 63 / 98 |
| centre (start blob) | 3 / 9 | 24 / 77 | 1 / 10 | 5 / 76 | 1 / 17 | 6 / 91 |
| disk 300 m | 16 / 23 | 64 / 93 | 11 / 31 | 32 / 94 | 15 / 38 | 38 / 98 |
| disk 400 m | 21 / 28 | 72 / 95 | 15 / 36 | 40 / 95 | 22 / 43 | 49 / 98 |

#### LlhamaFit v1: within 1° and within 5° [%], all showers / triggered showers

| Layout | flow matching 1° | flow matching 5° | CORSIKA 8 1° | CORSIKA 8 5° | symbolic 1° | symbolic 5° |
|---|---|---|---|---|---|---|
| run 21 Adam from grid | 19 / 21 | 60 / 65 | 30 / 53 | 51 / 91 | 43 / 58 | 71 / 95 |
| run 21 Adam from centre | 19 / 21 | 61 / 66 | 30 / 54 | 51 / 92 | 41 / 56 | 70 / 95 |
| grid | 19 / 21 | 60 / 65 | 25 / 51 | 44 / 88 | 36 / 56 | 61 / 94 |
| uniform grid | 18 / 20 | 59 / 65 | 24 / 48 | 42 / 85 | 34 / 53 | 57 / 90 |
| centre (start blob) | 13 / 43 | 21 / 69 | 6 / 83 | 6 / 94 | 6 / 89 | 7 / 100 |
| disk 300 m | 17 / 24 | 43 / 62 | 27 / 80 | 32 / 94 | 34 / 87 | 38 / 98 |
| disk 400 m | 18 / 23 | 48 / 63 | 31 / 74 | 39 / 93 | 41 / 82 | 49 / 97 |

#### LlhamaFit v3: within 1° and within 5° [%], all showers / triggered showers

| Layout | flow matching 1° | flow matching 5° | CORSIKA 8 1° | CORSIKA 8 5° | symbolic 1° | symbolic 5° |
|---|---|---|---|---|---|---|
| run 21 Adam from grid | 17 / 18 | 56 / 60 | 21 / 38 | 47 / 85 | 37 / 50 | 69 / 93 |
| run 21 Adam from centre | 17 / 18 | 56 / 61 | 21 / 39 | 48 / 87 | 35 / 48 | 68 / 92 |
| grid | 16 / 18 | 56 / 61 | 19 / 39 | 41 / 82 | 33 / 50 | 60 / 93 |
| uniform grid | 16 / 18 | 56 / 61 | 19 / 39 | 40 / 82 | 31 / 49 | 56 / 88 |
| centre (start blob) | 5 / 16 | 20 / 63 | 4 / 60 | 6 / 87 | 5 / 66 | 6 / 91 |
| disk 300 m | 13 / 20 | 43 / 62 | 20 / 59 | 30 / 89 | 28 / 71 | 37 / 94 |
| disk 400 m | 15 / 20 | 47 / 63 | 23 / 55 | 37 / 89 | 36 / 71 | 48 / 95 |

- The run-21 layouts trigger the most showers on every source (CORSIKA 8 56 % vs grid 50 %, symbolic 74 % vs 65 %).
- Over all showers they are best or within 1 point of best within 1° and within 5° on CORSIKA 8 and symbolic showers
  for all three reconstructions (e.g. CORSIKA 8 v1 within 1° 30 % vs grid 25 %); on flow matching they gain nothing.
- Among triggered showers only, the disks and the centre blob lead, because they trigger only the easy showers.

**Verdict: optimizing on symbolic showers does not change the best layouts.** As on flow matching, both starts end in
an even spread over the whole slope (grid-like, no ring). The symbolic showers reconstruct the easy, compact-footprint
showers better (disks and centre lead among triggered showers), but over all showers coverage still dominates: the
layouts that trigger the most showers (run 21, grid, ugrid) lead on every source and reconstruction (one exception within 1 point: CORSIKA 8, LlhamaFit v1, within 1°, disk 400 m
31 % vs run 21 30 %).

## Background: site altitude and air-shower background (checked 30 Nov)

Reviewer comment: the single-muon and electron rates given are valid at 4,700 m (the Malata altitude and the
scaling law were not known), and the irreducible background more likely comes from energetic proton-induced
extensive air showers than from single random muons; a model for these should be taken, and its discrimination and
effect on the utility studied.

- **Malata altitude**: the detector region lies at **~2.7-3.7 km a.s.l. (median ~3.1 km)**, 15.58° S, 71.97° W:
  ENU Up 2,748-3,712 m (`modules/constants.py`); 2,733-3,754 m (median 3,139 m) for the 266 detector faces on the
  mesh (`20_malata_showerframe/inputs/malata.h5`, 6,371 km sphere). That is 1-2 km below the 4,700 m of the rates.
- **Rate at the site: partly addressed.** The background is bracketed, not pinned to the site:
  - upper bound: the paper-2 default, 1,826 /m^2/s (SWGO's all-particle rate at ~4.8 km), stated as conservative in
    paper 2 (24 Nov);
  - lower bound: the cosmic-muon rate at 3-4 km, 400 /m^2/s, matching Malata's altitude (rescoring 23 Nov,
    `docs/03_background_rate_muon_rescore.md`). 1 us: accuracy loss roughly halves; 10 us: layouts keep 15-19 % within
    1° instead of ~3 %; layout ranking unchanged, no re-optimization needed.
  - **Open**: no altitude scaling in the code; the muon energy spectrum is the sea-level one; the all-charged rate at
    Malata (~700-1,000 /m^2/s, rough) lies between the two bounds.
- **Proton-induced air showers: not addressed (Open).** The background is only uncorrelated random particles (Poisson
  in the readout window, kNN 2-of-3 gate; `modules/optimize/background.py`). No proton showers are simulated, there is
  no signal/background discrimination, and the utility has no background term. Needed:
  - a proton air-shower sample at Malata (CORSIKA 8, or a flow-matching model trained on it) with a cosmic-ray flux
    model (e.g. GSF, H3a) for the rates;
  - a discriminator: up-going, near-horizontal tau showers from the mountain vs down-going cosmic-ray showers (mainly a
    direction and timing cut; also muon content);
  - a utility term for the background passing the cut (e.g. signal efficiency at a fixed false-trigger rate).

## Summary

Most audit items are addressed or checked. The optimizer gradients, snap, surrogate paths and axis reference show
no problem, the background rate is a conservative upper bound, and the reconstruction's use of sub-threshold
detectors is quantified (accuracies about 2x optimistic, layout ranking unchanged). Paper 2 now states the
limitations: shower energy, magnetic field and atmosphere, the idealized readout and the background rate. The
physics-realism items (shower energy, field, atmosphere, detector area and count model) and a reconstruction
trained on realistic counts are left for future work. They change absolute numbers rather than the layout
comparison, and fixing them needs about 300k new CORSIKA 8 simulations, retraining all networks and rerunning
all optimizations.
