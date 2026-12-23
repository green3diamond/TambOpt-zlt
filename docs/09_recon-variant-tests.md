# Reconstruction variant tests on nearest-point inputs (2 Dec)

Four ways to improve the DeepSets reconstruction, each on its own branch, all trained and scored on the same cached
inputs. Plan: `docs/08_recon-validation-plan.md`. Files: `tmp_rings/symscore/sig/RV/` on lab storage.

## Conclusion

- A plain plane fit through the hits alone (detectors with at least 1 expected particle) is far better than any
  network tested: 35 % of triggered showers within 0.5°, against 4.9 % for the control network.
- The plane-fit seed with a learned correction and the angle loss is the best network (21.3 % within 0.5°), but it
  was seeded with a weaker fit and stays below the hits-only fit.
- That network is slightly ahead of the analytical fit (LlhamaFit v1: 17.5 % within 0.5°); the hits-only plane fit is
  ahead of both.
- The angle loss helps on its own (+3.5 points at 0.5°). Detector height does not help clearly. Small networks are
  worse, and Gauss-Newton gives no gain over Adam.
- Not done: a network seeded with the hits-only fit; the 15-layout tables for any variant.

## Setup

- **Inputs**: nearest-point kernel (one closest cloud point per species, energy weight 1, that point's lag, no noise),
  CORSIKA 8 showers, Malata run 20 setup.
- **Cache** (`RV/cache/c{0,1}.pt`, `ft_c8.py` with `FT_CACHE`): 28,500 training showers × 8 random layouts = 228,000
  rows; 1,500 validation showers × 8 fixed layouts = 12,000 rows, of which 2,357 triggered.
- **Trainer**: `scripts/paper2/recon_variants.py`; 30 passes, batch 256, AdamW, weight decay 0.03, seed 0. Learning
  rate 3e-5 from the fine-tuned reconstruction (`c8ft/ft20_nearest`), higher for networks trained from scratch.
- **Metric**: validation rows, triggered showers only (at least 3 detectors with at least 1 expected particle and a
  time): median angular error and share within 0.25° / 0.5° / 1°. Errors: bootstrap, 500 resamples, paired against the
  control. These shares are of triggered showers on random layouts; they are not comparable to the 15-layout tables
  (shares of all showers).

## Results

| Run | Start | Median [°] | ≤ 0.25° [%] | ≤ 0.5° [%] | ≤ 1° [%] | ≤ 0.5° minus control [points] |
|---|---|---|---|---|---|---|
| start (`ft20_nearest`, no training) | n/a | 3.01 | 0.6 | 2.9 | 8.9 | n/a |
| control: current loss | fine-tuned | 2.17 | 1.5 ± 0.3 | 4.9 ± 0.4 | 15.7 ± 0.7 | 0 |
| 1: angle loss, d = 0.5° | fine-tuned | 1.77 | 2.1 ± 0.3 | 8.4 ± 0.6 | 25.8 ± 0.9 | +3.5 ± 0.7 |
| 1: angle loss, d = 0.25° | fine-tuned | 2.09 | 1.3 ± 0.2 | 6.1 ± 0.5 | 20.7 ± 0.8 | +1.2 ± 0.6 |
| 2: width 64, Adam | scratch | 3.21 | 0.8 ± 0.2 | 2.6 ± 0.3 | 8.3 ± 0.6 | -2.2 ± 0.5 |
| 2: width 64, Gauss-Newton | scratch | 3.19 | 0.5 ± 0.1 | 2.2 ± 0.3 | 8.1 ± 0.6 | -2.6 ± 0.5 |
| 2: width 32, Adam | scratch | 3.42 | 0.5 ± 0.1 | 1.7 ± 0.3 | 6.2 ± 0.5 | -3.1 ± 0.5 |
| 2: width 32, Gauss-Newton | scratch | 3.53 | 0.4 ± 0.1 | 2.2 ± 0.3 | 6.7 ± 0.5 | -2.6 ± 0.5 |
| 3: height | fine-tuned | 2.18 | 1.3 ± 0.2 | 5.6 ± 0.4 | 17.4 ± 0.8 | +0.7 ± 0.5 |
| 3: height, learning rate 1e-4 | fine-tuned | 2.05 | 1.5 ± 0.2 | 5.1 ± 0.5 | 17.6 ± 0.8 | +0.3 ± 0.6 |
| 4: seed as input | fine-tuned | 2.05 | 1.2 ± 0.2 | 5.9 ± 0.5 | 20.0 ± 0.8 | +1.0 ± 0.6 |
| 4: seed + correction, current loss | scratch | 1.81 | 2.9 ± 0.3 | 9.5 ± 0.6 | 25.2 ± 0.9 | +4.6 ± 0.7 |
| 4: seed + correction, angle loss | scratch | **1.49** | **11.9 ± 0.7** | **21.3 ± 0.8** | **37.6 ± 1.0** | +16.4 ± 0.9 |

Plane fit alone, no network (same validation rows, triggered showers):

| Detectors used | Median [°] | ≤ 0.25° [%] | ≤ 0.5° [%] | ≤ 1° [%] |
|---|---|---|---|---|
| all timed, equal weight | 9.55 | 4.4 | 6.4 | 9.5 |
| all timed, weight min(μ, 10) (the seed used in test 4) | 5.13 | 10.6 | 15.1 | 20.7 |
| hits only (μ ≥ 1) | 1.03 | 25.2 | 35.3 | 49.5 |

Analytical fit on the same rows (LlhamaFit v1, hits μ ≥ 1, `scripts/paper2/anafit_cache_rows.py`):

| Fit | Median [°] | ≤ 0.25° [%] | ≤ 0.5° [%] | ≤ 1° [%] |
|---|---|---|---|---|
| LlhamaFit v1 | 1.71 | 6.6 ± 0.5 | 17.5 ± 0.8 | 35.4 ± 1.0 |

The hits-only plane fit is ahead of LlhamaFit v1 at every cut, and the best network is slightly ahead of it at 0.25°
and 0.5°. LlhamaFit starts from the same kind of plane fit and then adds the delay term a r² around the centre of the
hits; on these inputs that step makes the result worse.

## With and without correction, and against the analytical fit

Same validation rows, triggered showers:

| Reconstruction | Median [°] | ≤ 0.25° [%] | ≤ 0.5° [%] | ≤ 1° [%] |
|---|---|---|---|---|
| plane fit alone (all timed, weight min(μ, 10)) | 5.13 | 10.6 | 15.1 | 20.7 |
| the same plane fit + learned correction (angle loss) | 1.49 | 11.9 | 21.3 | 37.6 |
| LlhamaFit v1 (hits only) | 1.71 | 6.6 | 17.5 | 35.4 |
| plane fit alone, hits only | 1.03 | 25.2 | 35.3 | 49.5 |

- The correction mostly repairs the bad fits: the median falls from 5.1° to 1.5° and the share within 1° nearly
  doubles. It adds little at 0.25° (10.6 to 11.9 %): showers the plane fit already gets right are not made more
  precise.
- The corrected network is ahead of LlhamaFit v1 at 0.25° and 0.5° (11.9 against 6.6 %, 21.3 against 17.5 %).
- The hits-only plane fit, with no correction, is ahead of everything. A correction on top of it has not been run.

## Test 1: angle loss (`recon-t1-angle-loss`, 3c84c5c)

- Loss: mean(1 - d / sqrt(angle² + d²)) + 0.1 × current loss (`rv_angleloss.py`); same network and start as the
  control.
- d = 0.5° gives +3.5 ± 0.7 points at 0.5° and +10 points at 1°; it was still improving at pass 30.
- d = 0.25° helps less (+1.2 ± 0.6).
- Gradient finite at zero angle (checked in float64).

## Test 2: small network and Gauss-Newton (`recon-t2-small-gn`, fcfdcec)

- Networks of 27,940 weights (width 64) and 7,316 weights (width 32), from scratch, against 431,236 for the control.
- Gauss-Newton: Levenberg-Marquardt step ported from `Interval_PINN_REC/models/pinn_core.py` (`rv_small_gn.py`), 5
  Adam passes, then 300 iterations on fresh mini-batches of 4,096 rows. Jacobian agrees with autograd to 1e-7; all
  300 steps accepted; 48 s (width 32), 11 min (width 64).
- Both small networks reach about half the control's shares. The control started from the pretrained reconstruction,
  so part of the gap is that head start.
- Gauss-Newton equals Adam within the errors at both widths. Its validation error rises towards the end (0.093 at
  best, 0.126 at iteration 300): it overfits the mini-batches.

## Test 3: detector height (`recon-t3-height`, fca85a8)

- Two extra inputs per detector (`rv_height.py`): height relative to the reference detector, and the reference
  detector's height. New inputs start at zero weight; the start equals the control's exactly.
- +0.7 ± 0.5 points at 0.5°, about +2 points at 1°. Not significant at 0.5°.
- The learned weights on the new inputs reach 10-20 % of the size of the existing ones.

## Test 4: plane-fit seed (`recon-t4-plane-seed`, 49bc2e7)

- Plane fit: weighted linear least squares c t = s · x + c t0 over the detectors, 4×4 solve in double precision
  (`rv_plane_seed.py`). The fitted direction has the same sign convention as the target (checked).
- **Seed as input**: the two fit directions, per-detector time residual, distance from the count-weighted centre
  across the fitted axis, relative height, validity flag, added to the control network at zero weight. +1.0 ± 0.6
  points: the network does not learn to pass the seed through.
- **Seed + correction**: output = fit direction (weight min(μ, 10)) + learned correction, from scratch. With the
  current loss the first pass destroys the seed (share within 0.5° drops from 14.9 % to 2.3 %) and it recovers to
  9.5 %. With the angle loss it keeps the seed and reaches 21.3 %; train loss was still falling at pass 30.
- **The seed was not the best fit.** The hits-only fit (35.3 % within 0.5°) is much better than the count-weighted
  one used as seed (15.1 %): detectors with fewer than 1 expected particle carry late times that tilt the plane.
- Rows with fewer than 3 usable detectors get the terrain normal as fallback; none of them is triggered.

## The 15 fixed layouts, nearest-point inputs

Shares of ALL showers (untriggered = miss), as doc 07. Files in `tmp_rings/symscore/sig/RVS/`.

- **LlhamaFit v1**: reused from doc 07 (`N1/table_{c8,sym}.md`). **LlhamaFit v3**: new, on the same dumps.
- **Old DeepSets**: reused (`DS/table_*_nearest*.md`); the fine-tuned one exists for CORSIKA 8 only.
- **New**: plane-fit seed + correction, angle loss (`RV/t4_seed_res_angle`), on new dumps that also store the energy
  channel (`score_all.py` dump, `score_variant_hits.py`). Trained on CORSIKA 8 only; its symbolic numbers are a
  transfer test.
- **Plane fit, hits only**: no network, same dumps.

Findings:
- The hits-only plane fit is the best or equal best on CORSIKA 8 at every cut; on symbolic showers LlhamaFit v1 is
  slightly ahead of it at 0.5° and 1°, and the plane fit is equal or ahead at 0.25°.
- The new network matches LlhamaFit v1 on grid-like layouts on CORSIKA 8 (grid 5.0 against 5.6 % within 0.5°) and is
  about half of it on the disks. It is 4-5 times better than the old fine-tuned DeepSets.
- On symbolic showers the new network reaches about a third of v1: it does not transfer from CORSIKA 8.
- LlhamaFit v3 is below v1 on every layout and both shower sets.
- Layout ranking: under v1 the 300-400 m disks lead at 0.25° and 0.5°; under the hits-only plane fit the grid-like
  layouts (run 20, run 21, triplets) are level with or ahead of the disks on CORSIKA 8. The density gain of doc 07
  depends on the reconstruction.

#### CORSIKA 8 (2,798 showers): within 0.5° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | LlhamaFit v3 | old DeepSets, untuned | old DeepSets, fine-tuned | new: seed + correction | plane fit, hits only |
|---|---|---|---|---|---|---|---|
| grid | 24.7 | 5.6 | 3.1 | 0.6 | 1.0 | 5.0 | 7.5 |
| uniform grid | 25.4 | 5.9 | 3.9 | 0.4 | 1.0 | 4.7 | 7.6 |
| centre blob | 7.4 | 1.8 | 1.1 | 0.1 | 0.0 | 0.8 | 2.0 |
| disk 400 m | 23.9 | 7.9 | 3.9 | 0.5 | 1.0 | 4.0 | 8.0 |
| disk 300 m | 21.4 | 7.4 | 3.8 | 0.3 | 0.6 | 4.0 | 7.4 |
| disk 200 m | 18.2 | 6.8 | 3.1 | 0.2 | 0.3 | 2.8 | 6.1 |
| disk 150 m | 15.6 | 5.4 | 2.9 | 0.3 | 0.3 | 2.2 | 5.4 |
| disk 100 m | 12.4 | 3.9 | 2.1 | 0.1 | 0.3 | 1.4 | 3.8 |
| triplets r 25 m | 25.5 | 4.6 | 3.3 | 0.5 | 1.4 | 4.8 | 7.8 |
| triplets r 10 m | 24.3 | 4.2 | 3.1 | 0.3 | 1.2 | 4.0 | 7.1 |
| triplets in disk 150 m | 15.0 | 4.8 | 3.0 | 0.1 | 0.5 | 1.9 | 4.9 |
| run 21 (grid start) | 27.4 | 5.5 | 3.8 | 0.3 | 0.9 | 5.4 | 8.8 |
| run 21 (centre start) | 26.6 | 5.6 | 4.1 | 0.6 | 1.0 | 4.9 | 8.0 |
| run 20 (grid start) | 26.5 | 5.0 | 4.1 | 0.4 | 1.4 | 5.5 | 8.8 |
| run 20 (centre start) | 25.4 | 5.4 | 4.1 | 0.6 | 0.8 | 5.1 | 7.8 |

#### CORSIKA 8 (2,798 showers): within 1° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | LlhamaFit v3 | old DeepSets, untuned | old DeepSets, fine-tuned | new: seed + correction | plane fit, hits only |
|---|---|---|---|---|---|---|---|
| grid | 24.7 | 10.8 | 6.7 | 1.6 | 3.8 | 10.3 | 12.4 |
| uniform grid | 25.4 | 11.5 | 6.7 | 1.4 | 3.6 | 10.0 | 12.8 |
| centre blob | 7.4 | 2.8 | 2.3 | 0.2 | 0.1 | 1.2 | 2.7 |
| disk 400 m | 23.9 | 13.3 | 7.0 | 1.5 | 3.0 | 9.6 | 12.7 |
| disk 300 m | 21.4 | 11.9 | 6.5 | 1.0 | 2.3 | 8.1 | 11.5 |
| disk 200 m | 18.2 | 10.0 | 5.3 | 0.6 | 1.3 | 6.0 | 8.8 |
| disk 150 m | 15.6 | 8.1 | 4.4 | 0.7 | 1.3 | 4.4 | 7.5 |
| disk 100 m | 12.4 | 6.4 | 3.5 | 0.5 | 1.0 | 3.3 | 5.5 |
| triplets r 25 m | 25.5 | 10.0 | 6.4 | 1.5 | 3.8 | 9.6 | 12.3 |
| triplets r 10 m | 24.3 | 7.5 | 5.9 | 1.4 | 3.5 | 9.5 | 10.7 |
| triplets in disk 150 m | 15.0 | 8.0 | 4.8 | 0.5 | 1.2 | 4.8 | 7.0 |
| run 21 (grid start) | 27.4 | 11.7 | 6.8 | 1.4 | 3.8 | 11.4 | 14.0 |
| run 21 (centre start) | 26.6 | 12.2 | 7.2 | 1.6 | 3.9 | 10.1 | 13.6 |
| run 20 (grid start) | 26.5 | 11.0 | 7.5 | 1.6 | 4.3 | 11.1 | 13.9 |
| run 20 (centre start) | 25.4 | 10.9 | 7.5 | 1.8 | 3.5 | 11.3 | 12.7 |

#### CORSIKA 8 (2,798 showers): within 0.25° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | LlhamaFit v3 | old DeepSets, untuned | old DeepSets, fine-tuned | new: seed + correction | plane fit, hits only |
|---|---|---|---|---|---|---|---|
| grid | 24.7 | 1.9 | 1.6 | 0.1 | 0.2 | 1.9 | 4.9 |
| uniform grid | 25.4 | 2.3 | 1.7 | 0.1 | 0.3 | 2.5 | 4.5 |
| centre blob | 7.4 | 1.1 | 0.6 | 0.0 | 0.0 | 0.4 | 1.5 |
| disk 400 m | 23.9 | 3.2 | 2.1 | 0.3 | 0.2 | 1.7 | 4.9 |
| disk 300 m | 21.4 | 3.3 | 1.9 | 0.1 | 0.1 | 1.7 | 4.4 |
| disk 200 m | 18.2 | 3.4 | 1.7 | 0.0 | 0.0 | 1.4 | 4.0 |
| disk 150 m | 15.6 | 2.5 | 1.6 | 0.0 | 0.0 | 1.3 | 3.5 |
| disk 100 m | 12.4 | 2.4 | 1.7 | 0.0 | 0.0 | 0.8 | 2.5 |
| triplets r 25 m | 25.5 | 1.8 | 1.5 | 0.0 | 0.4 | 2.4 | 5.3 |
| triplets r 10 m | 24.3 | 1.6 | 1.3 | 0.1 | 0.2 | 1.8 | 4.8 |
| triplets in disk 150 m | 15.0 | 2.6 | 1.9 | 0.0 | 0.1 | 1.0 | 3.3 |
| run 21 (grid start) | 27.4 | 2.3 | 1.7 | 0.1 | 0.1 | 2.6 | 5.4 |
| run 21 (centre start) | 26.6 | 2.1 | 1.8 | 0.2 | 0.3 | 2.4 | 5.1 |
| run 20 (grid start) | 26.5 | 2.1 | 1.9 | 0.1 | 0.4 | 2.8 | 5.7 |
| run 20 (centre start) | 25.4 | 2.3 | 1.9 | 0.2 | 0.1 | 2.5 | 5.0 |

#### CORSIKA 8 (2,798 showers): median of triggered showers [°]

| Layout | Trig. [%] | LlhamaFit v1 | LlhamaFit v3 | old DeepSets, untuned | old DeepSets, fine-tuned | new: seed + correction | plane fit, hits only |
|---|---|---|---|---|---|---|---|
| grid | 24.7 | 1.19 | 2.87 | 3.63 | 2.36 | 1.24 | 1.00 |
| uniform grid | 25.4 | 1.22 | 2.87 | 3.69 | 2.40 | 1.31 | 0.99 |
| centre blob | 7.4 | 1.52 | 2.51 | 6.19 | 5.02 | 2.83 | 1.52 |
| disk 400 m | 23.9 | 0.84 | 2.43 | 3.59 | 2.52 | 1.26 | 0.91 |
| disk 300 m | 21.4 | 0.82 | 2.53 | 4.04 | 2.71 | 1.37 | 0.92 |
| disk 200 m | 18.2 | 0.83 | 2.19 | 4.20 | 2.96 | 1.66 | 1.04 |
| disk 150 m | 15.6 | 0.96 | 2.27 | 4.40 | 3.16 | 1.66 | 1.07 |
| disk 100 m | 12.4 | 0.96 | 2.31 | 4.67 | 3.67 | 1.90 | 1.17 |
| triplets r 25 m | 25.5 | 1.35 | 2.78 | 3.68 | 2.46 | 1.31 | 1.07 |
| triplets r 10 m | 24.3 | 1.81 | 3.00 | 3.72 | 2.36 | 1.28 | 1.22 |
| triplets in disk 150 m | 15.0 | 0.90 | 2.24 | 4.19 | 3.27 | 1.65 | 1.08 |
| run 21 (grid start) | 27.4 | 1.27 | 2.78 | 3.91 | 2.38 | 1.23 | 0.95 |
| run 21 (centre start) | 26.6 | 1.11 | 2.68 | 3.56 | 2.32 | 1.30 | 0.95 |
| run 20 (grid start) | 26.5 | 1.40 | 2.40 | 3.68 | 2.28 | 1.22 | 0.94 |
| run 20 (centre start) | 25.4 | 1.32 | 2.71 | 3.49 | 2.40 | 1.15 | 1.00 |

#### symbolic (5,000 showers): within 0.5° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | LlhamaFit v3 | old DeepSets, untuned | new: seed + correction | plane fit, hits only |
|---|---|---|---|---|---|---|
| grid | 36.6 | 11.6 | 9.4 | 1.0 | 3.7 | 10.2 |
| uniform grid | 35.3 | 12.0 | 9.3 | 0.9 | 2.8 | 9.6 |
| centre blob | 9.4 | 3.2 | 1.7 | 0.3 | 0.6 | 3.5 |
| disk 400 m | 32.9 | 14.4 | 9.6 | 1.2 | 3.2 | 12.8 |
| disk 300 m | 29.0 | 13.4 | 8.6 | 1.1 | 2.7 | 11.0 |
| disk 200 m | 22.2 | 9.6 | 6.0 | 0.9 | 2.5 | 8.4 |
| disk 150 m | 18.3 | 7.0 | 4.2 | 0.9 | 1.7 | 6.5 |
| disk 100 m | 14.4 | 5.5 | 3.4 | 0.5 | 1.4 | 5.2 |
| triplets r 25 m | 37.3 | 8.8 | 7.6 | 0.9 | 3.4 | 9.9 |
| triplets r 10 m | 38.4 | 7.4 | 6.6 | 0.9 | 3.4 | 11.0 |
| triplets in disk 150 m | 18.7 | 7.0 | 4.2 | 0.7 | 1.9 | 6.4 |
| run 21 (grid start) | 39.9 | 12.1 | 9.6 | 1.3 | 3.1 | 12.0 |
| run 21 (centre start) | 39.4 | 12.8 | 9.6 | 1.0 | 3.7 | 12.0 |
| run 20 (grid start) | 35.6 | 11.6 | 10.6 | 1.0 | 4.0 | 10.0 |
| run 20 (centre start) | 36.2 | 11.8 | 9.4 | 1.2 | 3.8 | 9.6 |

#### symbolic (5,000 showers): within 1° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | LlhamaFit v3 | old DeepSets, untuned | new: seed + correction | plane fit, hits only |
|---|---|---|---|---|---|---|
| grid | 36.6 | 22.7 | 16.5 | 3.6 | 10.7 | 19.0 |
| uniform grid | 35.3 | 21.9 | 16.1 | 3.4 | 9.5 | 17.1 |
| centre blob | 9.4 | 5.0 | 3.2 | 0.7 | 1.6 | 5.1 |
| disk 400 m | 32.9 | 22.9 | 15.2 | 4.5 | 9.0 | 20.2 |
| disk 300 m | 29.0 | 19.7 | 13.0 | 4.1 | 7.7 | 17.5 |
| disk 200 m | 22.2 | 13.9 | 8.4 | 3.4 | 6.4 | 12.9 |
| disk 150 m | 18.3 | 10.8 | 6.3 | 2.8 | 5.1 | 9.9 |
| disk 100 m | 14.4 | 8.2 | 4.9 | 1.9 | 3.6 | 8.0 |
| triplets r 25 m | 37.3 | 19.7 | 14.4 | 3.9 | 10.0 | 19.0 |
| triplets r 10 m | 38.4 | 17.0 | 12.9 | 3.9 | 9.6 | 18.8 |
| triplets in disk 150 m | 18.7 | 10.6 | 6.6 | 2.9 | 5.4 | 9.9 |
| run 21 (grid start) | 39.9 | 24.6 | 17.0 | 4.2 | 10.4 | 22.0 |
| run 21 (centre start) | 39.4 | 25.0 | 17.0 | 3.9 | 11.2 | 22.1 |
| run 20 (grid start) | 35.6 | 22.0 | 17.7 | 3.8 | 10.9 | 18.4 |
| run 20 (centre start) | 36.2 | 22.7 | 16.5 | 3.9 | 11.4 | 18.4 |

#### symbolic (5,000 showers): within 0.25° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | LlhamaFit v3 | old DeepSets, untuned | new: seed + correction | plane fit, hits only |
|---|---|---|---|---|---|---|
| grid | 36.6 | 4.2 | 3.5 | 0.3 | 1.2 | 4.1 |
| uniform grid | 35.3 | 5.2 | 4.2 | 0.2 | 0.9 | 4.1 |
| centre blob | 9.4 | 1.9 | 0.8 | 0.1 | 0.2 | 2.5 |
| disk 400 m | 32.9 | 5.9 | 4.0 | 0.2 | 1.0 | 6.1 |
| disk 300 m | 29.0 | 6.7 | 4.3 | 0.2 | 1.2 | 6.0 |
| disk 200 m | 22.2 | 5.4 | 3.1 | 0.3 | 1.0 | 5.1 |
| disk 150 m | 18.3 | 4.2 | 2.3 | 0.2 | 0.7 | 4.3 |
| disk 100 m | 14.4 | 3.4 | 1.8 | 0.1 | 0.6 | 3.6 |
| triplets r 25 m | 37.3 | 2.5 | 2.9 | 0.2 | 1.0 | 4.2 |
| triplets r 10 m | 38.4 | 3.5 | 2.6 | 0.2 | 1.1 | 6.2 |
| triplets in disk 150 m | 18.7 | 3.4 | 2.5 | 0.1 | 0.7 | 4.2 |
| run 21 (grid start) | 39.9 | 4.2 | 4.1 | 0.2 | 0.9 | 5.2 |
| run 21 (centre start) | 39.4 | 4.3 | 4.1 | 0.3 | 1.1 | 5.0 |
| run 20 (grid start) | 35.6 | 4.4 | 4.7 | 0.3 | 1.3 | 4.3 |
| run 20 (centre start) | 36.2 | 4.6 | 4.1 | 0.3 | 1.2 | 4.0 |

#### symbolic (5,000 showers): median of triggered showers [°]

| Layout | Trig. [%] | LlhamaFit v1 | LlhamaFit v3 | old DeepSets, untuned | new: seed + correction | plane fit, hits only |
|---|---|---|---|---|---|---|
| grid | 36.6 | 0.76 | 1.22 | 2.81 | 1.61 | 0.96 |
| uniform grid | 35.3 | 0.72 | 1.22 | 2.86 | 1.68 | 1.05 |
| centre blob | 9.4 | 0.85 | 1.94 | 3.29 | 2.54 | 0.83 |
| disk 400 m | 32.9 | 0.58 | 1.19 | 2.46 | 1.68 | 0.69 |
| disk 300 m | 29.0 | 0.56 | 1.32 | 2.43 | 1.70 | 0.73 |
| disk 200 m | 22.2 | 0.65 | 1.86 | 2.44 | 1.70 | 0.79 |
| disk 150 m | 18.3 | 0.74 | 2.07 | 2.35 | 1.72 | 0.88 |
| disk 100 m | 14.4 | 0.78 | 1.93 | 2.55 | 1.82 | 0.81 |
| triplets r 25 m | 37.3 | 0.94 | 1.50 | 2.94 | 1.75 | 0.97 |
| triplets r 10 m | 38.4 | 1.13 | 1.66 | 2.98 | 1.82 | 1.04 |
| triplets in disk 150 m | 18.7 | 0.82 | 1.93 | 2.37 | 1.66 | 0.91 |
| run 21 (grid start) | 39.9 | 0.75 | 1.33 | 2.88 | 1.68 | 0.89 |
| run 21 (centre start) | 39.4 | 0.74 | 1.27 | 2.80 | 1.62 | 0.85 |
| run 20 (grid start) | 35.6 | 0.74 | 1.01 | 2.80 | 1.53 | 0.95 |
| run 20 (centre start) | 36.2 | 0.74 | 1.20 | 2.76 | 1.56 | 0.97 |

## Test 5: hits-only plane fit as the seed (`recon-t5-hits-seed`)

Seed = plane fit through the hits (mu >= 1 and a time) where it exists (>= 3 hits, i.e. the triggered showers), else
the old seed. Output = seed + learned correction, angle loss, last layer zeroed so the start equals the seed exactly
(`rv_plane_seed.py`, variant `seed_hits`). A: seed swapped only. B: A + per-detector hit flag and log1p(mu).
C: B trained on the 47,698 triggered rows only, 100 passes.

Validation rows, triggered showers:

| Reconstruction | Median [°] | ≤ 0.25° [%] | ≤ 0.5° [%] | ≤ 1° [%] |
|---|---|---|---|---|
| plane fit alone, hits only (the seed) | 1.03 | 25.2 | 35.3 | 49.5 |
| A: hits seed + correction | 0.86 | 25.1 ± 0.9 | 37.0 ± 1.0 | 53.8 ± 1.0 |
| B: A + hit flag and counts | 0.86 | 26.1 ± 0.9 | 38.0 ± 1.0 | 53.4 ± 1.0 |
| C: B, triggered rows only | 0.80 | 25.9 | 38.8 | 55.6 |
| LlhamaFit plane stage alone (two plane fits on the unit sphere, no delay term) | 0.78 | 28.9 ± 0.9 | 41.6 ± 1.0 | 55.0 ± 1.0 |

- The correction adds 2-3 points at 0.5° and 4-6 at 1° to the hits-only seed, nothing at 0.25°.
- The plane stage of LlhamaFit alone (`anafit_cache_rows.py plane`) is better than every network and far better
  than full v1 (17.5 % within 0.5°): the delay term a r² around the centre of the hits is what makes v1 worse here.
  It has not been scored on the 15 fixed layouts.

The 15 fixed layouts (share of all showers; `RVS/combined_t5.md`):
- CORSIKA 8: A, B and C are above the hits-only plane fit on almost every layout (grid 7.5 to 8.3-8.7 %, disk 400 m
  8.0 to 8.8-9.5 %, run 21 grid start 8.8 to 9.5-10.5 % within 0.5°) and above LlhamaFit v1 everywhere except the
  centre blob. B and C are slightly ahead of A; no clear difference between B and C.
- Symbolic (transfer; trained on CORSIKA 8 only): A and B are level with the plane fit or slightly above; LlhamaFit
  v1 stays ahead on the grids and the large disks. C is below B on most layouts.
- Ranking: with these reconstructions the disk 400 m is level with the grid-like layouts on CORSIKA 8, and run 20 /
  run 21 lead.

#### CORSIKA 8 (2,798 showers): within 0.5° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | plane fit, hits only | network, old seed | A: hits seed | B: A + hit flag, counts | C: B, triggered rows only |
|---|---|---|---|---|---|---|---|
| grid | 24.7 | 5.6 | 7.5 | 5.0 | 8.3 | 8.5 | 8.7 |
| uniform grid | 25.4 | 5.9 | 7.6 | 4.7 | 8.6 | 9.4 | 8.9 |
| centre blob | 7.4 | 1.8 | 2.0 | 0.8 | 1.9 | 1.9 | 1.6 |
| disk 400 m | 23.9 | 7.9 | 8.0 | 4.0 | 8.8 | 9.5 | 9.5 |
| disk 300 m | 21.4 | 7.4 | 7.4 | 4.0 | 8.6 | 8.8 | 8.9 |
| disk 200 m | 18.2 | 6.8 | 6.1 | 2.8 | 7.0 | 6.7 | 8.0 |
| disk 150 m | 15.6 | 5.4 | 5.4 | 2.2 | 6.1 | 5.7 | 6.3 |
| disk 100 m | 12.4 | 3.9 | 3.8 | 1.4 | 4.6 | 4.4 | 4.3 |
| triplets r 25 m | 25.5 | 4.6 | 7.8 | 4.8 | 8.6 | 9.1 | 8.9 |
| triplets r 10 m | 24.3 | 4.2 | 7.1 | 4.0 | 7.1 | 8.0 | 7.5 |
| triplets in disk 150 m | 15.0 | 4.8 | 4.9 | 1.9 | 5.6 | 5.7 | 6.2 |
| run 21 (grid start) | 27.4 | 5.5 | 8.8 | 5.4 | 9.5 | 10.5 | 10.2 |
| run 21 (centre start) | 26.6 | 5.6 | 8.0 | 4.9 | 9.0 | 9.6 | 9.6 |
| run 20 (grid start) | 26.5 | 5.0 | 8.8 | 5.5 | 9.4 | 10.1 | 10.6 |
| run 20 (centre start) | 25.4 | 5.4 | 7.8 | 5.1 | 8.1 | 9.0 | 9.2 |

#### CORSIKA 8 (2,798 showers): within 1° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | plane fit, hits only | network, old seed | A: hits seed | B: A + hit flag, counts | C: B, triggered rows only |
|---|---|---|---|---|---|---|---|
| grid | 24.7 | 10.8 | 12.4 | 10.3 | 13.8 | 14.4 | 15.2 |
| uniform grid | 25.4 | 11.5 | 12.8 | 10.0 | 13.7 | 14.1 | 14.3 |
| centre blob | 7.4 | 2.8 | 2.7 | 1.2 | 2.9 | 2.9 | 2.7 |
| disk 400 m | 23.9 | 13.3 | 12.7 | 9.6 | 14.6 | 14.3 | 15.3 |
| disk 300 m | 21.4 | 11.9 | 11.5 | 8.1 | 13.0 | 13.3 | 13.7 |
| disk 200 m | 18.2 | 10.0 | 8.8 | 6.0 | 10.7 | 10.4 | 11.7 |
| disk 150 m | 15.6 | 8.1 | 7.5 | 4.4 | 8.9 | 8.6 | 9.4 |
| disk 100 m | 12.4 | 6.4 | 5.5 | 3.3 | 6.8 | 6.6 | 7.2 |
| triplets r 25 m | 25.5 | 10.0 | 12.3 | 9.6 | 13.9 | 14.0 | 14.3 |
| triplets r 10 m | 24.3 | 7.5 | 10.7 | 9.5 | 12.4 | 11.9 | 12.5 |
| triplets in disk 150 m | 15.0 | 8.0 | 7.0 | 4.8 | 8.8 | 8.5 | 9.5 |
| run 21 (grid start) | 27.4 | 11.7 | 14.0 | 11.4 | 16.0 | 16.6 | 16.6 |
| run 21 (centre start) | 26.6 | 12.2 | 13.6 | 10.1 | 15.7 | 15.7 | 16.4 |
| run 20 (grid start) | 26.5 | 11.0 | 13.9 | 11.1 | 14.8 | 16.1 | 15.7 |
| run 20 (centre start) | 25.4 | 10.9 | 12.7 | 11.3 | 13.8 | 14.1 | 14.9 |

#### CORSIKA 8 (2,798 showers): within 0.25° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | plane fit, hits only | network, old seed | A: hits seed | B: A + hit flag, counts | C: B, triggered rows only |
|---|---|---|---|---|---|---|---|
| grid | 24.7 | 1.9 | 4.9 | 1.9 | 4.8 | 5.0 | 5.0 |
| uniform grid | 25.4 | 2.3 | 4.5 | 2.5 | 4.9 | 5.1 | 5.0 |
| centre blob | 7.4 | 1.1 | 1.5 | 0.4 | 1.3 | 1.3 | 1.3 |
| disk 400 m | 23.9 | 3.2 | 4.9 | 1.7 | 5.3 | 5.6 | 5.6 |
| disk 300 m | 21.4 | 3.3 | 4.4 | 1.7 | 5.1 | 4.9 | 5.0 |
| disk 200 m | 18.2 | 3.4 | 4.0 | 1.4 | 4.2 | 4.3 | 4.5 |
| disk 150 m | 15.6 | 2.5 | 3.5 | 1.3 | 4.0 | 3.7 | 4.1 |
| disk 100 m | 12.4 | 2.4 | 2.5 | 0.8 | 2.9 | 2.5 | 2.6 |
| triplets r 25 m | 25.5 | 1.8 | 5.3 | 2.4 | 5.9 | 5.6 | 5.4 |
| triplets r 10 m | 24.3 | 1.6 | 4.8 | 1.8 | 4.6 | 5.1 | 4.3 |
| triplets in disk 150 m | 15.0 | 2.6 | 3.3 | 1.0 | 3.6 | 3.5 | 3.8 |
| run 21 (grid start) | 27.4 | 2.3 | 5.4 | 2.6 | 5.2 | 6.1 | 5.8 |
| run 21 (centre start) | 26.6 | 2.1 | 5.1 | 2.4 | 5.5 | 5.4 | 5.8 |
| run 20 (grid start) | 26.5 | 2.1 | 5.7 | 2.8 | 5.7 | 6.3 | 6.4 |
| run 20 (centre start) | 25.4 | 2.3 | 5.0 | 2.5 | 5.2 | 5.3 | 5.5 |

#### symbolic (5,000 showers): within 0.5° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | plane fit, hits only | network, old seed | A: hits seed | B: A + hit flag, counts | C: B, triggered rows only |
|---|---|---|---|---|---|---|---|
| grid | 36.6 | 11.6 | 10.2 | 3.7 | 10.4 | 11.0 | 10.5 |
| uniform grid | 35.3 | 12.0 | 9.6 | 2.8 | 9.6 | 10.4 | 9.3 |
| centre blob | 9.4 | 3.2 | 3.5 | 0.6 | 3.0 | 3.3 | 1.4 |
| disk 400 m | 32.9 | 14.4 | 12.8 | 3.2 | 12.9 | 13.9 | 13.0 |
| disk 300 m | 29.0 | 13.4 | 11.0 | 2.7 | 12.6 | 13.0 | 12.4 |
| disk 200 m | 22.2 | 9.6 | 8.4 | 2.5 | 9.8 | 9.6 | 9.0 |
| disk 150 m | 18.3 | 7.0 | 6.5 | 1.7 | 7.7 | 7.4 | 7.0 |
| disk 100 m | 14.4 | 5.5 | 5.2 | 1.4 | 6.1 | 5.5 | 4.7 |
| triplets r 25 m | 37.3 | 8.8 | 9.9 | 3.4 | 9.9 | 11.0 | 9.6 |
| triplets r 10 m | 38.4 | 7.4 | 11.0 | 3.4 | 10.5 | 11.5 | 10.0 |
| triplets in disk 150 m | 18.7 | 7.0 | 6.4 | 1.9 | 7.7 | 7.4 | 7.0 |
| run 21 (grid start) | 39.9 | 12.1 | 12.0 | 3.1 | 12.1 | 13.0 | 12.4 |
| run 21 (centre start) | 39.4 | 12.8 | 12.0 | 3.7 | 12.3 | 12.7 | 11.7 |
| run 20 (grid start) | 35.6 | 11.6 | 10.0 | 4.0 | 10.4 | 11.2 | 9.7 |
| run 20 (centre start) | 36.2 | 11.8 | 9.6 | 3.8 | 9.2 | 10.2 | 9.4 |

#### symbolic (5,000 showers): within 1° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | plane fit, hits only | network, old seed | A: hits seed | B: A + hit flag, counts | C: B, triggered rows only |
|---|---|---|---|---|---|---|---|
| grid | 36.6 | 22.7 | 19.0 | 10.7 | 19.5 | 20.0 | 19.6 |
| uniform grid | 35.3 | 21.9 | 17.1 | 9.5 | 18.4 | 18.4 | 17.6 |
| centre blob | 9.4 | 5.0 | 5.1 | 1.6 | 5.3 | 5.1 | 3.2 |
| disk 400 m | 32.9 | 22.9 | 20.2 | 9.0 | 21.1 | 21.7 | 21.1 |
| disk 300 m | 29.0 | 19.7 | 17.5 | 7.7 | 19.0 | 18.9 | 19.2 |
| disk 200 m | 22.2 | 13.9 | 12.9 | 6.4 | 14.7 | 14.2 | 14.1 |
| disk 150 m | 18.3 | 10.8 | 9.9 | 5.1 | 11.5 | 11.4 | 10.8 |
| disk 100 m | 14.4 | 8.2 | 8.0 | 3.6 | 9.1 | 8.6 | 7.9 |
| triplets r 25 m | 37.3 | 19.7 | 19.0 | 10.0 | 19.6 | 19.9 | 19.9 |
| triplets r 10 m | 38.4 | 17.0 | 18.8 | 9.6 | 19.2 | 19.7 | 18.9 |
| triplets in disk 150 m | 18.7 | 10.6 | 9.9 | 5.4 | 11.6 | 11.2 | 10.9 |
| run 21 (grid start) | 39.9 | 24.6 | 22.0 | 10.4 | 23.0 | 24.0 | 23.3 |
| run 21 (centre start) | 39.4 | 25.0 | 22.1 | 11.2 | 22.4 | 22.9 | 22.3 |
| run 20 (grid start) | 35.6 | 22.0 | 18.4 | 10.9 | 18.9 | 19.3 | 18.4 |
| run 20 (centre start) | 36.2 | 22.7 | 18.4 | 11.4 | 18.8 | 19.3 | 18.5 |

#### symbolic (5,000 showers): within 0.25° [% of all showers]

| Layout | Trig. [%] | LlhamaFit v1 | plane fit, hits only | network, old seed | A: hits seed | B: A + hit flag, counts | C: B, triggered rows only |
|---|---|---|---|---|---|---|---|
| grid | 36.6 | 4.2 | 4.1 | 1.2 | 4.0 | 4.1 | 4.0 |
| uniform grid | 35.3 | 5.2 | 4.1 | 0.9 | 3.8 | 4.2 | 3.6 |
| centre blob | 9.4 | 1.9 | 2.5 | 0.2 | 1.3 | 1.8 | 0.5 |
| disk 400 m | 32.9 | 5.9 | 6.1 | 1.0 | 5.3 | 5.8 | 5.7 |
| disk 300 m | 29.0 | 6.7 | 6.0 | 1.2 | 6.1 | 6.4 | 5.3 |
| disk 200 m | 22.2 | 5.4 | 5.1 | 1.0 | 4.7 | 5.1 | 4.8 |
| disk 150 m | 18.3 | 4.2 | 4.3 | 0.7 | 4.0 | 4.0 | 3.7 |
| disk 100 m | 14.4 | 3.4 | 3.6 | 0.6 | 3.1 | 2.8 | 2.4 |
| triplets r 25 m | 37.3 | 2.5 | 4.2 | 1.0 | 3.5 | 4.6 | 3.6 |
| triplets r 10 m | 38.4 | 3.5 | 6.2 | 1.1 | 5.1 | 5.7 | 4.7 |
| triplets in disk 150 m | 18.7 | 3.4 | 4.2 | 0.7 | 4.0 | 4.1 | 3.8 |
| run 21 (grid start) | 39.9 | 4.2 | 5.2 | 0.9 | 4.6 | 5.2 | 4.7 |
| run 21 (centre start) | 39.4 | 4.3 | 5.0 | 1.1 | 4.6 | 4.9 | 4.8 |
| run 20 (grid start) | 35.6 | 4.4 | 4.3 | 1.3 | 3.7 | 4.1 | 3.9 |
| run 20 (centre start) | 36.2 | 4.6 | 4.0 | 1.2 | 3.3 | 3.7 | 3.8 |

## Open

- LlhamaFit's plane stage alone on the 15 fixed layouts, and as the network's seed.
- The hits-only fit numbers come from the test 4 run and have not been cross-checked independently.
