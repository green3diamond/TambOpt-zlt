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

## Open

- Seed the network with the hits-only plane fit, angle loss, and compare with that fit alone.
- 15-layout tables (share of all showers) for the best variant and for the hits-only plane fit.
- The hits-only fit numbers come from the test 4 run and have not been cross-checked independently.
