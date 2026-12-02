# Improving the DeepSets reconstruction: validation plan (2 Dec)

Plan only; nothing in it has been run. Branch `time-encoding` (from `nearest-point`). Files in
`tmp_rings/symscore/sig/` on lab storage.

## Context

Request: test a better time encoding for the DeepSets reconstruction, check whether that is the best thing to do, and
validate what can be validated before any fine-tune.

Findings from reading the code, logs and score files:

1. **The time input is already linear.** The reconstruction uses `reltime1`: the time difference in ns to the earliest
   bright detector (`modules/surrogates/recon.py`). Extra fine-scale copies (tanh(dt / 30 ns), ...) have a weak basis:
   a plane fit is linear in the time differences, and a linear input does not lose small differences.
2. **The training loss barely sees precision.** Run 20 reconstruction, validation loss 0.043 = energy 0.025 +
   direction 0.018 (rms 7.8°, outliers). A typical shower (1.3°) contributes 0.0005, about 1 %
   (`recon_train_log.json`). The nearest-point fine-tune confirms it: lower loss (0.087 against 0.097), worse angles
   (2.4° against 1.4°). A fine-tune with the same loss, a tenth of the learning rate, and judged by that loss could
   not answer the question.
3. **Normal-kernel inputs hold far more than the network uses.** The kernel's default time is an exact plane front
   (`modules/optimize/timing.py`), at about 80 % of detectors in the training data, also where no particle is
   expected. A straight-line fit through them should give about 0°; DeepSets gives 1.5° over all showers and 1.4° for
   triggered ones (`DS/c8_normal.json`). Not checked on this branch. Consequence: a perfect reconstruction there makes
   "within 1°" equal to the trigger share, so that input world cannot show a density gain. The inputs worth improving
   are the nearest-point ones of doc 07.
4. **Targets on nearest-point inputs** (CORSIKA 8, share of all showers):

| Reconstruction | Layout | Median, triggered [°] | ≤ 0.5° [%] | ≤ 1° [%] |
|---|---|---|---|---|
| LlhamaFit v1 | grid | 1.19 | 5.6 | 10.8 |
| LlhamaFit v1 | disk 400 m | 0.84 | 7.9 | 13.3 |
| DeepSets, untuned (`ft20`) | grid | 3.63 | 0.6 | 1.6 |
| DeepSets, fine-tuned (`ft20_nearest`) | grid | 2.36 | 1.0 | 3.8 |
| DeepSets, fine-tuned (`ft20_nearest`) | disk 400 m | 2.52 | 1.0 | 3.0 |

Conclusion: the fine-scale-time fine-tune on the normal kernel is not the best next step. First measure what limits
the network (no training), then run one training comparison whose variants are chosen by those measurements.

## Stage A: validation, no training

About 1.5 h, of which about 25 min jobs.

**Code**
- `scripts/paper2/score_all.py`, dump mode: also save the energy channel the network sees (`E = out[..., 0]`). One
  line; `ana_fit_hits.py` ignores the extra key.
- New `scripts/diagnostics/recon_probe.py <recon dir> <dump.pt> ... [--frames frames.npy]`, CPU, one markdown table
  per dump (layout).

This branch uses nearest-point inputs only (the single closest cloud point per species). No time noise or jitter is
added anywhere: the time is that point's own lag, and the kernel's spread between points is only an estimate.

**A1, what the inputs allow** (no network)
- (a) least-squares plane through all timed detectors, 3-D positions;
- (b) the same without detector height (`analytic_reco._lsq_seed`: in-plane part + unit norm);
- (c) plane through hits only (at least 1 expected particle);
- (d) nearest-point inputs: LlhamaFit timing fit with the true axis position (shower frames) instead of the
  count-weighted centre of the hits (`AR.fit_plane` twice, then `AR.fit_timing(core=true)`).

**A3, what the network does with time** (inputs rebuilt as [x, y, E, log1p t])
- baseline error; must reproduce `score_all.py` (grid median 2.36°, nearest-point fine-tuned);
- tilt response: times shifted as for a direction rotated by 0.1 / 0.3 / 1 / 3°, slope of predicted against applied
  rotation;
- times only on hits (T = 0 where fewer than 1 expected particle);
- error against the number of timed detectors and their spread.

**Jobs**
- Dumps: 4 layouts (grid, disk 400 m, disk 100 m, run 21 grid start), nearest-point inputs only (N1 settings: one
  closest point, energy weight 1, its lag, no noise), on the 2,798 CORSIKA 8 test showers. One gpu_test job of about
  10 min (pattern of `dumpN1.sh`), into `P/`.
- Probes: `srun -p test`, about 10 min. Reconstruction `c8ft/ft20_nearest`; frames `frames_c8.npy`.

**Decision rules, fixed before the numbers**

| Measurement | Outcome | Consequence |
|---|---|---|
| A1a: plane-fit median | below the network's 2.36° | the plane seed alone already helps: seed variant justified |
| A3 tilt slope at 0.1-0.3° | 0.8 or more | network resolves ns differences: fine-time features dropped, the uncommitted `reltime1f` edits reverted |
| A3 tilt slope at 0.1-0.3° | below 0.5, rising with angle | fine-time variant stays in stage B |
| A1b against A1a | height-free fit worse by 1° or more | height-input variant in stage B |
| A1d, nearest-point: true-axis fit against v1 | much better (median below 0.5°) | axis position is the limit: stage B's seed variant must estimate it; a better core in LlhamaFit becomes an analytic alternative |
| any | baseline not reproduced | stop and report |

Short report after stage A, then stage B without waiting unless the last row applies.

## Stage B: one paired training comparison on nearest-point inputs

About 3-4 h, of which about 1.5 h jobs.

**Cache, once**
- `FT_CACHE=<file>` mode in `scripts/paper2/ft_c8.py`: reuses its shower loading, tau matching, train / validation
  split, zoo layouts and kernel call (`TAMBOPT_UTILITY=swgo_trigger`, so the expected counts are computed).
- 28,500 training showers × 8 random layouts + 1,500 validation showers × 8 fixed layouts; per row x, y, height, E,
  T, expected counts, target.
- Two gpu_test jobs of 4 passes each (about 30 min), about 0.6 GB. Without the cache every variant would cost about
  2 h of kernel passes.

**Variants**, new `scripts/paper2/recon_variants.py`
- All from the same start (`ft20_nearest`), same rows, order, seed and steps: 30 passes, batch 256, AdamW 3e-5, weight
  decay 0.03, about 10 min each.
- Features are built in the script; new input columns start at zero weight (`recon.widen_ckpt`), so every variant
  gives the control's output before training (asserted).

| Variant | Loss | Extra inputs |
|---|---|---|
| control | squared error, as now | none |
| loss | 1 - d / sqrt(angle² + d²), d = 0.5° (the sig utility's reward), + 0.1 × the current loss | none |
| loss + plane seed | as above | plane-fit direction (all timed; count-weighted); per detector its time residual to that plane, its distance from the count-weighted centre across the fitted axis, its height |
| loss + fine time (only if stage A keeps it) | as above | tanh(dt / 30 ns), tanh(dt / 300 ns) |
| loss + height (only if stage A keeps it) | as above | detector height |

**Readout**
- Validation rows, triggered showers (at least 3 detectors with at least 1 expected particle and a time): median,
  share within 0.25 / 0.5 / 1°, bootstrap error paired against the control.

**Winner** (above the control by more than 2σ at 0.5°)
- Ported as an input mode into `modules/surrogates/recon.py`, with the surface height map stored in the checkpoint
  (`modules/geometry/surface.SurfaceUpMap`).
- Check that the ported model reproduces the variant's validation predictions.
- Then the 15-layout table (`scoreDSft.sh` pattern) next to LlhamaFit's N1 table. Target: at least the fit's 10.8 %
  (grid) and 13.3 % (disk 400 m) within 1°.

## Not in this plan

- The normal-kernel fine-tune with fine-time features (replaced by the above).
- Retraining from scratch.
- Realistic time scatter (test C inputs).
- The Fisher-resolution utility.
- Symbolic showers (CORSIKA 8 only).

## Verification

- Probe baseline equals `score_all.py`'s medians (same showers, same reconstruction) before any probe result is used.
- Cache: one batch recomputed with the kernel must equal the cached rows.
- Variants: identical output to the control before training; control's validation numbers close to `ft20_nearest`'s.
- Ported winner: same validation predictions as the script version, then scored with the unchanged `score_all.py`.

## State (2 Dec)

- Uncommitted on `time-encoding`: `modules/surrogates/recon.py` (`reltime1f`, `widen_ckpt`) and
  `scripts/paper2/ft_c8.py` (`FT_INPUT_MODE`); default behaviour unchanged. `widen_test.py` on lab storage was written
  and never ran to completion.
- Finished: `DS/table_{c8,sym}_{normal,nearest}.md`, `DS/table_c8_nearest_ft.md`, `c8ft/ft20_nearest`. Not yet in
  doc 07.
