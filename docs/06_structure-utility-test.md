# Structure-seeking utility: scoring tests on Malata (1-2 Dec)

Not in the paper or the status md. Question: can a utility that counts well-reconstructed showers produce dense
structures (SWGO-like) instead of the even grid that runs 20 and 21 end in? Before any optimization, fixed layouts
were scored to see whether any non-grid layout is ahead. Branch `sig-utility`; files in `tmp_rings/symscore/sig/`.

## Conclusion

- With the kernel's flat-front times, dense layouts win: at 0.5° the 300-400 m disks reconstruct about twice as many
  showers as the grid, on both shower sets.
- With the measured front delay put back, the advantage is gone, even without any random scatter. With delay and
  scatter the grid family leads or ties everywhere, and all 12 hybrid layouts are below the grid.
- The fit's delay exponent is not the limit: a fit with the measured law (r^1.45) is worse for every layout.
- Not tested: a fit that also fits the shower axis position (LlhamaFit v3). v1 fixes the axis at the count-weighted
  centre of the hits; an axis error of 100 m gives a direction error of about 5°.
- On this evidence a utility counting well-reconstructed showers does not produce dense structures. No optimization
  was run.

## Setup

- **Site**: Malata, run 20 setup, 99 detectors of 2 m².
- **Showers**: 2,798 CORSIKA 8 test showers (Hamza's `h5_files_v3/combined_*_test.h5`, each at the decay vertex of the
  run 20 tau with the closest direction, within 3°) and 5,000 symbolic held-out showers
  (`symscore/sym5k/cashed_showers_tau_dual_heldout.pt`). No flow matching.
- **Layouts (27)**: 11 fixed (grid, uniform grid, centre blob, disks 100-400 m, triplets r 10 / 25 m, triplets in a
  150 m disk), run 20 and run 21 results (grid and centre start), 12 hybrids from `scripts/paper2/make_hybrids.py`
  (core + grid, core + disk, graded spirals, cluster grids).
- **Reconstruction**: LlhamaFit v1 (`TAMBOPT_ANA_MODEL=llhama`, `ana_fit_hits.py`). Hits: detectors with at least 1
  expected particle and a time, or Poisson-drawn counts (`--poisson`). Triggered: at least 3 hits.
- **Metric**: share of ALL showers within 0.3° / 0.5° / 1°; a shower without trigger or valid fit counts as a miss.
  Bootstrap errors (500 resamples, paired against the grid) are 0.3-0.9 points; they are in the per-test tables.

## Tests

| Test | Arrival times | Fit delay law | Output |
|---|---|---|---|
| DeepSets | flat front | (network) | `sig_{c8,sym}.json`, `sig_table.py` |
| A | flat front (kernel default) | r² | `A/table_{c8,sym}.md` |
| B | `TAMBOPT_TIME_MODEL=mean`: mean lag + Gaussian, σ² = var / μ + (2 ns)² | r² | `B/table_{c8,sym}.md` |
| C | raw-shower model: delay + first-particle scatter + 2 ns jitter | r² | `C/table_{c8,sym}.md` |
| C0 | raw-shower model, delay only (`--tnoise0`) | r² | `C0/table_{c8,sym}.md` |
| D | as C and C0 | r^1.45 (`TAMBOPT_ANA_DELAY_POW`); `d145s` also the measured width | `D/table_{d145,d145s}_{c8,sym}.md` |

A, C, C0 and D use the same flat-front hit dumps; the times are replaced at the fit stage (CPU). B needed its own
dumps (GPU).

## DeepSets (sig utility)

Per shower q = δ / sqrt(a² + δ²) (SWGO's pointing reward); per energy bin S = Σ(rb q) / (Σ rb)^α / n^(1-α), rb the
trigger probability; geometric mean over 3 bins in log10 E (CORSIKA 8: 2 bins, the third has 2 showers). α = 0 is the
mean over all showers, α = 1 the mean quality of the triggered ones. Relative to the grid [%], δ = 1°:

| Layout | Symbolic α 0 | α 0.5 | α 1 | CORSIKA 8 α 0 | α 0.5 | α 1 |
|---|---|---|---|---|---|---|
| grid | 100 | 100 | 100 | 100 | 100 | 100 |
| uniform grid | 99 | 99 | 99 | 102 | 102 | 101 |
| disk 400 m | 72 | 86 | 101 | 75 | 86 | 99 |
| disk 300 m | 55 | 73 | 96 | 59 | 75 | 95 |
| disk 100 m | 23 | 45 | 88 | 27 | 46 | 78 |
| triplets r 25 m | 92 | 93 | 95 | 96 | 97 | 97 |
| triplets r 10 m | 88 | 89 | 90 | 93 | 93 | 94 |
| centre blob | 15 | 33 | 73 | 18 | 34 | 65 |

The grid family leads at every α and δ; disk 400 m ties only at α = 1. DeepSets reads noise-free energy and time of
every detector, so it gives dense layouts no quality gain; the tests below use the analytical fit.

## Arrival-time scatter in the raw CORSIKA 8 showers

`scripts/diagnostics/c8_raw_time_noise.py` on Hamza's 100 raw showers (50 e-, 50 π+, 24 planes each, read in place
on netscratch). The plane is tiled with 2 m² pads; detected particles are e± and μ± always, photons with probability
0.02. Lag = particle time minus the plane-front time at c. Scatter = 68 % half-width of the first-particle lag among
pads at the same distance, inside one shower plane (median over shower planes). No electronics jitter.

| Distance from axis [m] | Median delay [ns] | Scatter, 1 particle [ns] | LlhamaFit's assumed width [ns] | Mean model's sd, 1-2 particles [ns] |
|---|---|---|---|---|
| 11 | 1.2 | 2.2 | 4.7 | n/a |
| 28 | 3.7 | 4.1 | 4.9 | n/a |
| 45 | 6.5 | 6.5 | 5.6 | 13 |
| 70 | 11 | 9.8 | 8.5 | 28 |
| 112 | 20 | 14 | 17 | 26 |
| 282 | 77 | 41 | 86 | n/a |
| 708 | 327 | 147 | 449 | n/a |

- Scatter ≈ sqrt(2.45² + (0.043 r^1.24)²) ns (within 20 %); delay ≈ 0.023 r^1.45 ns (r in m).
- First-particle scatter falls quickly with the particle count (45 m: 6.5 ns for 1, 1.6 ns for 5-9, 0.4 ns for 30 or
  more); the mean arrival time improves slowly (6.3 to 2.0 ns).
- Energy matters little (14 to 16 ns at 112 m over three decades); depth matters more (18 ns in the first 4 km of
  planes, 12 ns in the last 4 km). The median delay varies by about ±35 % between shower planes.
- The Gaussian mean model (test B) is about twice too wide for single-particle hits at 40-160 m. LlhamaFit's assumed
  width matches near 100 m and is 2-3 times too wide beyond 250 m.
- 16 of 100 showers have thinning weights above 1.5: multi-particle numbers beyond about 150 m are unreliable.

**Time model used in C, C0, D** (`tnoise_model.npz`, `ana_fit_hits.py --tnoise`):
T = t_plane + S · m(r, depth) · Q_r(1 - (1 - u)^(1/n)) + N(0, 2 ns). m: median single-particle lag per distance and
plane depth; Q_r: measured shape of lag / median at that distance, so the term is the first of n independent
particles; S: per-shower factor (sd of ln S 0.16); n: the detector's particle count. It reproduces the measured
single-particle scatter within about 10 %; for several particles it is about 30 % too narrow within 80 m. The times
are relevant although CORSIKA contains them: the kernel's default time is a flat front at c and drops both delay and
scatter.

## Results (analytical fit)

Columns: A flat front; C0 delay only; C delay + scatter; C with Poisson hits; B Gaussian mean model; D fit with
r^1.45 (delay only; delay + scatter). Hits from expected counts unless stated. Best per column in bold. Table by
`scripts/paper2/sig_summary.py`.

#### CORSIKA 8 showers (2798): share of all showers within 1° [%]

| Layout | Trig. [%] | A: flat front | C0: delay only | C: delay + scatter | C, Poisson hits | B: Gaussian model | D: fit r^1.45, delay only | D: fit r^1.45, delay + scatter |
|---|---|---|---|---|---|---|---|---|
| grid | 50 | 25.4 | 13.5 | 6.8 | **8.8** | **6.6** | 6.4 | 4.5 |
| uniform grid | 49 | 23.8 | 15.3 | 8.2 | 8.5 | 6.1 | 8.3 | 4.6 |
| centre blob | 7 | 5.7 | 0.5 | 0.3 | 0.3 | 0.4 | 0.6 | 0.3 |
| disk 400 m | 42 | **30.7** | 12.9 | 7.6 | 6.4 | 5.7 | **9.1** | **5.6** |
| disk 300 m | 34 | 27.3 | 9.2 | 5.1 | 5.0 | 4.4 | 8.8 | 5.1 |
| disk 200 m | 24 | 19.9 | 5.3 | 3.5 | 2.9 | 2.8 | 6.1 | 3.9 |
| disk 150 m | 18 | 14.6 | 3.4 | 2.3 | 2.4 | 2.3 | 3.7 | 2.6 |
| disk 100 m | 12 | 10.7 | 1.8 | 1.3 | 1.2 | 1.4 | 1.9 | 1.6 |
| triplets r 25 m | 53 | 28.2 | 12.3 | 5.5 | 6.0 | 4.5 | 5.1 | 3.8 |
| triplets r 10 m | 56 | 30.5 | 8.8 | 3.0 | 3.9 | 3.0 | 5.8 | 2.4 |
| triplets in disk 150 m | 19 | 14.6 | 3.6 | 2.4 | 2.0 | 2.1 | 3.6 | 2.4 |
| run 21 (grid start) | 56 | 29.6 | 15.2 | **8.5** | 7.7 | 6.5 | 8.1 | 5.5 |
| run 21 (centre start) | 56 | 30.1 | **15.6** | 8.1 | 8.0 | 5.8 | 8.0 | 5.1 |
| run 20 (grid start) | 51 | 26.1 | 14.5 | 8.0 | 8.1 | 6.4 | 7.1 | 5.0 |
| run 20 (centre start) | 50 | 25.2 | 14.8 | 7.8 | 7.9 | 6.6 | 7.5 | 5.2 |
| 11 clusters of 9, r 50 m | 37 | 20.8 | 3.9 | 2.6 | 2.4 | 2.0 | 3.8 | 2.3 |
| 9 clusters of 11, r 100 m | 43 | 25.2 | 8.2 | 4.4 | 4.4 | 3.6 | 6.5 | 3.9 |
| 9 clusters of 11, r 50 m | 36 | 21.9 | 3.8 | 2.2 | 1.9 | 2.1 | 4.8 | 2.4 |
| 9 clusters of 7, r 50 m + grid (36) | 40 | 22.6 | 6.8 | 3.9 | 3.4 | 3.7 | 4.8 | 3.2 |
| core 100 m (33) + disk 400 m | 36 | 25.1 | 9.3 | 5.5 | 4.6 | 4.5 | 7.1 | 4.4 |
| core 100 m (33) + grid (66) | 39 | 19.1 | 8.1 | 5.0 | 5.2 | 4.3 | 5.0 | 3.4 |
| core 100 m (50) + grid (49) | 29 | 14.6 | 4.5 | 3.1 | 3.4 | 3.3 | 3.4 | 2.0 |
| core 200 m (33) + grid (66) | 44 | 23.0 | 10.5 | 6.1 | 6.3 | 5.0 | 6.6 | 4.2 |
| core 200 m (50) + grid (49) | 35 | 21.4 | 8.3 | 5.1 | 5.0 | 4.8 | 6.6 | 4.4 |
| core 50 m (21) + grid (78) | 42 | 20.8 | 9.3 | 5.4 | 5.4 | 5.0 | 5.6 | 3.6 |
| graded spiral 250 m | 26 | 20.2 | 5.8 | 3.2 | 2.5 | 3.2 | 5.6 | 3.3 |
| graded spiral 400 m | 35 | 24.6 | 9.5 | 5.7 | 4.7 | 4.5 | 7.3 | 4.5 |

#### CORSIKA 8 showers (2798): share of all showers within 0.5° [%]

| Layout | Trig. [%] | A: flat front | C0: delay only | C: delay + scatter | C, Poisson hits | B: Gaussian model | D: fit r^1.45, delay only | D: fit r^1.45, delay + scatter |
|---|---|---|---|---|---|---|---|---|
| grid | 50 | 12.1 | 5.6 | 2.2 | 2.3 | 2.5 | 2.1 | 1.0 |
| uniform grid | 49 | 13.1 | 6.0 | 2.3 | **2.6** | 1.8 | 2.7 | 1.4 |
| centre blob | 7 | 5.3 | 0.3 | 0.1 | 0.1 | 0.1 | 0.3 | 0.1 |
| disk 400 m | 42 | 20.1 | 4.9 | 2.0 | 1.9 | 2.4 | 2.7 | 1.8 |
| disk 300 m | 34 | **20.7** | 4.0 | 1.8 | 1.6 | 1.8 | 3.6 | 1.8 |
| disk 200 m | 24 | 16.8 | 3.3 | 1.4 | 1.1 | 1.3 | **4.2** | 1.3 |
| disk 150 m | 18 | 12.0 | 2.2 | 0.9 | 1.3 | 1.1 | 2.3 | 1.0 |
| disk 100 m | 12 | 9.1 | 1.3 | 0.7 | 0.5 | 0.5 | 1.3 | 0.7 |
| triplets r 25 m | 53 | 11.0 | 4.8 | 1.6 | 1.6 | 1.4 | 1.6 | 1.1 |
| triplets r 10 m | 56 | 19.5 | 3.3 | 1.2 | 1.2 | 0.9 | 1.4 | 0.7 |
| triplets in disk 150 m | 19 | 12.1 | 1.8 | 1.1 | 0.7 | 0.8 | 1.6 | 1.0 |
| run 21 (grid start) | 56 | 15.0 | 5.3 | 2.4 | 2.2 | 2.4 | 2.2 | **2.0** |
| run 21 (centre start) | 56 | 14.5 | **6.3** | 2.3 | **2.6** | 1.6 | 2.4 | 1.5 |
| run 20 (grid start) | 51 | 12.8 | 5.5 | **3.1** | 2.5 | 1.8 | 1.8 | 1.4 |
| run 20 (centre start) | 50 | 13.1 | 5.6 | 2.4 | 2.4 | **2.6** | 2.3 | 1.5 |
| 11 clusters of 9, r 50 m | 37 | 11.0 | 1.3 | 0.5 | 0.9 | 0.6 | 1.5 | 0.5 |
| 9 clusters of 11, r 100 m | 43 | 12.4 | 3.5 | 1.4 | 1.2 | 1.5 | 2.0 | 1.1 |
| 9 clusters of 11, r 50 m | 36 | 13.0 | 1.6 | 0.6 | 0.5 | 0.6 | 1.5 | 0.8 |
| 9 clusters of 7, r 50 m + grid (36) | 40 | 11.6 | 2.3 | 1.4 | 1.2 | 1.3 | 1.3 | 0.8 |
| core 100 m (33) + disk 400 m | 36 | 16.7 | 3.8 | 1.8 | 1.1 | 1.6 | 2.6 | 1.3 |
| core 100 m (33) + grid (66) | 39 | 10.9 | 2.7 | 1.6 | 1.6 | 1.7 | 2.0 | 1.2 |
| core 100 m (50) + grid (49) | 29 | 9.1 | 1.6 | 1.0 | 0.9 | 1.1 | 1.3 | 0.9 |
| core 200 m (33) + grid (66) | 44 | 13.4 | 3.6 | 1.8 | 2.1 | 2.0 | 2.3 | 1.5 |
| core 200 m (50) + grid (49) | 35 | 14.4 | 3.2 | 1.5 | 1.3 | 1.9 | 2.7 | 1.3 |
| core 50 m (21) + grid (78) | 42 | 11.6 | 3.4 | 1.9 | 1.6 | 1.6 | 1.8 | 0.9 |
| graded spiral 250 m | 26 | 15.3 | 2.0 | 1.0 | 0.9 | 1.2 | 1.8 | 1.0 |
| graded spiral 400 m | 35 | 17.0 | 3.8 | 1.6 | 1.2 | 1.9 | 2.6 | 1.7 |

Median error of the triggered showers [°], CORSIKA 8 showers: grid 0.96 / 1.92 / 3.25; disk 400 m 0.52 / 1.83 / 2.87; disk 100 m 0.18 / 6.18 / 8.63 (A / C0 / C)

#### symbolic showers (5000): share of all showers within 1° [%]

| Layout | Trig. [%] | A: flat front | C0: delay only | C: delay + scatter | C, Poisson hits | B: Gaussian model | D: fit r^1.45, delay only | D: fit r^1.45, delay + scatter |
|---|---|---|---|---|---|---|---|---|
| grid | 65 | 36.3 | 31.5 | 19.4 | 17.9 | 17.5 | 14.9 | 11.6 |
| uniform grid | 64 | 33.6 | 31.3 | 18.5 | 17.3 | 17.2 | 15.2 | 11.8 |
| centre blob | 7 | 6.3 | 0.9 | 0.5 | 0.5 | 1.2 | 1.0 | 0.7 |
| disk 400 m | 50 | 41.2 | 26.4 | 17.5 | 14.4 | 18.3 | **21.2** | **14.9** |
| disk 300 m | 39 | 34.1 | 17.3 | 12.5 | 10.3 | 13.9 | 18.0 | 12.1 |
| disk 200 m | 25 | 22.0 | 8.4 | 6.6 | 5.2 | 8.3 | 9.5 | 7.2 |
| disk 150 m | 19 | 16.2 | 4.9 | 4.0 | 3.5 | 5.8 | 5.6 | 4.2 |
| disk 100 m | 13 | 11.8 | 2.6 | 2.0 | 1.7 | 3.9 | 2.7 | 1.9 |
| triplets r 25 m | 66 | 37.8 | 24.8 | 12.5 | 11.9 | 12.7 | 10.0 | 7.5 |
| triplets r 10 m | 69 | 37.1 | 20.7 | 7.1 | 7.1 | 6.0 | 8.7 | 3.4 |
| triplets in disk 150 m | 19 | 16.6 | 5.2 | 4.3 | 3.6 | 6.0 | 6.0 | 4.5 |
| run 21 (grid start) | 74 | **43.0** | **35.6** | **20.6** | **18.5** | **19.0** | 16.4 | 12.2 |
| run 21 (centre start) | 74 | 41.2 | 34.6 | 19.6 | 17.8 | **19.0** | 17.1 | 12.2 |
| run 20 (grid start) | 67 | 35.6 | 33.2 | 18.8 | 18.4 | 17.2 | 14.6 | 10.8 |
| run 20 (centre start) | 67 | 35.5 | 34.4 | 20.6 | 18.0 | 17.9 | 14.8 | 11.5 |
| 11 clusters of 9, r 50 m | 41 | 28.1 | 8.8 | 4.9 | 4.5 | 6.2 | 8.5 | 4.9 |
| 9 clusters of 11, r 100 m | 48 | 32.9 | 15.3 | 9.7 | 8.4 | 11.0 | 12.6 | 8.5 |
| 9 clusters of 11, r 50 m | 39 | 28.3 | 7.0 | 4.6 | 4.2 | 5.6 | 7.9 | 4.8 |
| 9 clusters of 7, r 50 m + grid (36) | 46 | 26.4 | 13.5 | 8.4 | 8.7 | 9.3 | 8.7 | 6.0 |
| core 100 m (33) + disk 400 m | 45 | 32.6 | 19.5 | 12.8 | 11.1 | 14.8 | 14.7 | 10.5 |
| core 100 m (33) + grid (66) | 47 | 23.4 | 18.0 | 11.3 | 10.6 | 12.2 | 9.2 | 6.8 |
| core 100 m (50) + grid (49) | 34 | 16.8 | 10.7 | 6.9 | 6.7 | 8.7 | 5.5 | 4.7 |
| core 200 m (33) + grid (66) | 52 | 30.1 | 22.7 | 14.3 | 13.6 | 14.7 | 13.4 | 9.1 |
| core 200 m (50) + grid (49) | 41 | 25.6 | 16.5 | 10.9 | 10.3 | 12.4 | 11.5 | 8.6 |
| core 50 m (21) + grid (78) | 54 | 26.4 | 22.5 | 14.0 | 12.3 | 13.3 | 10.1 | 7.7 |
| graded spiral 250 m | 28 | 23.8 | 10.9 | 7.5 | 5.8 | 8.9 | 10.9 | 8.1 |
| graded spiral 400 m | 43 | 31.9 | 21.1 | 13.9 | 11.6 | 14.7 | 15.9 | 11.0 |

#### symbolic showers (5000): share of all showers within 0.5° [%]

| Layout | Trig. [%] | A: flat front | C0: delay only | C: delay + scatter | C, Poisson hits | B: Gaussian model | D: fit r^1.45, delay only | D: fit r^1.45, delay + scatter |
|---|---|---|---|---|---|---|---|---|
| grid | 65 | 19.2 | 13.2 | 6.5 | **5.8** | 6.3 | 5.5 | 3.9 |
| uniform grid | 64 | 18.9 | 12.7 | 6.3 | 5.7 | 6.5 | 5.8 | 3.9 |
| centre blob | 7 | 5.5 | 0.5 | 0.2 | 0.2 | 0.6 | 0.6 | 0.2 |
| disk 400 m | 50 | **30.4** | 12.7 | 6.6 | 5.3 | **8.0** | 9.1 | **5.0** |
| disk 300 m | 39 | 26.6 | 10.1 | 5.0 | 4.3 | 6.9 | **9.9** | 4.9 |
| disk 200 m | 25 | 17.8 | 5.9 | 3.1 | 2.1 | 4.0 | 6.3 | 3.2 |
| disk 150 m | 19 | 13.5 | 3.2 | 1.9 | 1.4 | 2.9 | 3.4 | 2.0 |
| disk 100 m | 13 | 9.7 | 1.6 | 1.1 | 0.6 | 1.7 | 1.7 | 1.0 |
| triplets r 25 m | 66 | 13.4 | 10.8 | 4.1 | 3.3 | 4.1 | 3.3 | 2.2 |
| triplets r 10 m | 69 | 24.0 | 7.9 | 2.0 | 2.0 | 1.9 | 2.8 | 0.9 |
| triplets in disk 150 m | 19 | 13.4 | 2.9 | 1.9 | 1.3 | 3.0 | 3.2 | 1.9 |
| run 21 (grid start) | 74 | 21.6 | **14.7** | **6.7** | 5.4 | 6.7 | 5.9 | 4.0 |
| run 21 (centre start) | 74 | 20.5 | 14.4 | 6.4 | 5.4 | 6.9 | 6.3 | 3.8 |
| run 20 (grid start) | 67 | 17.3 | 12.9 | 5.9 | 5.5 | 5.7 | 4.9 | 3.3 |
| run 20 (centre start) | 67 | 18.5 | 13.4 | 6.1 | 5.7 | 6.2 | 5.3 | 3.4 |
| 11 clusters of 9, r 50 m | 41 | 13.7 | 3.9 | 1.5 | 1.3 | 2.0 | 3.6 | 1.4 |
| 9 clusters of 11, r 100 m | 48 | 17.4 | 6.9 | 3.4 | 3.1 | 4.4 | 5.0 | 2.8 |
| 9 clusters of 11, r 50 m | 39 | 14.1 | 3.1 | 1.5 | 1.3 | 1.7 | 3.0 | 1.6 |
| 9 clusters of 7, r 50 m + grid (36) | 46 | 12.4 | 5.0 | 2.5 | 2.6 | 3.1 | 2.7 | 1.9 |
| core 100 m (33) + disk 400 m | 45 | 22.4 | 8.5 | 4.4 | 3.5 | 6.5 | 5.6 | 3.7 |
| core 100 m (33) + grid (66) | 47 | 12.8 | 7.1 | 3.3 | 2.8 | 4.2 | 3.1 | 2.1 |
| core 100 m (50) + grid (49) | 34 | 9.5 | 4.4 | 2.3 | 2.1 | 3.4 | 2.3 | 1.5 |
| core 200 m (33) + grid (66) | 52 | 17.1 | 9.4 | 4.9 | 4.1 | 6.0 | 4.8 | 2.6 |
| core 200 m (50) + grid (49) | 41 | 16.7 | 7.1 | 3.8 | 3.3 | 5.5 | 5.3 | 3.0 |
| core 50 m (21) + grid (78) | 54 | 13.4 | 8.9 | 4.7 | 4.1 | 4.6 | 3.4 | 2.2 |
| graded spiral 250 m | 28 | 17.5 | 4.9 | 3.0 | 2.2 | 4.5 | 4.7 | 2.6 |
| graded spiral 400 m | 43 | 23.3 | 9.3 | 4.8 | 3.7 | 6.4 | 6.7 | 4.2 |

Median error of the triggered showers [°], symbolic showers: grid 0.86 / 1.02 / 1.59; disk 400 m 0.33 / 0.94 / 1.47; disk 100 m 0.19 / 4.27 / 4.71 (A / C0 / C)

## Notes on the results

- **Delay, not scatter, removes the density advantage**: disk 300 m on CORSIKA 8 goes 27.3 -> 9.2 -> 5.1 % within 1°
  (A -> C0 -> C), the grid 25.4 -> 13.5 -> 6.8 %. A compact group off the axis sees a slanted piece of the curved
  front and reads it as a tilted shower.
- **10 m triplets**: with flat-front times they keep the grid's trigger share and reach the disks' precision (within
  0.5°: 19.5 vs 12.1 % on CORSIKA 8, 24.0 vs 19.2 % on symbolic). With realistic times they fall below half the grid.
- **B and C agree** on the ranking, so the conclusion does not depend on the noise shape.
- **Fit with r^1.45 (D)**: worse for every layout (grid within 1°: 6.8 -> 4.5 % on CORSIKA 8, 19.4 -> 11.6 % on
  symbolic); the disks lose less and are level with or ahead of the grid there, but below the r² fit's best numbers.
  Using the measured timing width as well (`d145s`) changes nothing beyond the errors.
- **No low-energy gain from density** (DeepSets job, lowest energy bin): the grid triggers 64 % of CORSIKA 8 showers,
  disk 400 m 49 %.

## Open

- LlhamaFit v3 (axis position fitted) under C and C0; CPU only.
- The model treats particles in one detector as independent (slightly optimistic for multi-particle hits).
- The symbolic showers were given the CORSIKA 8 time model; their own lags were not checked.
- No optimization with any of these utilities was run; paper 3 is on hold.

## Reproduce

All job scripts are in `tmp_rings/symscore/sig/` (job IDs in `jobs.txt`):

| Step | Script | Partition, time |
|---|---|---|
| DeepSets sig scores | `score_{c8,sym}.sh` | gpu_test, 12 / 36 min |
| Hybrid layouts | `hyb.sh` | test, 1 min |
| A: fits on existing dumps; hybrids | `fitA.sh`; `dumpA.sh`, `fitA2.sh` | test 4 min; gpu_test 11 / 40 min, test 3 min |
| B | `dumpB.sh`, `fitB.sh` | gpu_test 26 / 84 min, test 3-5 min |
| Raw-shower timing and time model | `tmp_rings/timing/raw/run.sh` | test, 2 min |
| Shower frames | `frames.sh` | test, 2 min |
| C, C0, D | `fitC.sh`, `fitC0.sh`, `fitD.sh` | test, 2-6 min each |
| Summary table | `python scripts/paper2/sig_summary.py` | test, seconds |
