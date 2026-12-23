# Nearest-point kernel: time and energy from the closest cloud point (2 Dec)

Follow-up to `06_structure-utility-test.md`. Question: how do the layouts score when each detector reads only the
closest cloud point, with no smearing over neighbours and no added time noise? Branch `nearest-point`; files in
`tmp_rings/symscore/sig/N1/`.

## Conclusion

- With the nearest point's own time and no noise, the 300-400 m disks lead the grid again at tight cuts, on both
  shower sets: within 0.5° by 2.3 ± 0.6 points (CORSIKA 8) and 2.8 ± 0.6 (symbolic); within 0.25° they have about
  1.6-1.7 times the grid's share.
- At 1° the advantage is gone: disk 400 m ties the grid and the run 21 layouts are level or best.
- The gain is much smaller than with the flat front (test A: 8-11 points at 0.5°) and larger than with the raw-shower
  delay (tests C0, C: none).
- The energy scale is not the normal one (trigger share about half), and with Poisson hits the result is not usable.
  This is an optimistic timing case, not a replacement for test C.

## What the kernel does (`TAMBOPT_KERNEL_NEAREST=1 TAMBOPT_KERNEL_NEAREST_W1=1`, off by default)

Per detector and species, one cloud point: the one with the largest kernel weight (ring Gaussian x plane weight),
i.e. the closest in distance from the axis and in plane.

- **Energy**: that point's full cell energy with weight 1 (no Gaussian or plane factor) if the detector lies within
  the point's width h (10-50 m) of its ring radius, else 0. The cutoff is needed: without it every detector would
  take the full energy of some point however far away.
- **Time**: T = t_plane + lag of that point (its time minus its own plane's front time, which is the point's absolute
  time carried along the axis at c to the detector's depth). Species are mixed by their expected counts. The group
  variance is 0, and the run used `TAMBOPT_TIME_NOISE=0`: nothing is drawn, no jitter.
- Everything else as test B of doc 06: `TAMBOPT_TIME_MODEL=mean`, LlhamaFit v1 (r² delay law), 15 layouts (11 fixed,
  run 20 and run 21), 2,798 CORSIKA 8 and 5,000 symbolic showers, share of ALL showers.

## Density of cloud points in the scoring showers

Measured on 300 showers per species, per plane. Points sit on a 10 m grid (nearest neighbour 10.0 m); a full grid
would be one point per 100 m².

| Distance from axis | CORSIKA 8 e | CORSIKA 8 μ | CORSIKA 8 γ | Symbolic e | Symbolic μ | Symbolic γ |
|---|---|---|---|---|---|---|
| 0-30 m | one per 113 m² | 283 m² | 105 m² | 157 m² | 113 m² | 129 m² |
| 30-100 m | 371 m² | 1,243 m² | 238 m² | 681 m² | 289 m² | 340 m² |
| 100-300 m | 4,054 m² | 6,981 m² | 1,359 m² | 7,854 m² | 1,142 m² | 1,758 m² |
| 300-1,000 m | 204,000 m² | 102,000 m² | 46,000 m² | 476,000 m² | 11,600 m² | 65,700 m² |
| Points per shower (median) | 4,096 | 2,068 | 8,064 | 2,000 | 16,798 | 6,000 |

Near the axis the normal kernel sums about six points within its 10 m width; beyond 100 m it mostly reads one or
two. So the nearest-point kernel changes the response most near the axis. These are densities in the plane; the
kernel itself uses only each point's distance from the axis (a ring).

## Caveats

- **Energy scale**: weight 1 gives roughly a sixth of the normal energy near the axis and more than the normal
  energy far out. Trigger share on the grid: 24.7 % (normal 49.6 %) on CORSIKA 8, 36.6 % (normal 64.8 %) on symbolic.
- **Poisson hits are not usable**: a detector up to 50 m from a lone point gets its full energy, so detectors with a
  small expected count fire at random (centre blob triggers 52 % on CORSIKA 8, 18 % with the normal kernel).
- **Scatter between particles is missing**: a point's time is one value per 10 m cell. For a detector hit by one
  particle the raw showers give about 14 ns of scatter at 110 m (doc 06), which a single point cannot reproduce.
  Whether a cell's stored time is the mean or the earliest of its particles was not checked.
- **First attempt, deleted**: energy = the nearest point's deposit times its kernel weight. Almost no shower
  triggered (grid 3.3 % on CORSIKA 8), so the results were removed.
- Fit results shift by about 0.1 point with the thread count (2 threads here, as in doc 06).

## Results: hits from expected counts

Bootstrap errors (500 resamples). Best per column in bold. Tables by `scripts/paper2/sig_ps_table.py`, which now also
gives the share within 0.25°.
#### N1 c8, LlhamaFit v1, nearest-point kernel (energy weight 1), no time noise, hits exp (2798 showers; per energy bin [2024, 772, 2]; bins used: low E, mid E)

| Layout | Trig. [%] | Median, trig. [°] | ≤ 0.25° [%] | ≤ 0.3° [%] | ≤ 0.5° [%] | ≤ 1° [%] | ≤ 0.5° minus grid [points] |
|---|---|---|---|---|---|---|---|
| grid | 24.7 | 1.19 | 1.9 ± 0.3 | 2.5 ± 0.3 | 5.6 ± 0.4 | 10.8 ± 0.6 | 0 |
| uniform grid | 25.4 | 1.22 | 2.3 ± 0.3 | 3.2 ± 0.3 | 5.9 ± 0.4 | 11.5 ± 0.6 | +0.3 ± 0.5 |
| centre blob | 7.4 | 1.52 | 1.1 ± 0.2 | 1.3 ± 0.2 | 1.8 ± 0.3 | 2.8 ± 0.3 | -3.8 ± 0.5 |
| disk 400 m | 23.9 | 0.84 | 3.2 ± 0.3 | **4.1 ± 0.4** | **7.9 ± 0.5** | **13.3 ± 0.6** | +2.3 ± 0.6 |
| disk 300 m | 21.4 | 0.82 | 3.3 ± 0.3 | 4.0 ± 0.4 | 7.4 ± 0.5 | 11.9 ± 0.6 | +1.8 ± 0.6 |
| disk 200 m | 18.2 | 0.83 | **3.4 ± 0.3** | 4.0 ± 0.4 | 6.8 ± 0.5 | 10.0 ± 0.6 | +1.1 ± 0.6 |
| disk 150 m | 15.6 | 0.96 | 2.5 ± 0.3 | 3.1 ± 0.3 | 5.4 ± 0.4 | 8.1 ± 0.5 | -0.3 ± 0.6 |
| disk 100 m | 12.4 | 0.96 | 2.4 ± 0.3 | 2.8 ± 0.3 | 3.9 ± 0.4 | 6.4 ± 0.5 | -1.8 ± 0.5 |
| triplets r 25 m | 25.5 | 1.35 | 1.8 ± 0.2 | 2.3 ± 0.3 | 4.6 ± 0.4 | 10.0 ± 0.5 | -1.1 ± 0.5 |
| triplets r 10 m | 24.3 | 1.81 | 1.6 ± 0.2 | 2.0 ± 0.3 | 4.2 ± 0.4 | 7.5 ± 0.5 | -1.4 ± 0.5 |
| triplets in disk 150 m | 15.0 | 0.90 | 2.6 ± 0.3 | 3.3 ± 0.3 | 4.8 ± 0.4 | 8.0 ± 0.5 | -0.9 ± 0.6 |
| run 21 (grid start) | 27.4 | 1.27 | 2.3 ± 0.3 | 3.0 ± 0.3 | 5.5 ± 0.4 | 11.7 ± 0.6 | -0.2 ± 0.5 |
| run 21 (centre start) | 26.6 | 1.11 | 2.1 ± 0.3 | 2.9 ± 0.3 | 5.6 ± 0.4 | 12.2 ± 0.6 | -0.1 ± 0.5 |
| run 20 (grid start) | 26.5 | 1.40 | 2.1 ± 0.3 | 2.7 ± 0.3 | 5.0 ± 0.4 | 11.0 ± 0.6 | -0.6 ± 0.5 |
| run 20 (centre start) | 25.4 | 1.32 | 2.3 ± 0.3 | 3.0 ± 0.3 | 5.4 ± 0.4 | 10.9 ± 0.6 | -0.3 ± 0.5 |

#### N1 sym, LlhamaFit v1, nearest-point kernel (energy weight 1), no time noise, hits exp (5000 showers; per energy bin [2001, 2094, 905]; bins used: low E, mid E, high E)

| Layout | Trig. [%] | Median, trig. [°] | ≤ 0.25° [%] | ≤ 0.3° [%] | ≤ 0.5° [%] | ≤ 1° [%] | ≤ 0.5° minus grid [points] |
|---|---|---|---|---|---|---|---|
| grid | 36.6 | 0.76 | 4.2 ± 0.3 | 5.7 ± 0.3 | 11.6 ± 0.4 | 22.7 ± 0.6 | 0 |
| uniform grid | 35.3 | 0.72 | 5.2 ± 0.3 | 6.7 ± 0.4 | 12.0 ± 0.5 | 21.9 ± 0.6 | +0.5 ± 0.5 |
| centre blob | 9.4 | 0.85 | 1.9 ± 0.2 | 2.3 ± 0.2 | 3.2 ± 0.3 | 5.0 ± 0.3 | -8.3 ± 0.5 |
| disk 400 m | 32.9 | 0.58 | 5.9 ± 0.3 | 7.5 ± 0.4 | **14.4 ± 0.5** | 22.9 ± 0.6 | +2.8 ± 0.6 |
| disk 300 m | 29.0 | 0.56 | **6.7 ± 0.3** | **8.6 ± 0.4** | 13.4 ± 0.5 | 19.7 ± 0.6 | +1.8 ± 0.7 |
| disk 200 m | 22.2 | 0.65 | 5.4 ± 0.3 | 6.5 ± 0.4 | 9.6 ± 0.4 | 13.9 ± 0.5 | -2.0 ± 0.6 |
| disk 150 m | 18.3 | 0.74 | 4.2 ± 0.3 | 4.9 ± 0.3 | 7.0 ± 0.4 | 10.8 ± 0.5 | -4.5 ± 0.6 |
| disk 100 m | 14.4 | 0.78 | 3.4 ± 0.3 | 4.0 ± 0.3 | 5.5 ± 0.3 | 8.2 ± 0.4 | -6.1 ± 0.5 |
| triplets r 25 m | 37.3 | 0.94 | 2.5 ± 0.2 | 3.8 ± 0.3 | 8.8 ± 0.4 | 19.7 ± 0.6 | -2.7 ± 0.5 |
| triplets r 10 m | 38.4 | 1.13 | 3.5 ± 0.3 | 4.2 ± 0.3 | 7.4 ± 0.4 | 17.0 ± 0.6 | -4.1 ± 0.5 |
| triplets in disk 150 m | 18.7 | 0.82 | 3.4 ± 0.3 | 4.2 ± 0.3 | 7.0 ± 0.4 | 10.6 ± 0.4 | -4.5 ± 0.5 |
| run 21 (grid start) | 39.9 | 0.75 | 4.2 ± 0.3 | 6.0 ± 0.3 | 12.1 ± 0.5 | 24.6 ± 0.6 | +0.6 ± 0.5 |
| run 21 (centre start) | 39.4 | 0.74 | 4.3 ± 0.3 | 6.0 ± 0.3 | 12.8 ± 0.5 | **25.0 ± 0.6** | +1.3 ± 0.6 |
| run 20 (grid start) | 35.6 | 0.74 | 4.4 ± 0.3 | 5.8 ± 0.3 | 11.6 ± 0.5 | 22.0 ± 0.6 | +0.1 ± 0.5 |
| run 20 (centre start) | 36.2 | 0.74 | 4.6 ± 0.3 | 6.1 ± 0.3 | 11.8 ± 0.5 | 22.7 ± 0.6 | +0.2 ± 0.5 |

The tables with Poisson hits, per energy bin and the sig utility are in `tmp_rings/symscore/sig/N1/table_{c8,sym}.md`.

## Reproduce

Job scripts in `tmp_rings/symscore/sig/` (job IDs in `jobs.txt`): `dumpN1.sh <c8|sym>` (gpu_test, 14 / 48 min), then
`fitN1.sh <c8|sym>` (test, 2-3 min). Density table: an inline script run with `srun` on the test partition (not saved).
