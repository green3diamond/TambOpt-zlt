"""Arrival-time scatter at a 2 m^2 detector, measured on the 100 raw CORSIKA 8 showers (read in place).

Input: Hamza's tambo_simulations_test_raw_v2 on netscratch (as c8_raw_scaling_check.py): 50 e- and 50 pi+ showers,
24 observation planes perpendicular to the axis, one row per particle (x, y in the plane, time [s], thinning weight).

Per shower and plane:
  * lag of a particle = time - plane-front time [ns]; plane-front time = a + s / c, s the plane's distance along the
    axis and a the shower's earliest (time - s / c) over all planes (the light front);
  * detected particles: e+- and mu+- always, photons with probability 0.02 (the counting model's efficiencies); a row
    of weight w gives floor(w eta) + Bernoulli(frac) copies;
  * the plane is tiled with square pads of 2 m^2; per pad with >= 1 detected particle: n, the first-particle lag and
    the mean lag; r = distance of the pad centre from the energy-weighted shower centre;
  * per cell (r bin, n class) with >= MIN_PADS pads: 16 / 50 / 84 % quantiles and the standard deviation of the
    first-particle lag and of the mean lag over the pads (the scatter inside one shower plane);
  * per r bin: mean, standard deviation and quantiles of the single-particle lag (what a Gaussian model of width
    sqrt(var / n) is built from) and the expected detected particles per pad.

Time model for the analytical-fit scoring (scripts/paper2/ana_fit_hits.py --tnoise), OUT/tnoise_model.npz:
  T = t_plane + S m(r, depth) x_first + jitter,  x_first = Q_r(1 - (1 - u)^(1 / n)),  u ~ U(0, 1)
  m(r, depth) : median single-particle lag [ns] per r bin and plane depth (median over showers);
  Q_r         : quantile function of x = lag / (the shower plane's median lag in the r bin), pooled over shower planes
                with equal weight (the first of n independent particles is its quantile at 1 - (1 - u)^(1 / n));
  S           : per-shower factor, log-normal with the spread of ln(median lag / m) over showers.
Checked below against the measured first-particle half-widths per n class.

Output (OUT): c8_raw_time_noise.npz (all cells) and a markdown summary on stdout (median over shower planes),
next to LlhamaFit's timing width sqrt(s0^2 + k^2 r^(2p)) and, if TMODEL exists, the mean time model's values at the
detectors of the uniform grid (scripts/paper2/time_noise_dump.py).

    python scripts/diagnostics/c8_raw_time_noise.py [n_workers]
"""
import glob
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

SRC = "/n/netscratch/arguelles_delgado_lab/Everyone/hhanif/tambo_simulations_test_raw_v2"
OUT = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/timing/raw"
TMODEL = "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/timing/time_noise.npz"
C_M_NS = 0.299792458
PAD = np.sqrt(2.0)                                           # pad side [m]: 2 m^2
R_E = np.logspace(1, 3.5, 26)                                # 10 m - 3.2 km, 10 bins per decade
N_E = np.array([1, 2, 3, 5, 10, 30, 1e12])                   # n classes: 1, 2, 3-4, 5-9, 10-29, >= 30
N_LAB = ("1", "2", "3-4", "5-9", "10-29", ">=30")
MIN_PADS, MIN_PART = 30, 100
X_E = np.logspace(-3, 2, 251)                                # x = lag / median lag: shape histogram edges
P_GRID = np.r_[np.logspace(-6, np.log10(0.5), 121)[:-1], np.linspace(0.5, 0.999, 80)]
ETA = {11: 1.0, 13: 1.0, 22: 0.02}
PRIM = ("pdg_11", "pdg_211")
S0_NS, K_NS, P_LL = 4.71, 3.3315e-3, 1.8                     # LlhamaFit: sigma^2 = s0^2 + k^2 r^(2p)


def vec(txt, key):
    return np.array([float(v) for v in re.findall(key + r":\s*\n\s*-\s*(\S+)\s*\n\s*-\s*(\S+)\s*\n\s*-\s*(\S+)", txt)[0]])


def qs(v):
    q = np.percentile(v, [16, 50, 84])
    return q[0], q[1], q[2], float(v.std())


def one(job):
    si, sdir = job
    E0 = float(re.search(r"--energy (\S+)", open(f"{sdir}/config.yaml").read()).group(1))
    prim = PRIM.index(os.path.basename(os.path.dirname(os.path.dirname(sdir))))
    planes = sorted(glob.glob(f"{sdir}/particles*/particles.parquet"))
    geo = {}
    for p in planes:
        txt = open(os.path.join(os.path.dirname(p), "config.yaml")).read()
        geo[p] = (vec(txt, "center"), vec(txt, "normal"))
    n = next(iter(geo.values()))[1]; n = n / np.linalg.norm(n)
    s = {p: float(g[0] @ n) for p, g in geo.items()}
    # light front: sign of the normal and the offset a from the earliest particle of each plane
    tmin = {}
    for p in planes:
        t = pq.read_table(p, columns=["time"]).column("time").to_numpy()
        if len(t) >= 100:
            tmin[p] = float(t.min()) * 1e9
    if len(tmin) < 3:
        return [], [], dict(si=si, E0=E0, prim=prim, planes=0, shape=0.0, nshape=0.0)
    ss = np.array([s[p] for p in tmin]); tt = np.array([tmin[p] for p in tmin])
    sign = 1.0 if np.std(tt - ss / C_M_NS) < np.std(tt + ss / C_M_NS) else -1.0
    resid = tt - sign * ss / C_M_NS
    a = resid.min()
    s_first = (sign * ss).min()
    rng = np.random.default_rng(1000 + si)
    cells, parts, wmax, rows = [], [], 0.0, 0
    shape, nshape = np.zeros((len(R_E) - 1, len(X_E) - 1)), np.zeros(len(R_E) - 1)
    for p in tmin:
        t = pq.read_table(p, columns=["pdg", "kinetic_energy", "x", "y", "time", "weight"])
        pdg = np.abs(t.column("pdg").to_numpy()); k = t.column("kinetic_energy").to_numpy().astype(np.float64)
        x = t.column("x").to_numpy().astype(np.float64); y = t.column("y").to_numpy().astype(np.float64)
        w = t.column("weight").to_numpy().astype(np.float64)
        lag = t.column("time").to_numpy() * 1e9 - (a + sign * s[p] / C_M_NS)
        rows += len(k); wmax = max(wmax, float(w.max()))
        x0, y0 = np.average(x, weights=k * w + 1e-30), np.average(y, weights=k * w + 1e-30)
        eta = np.zeros(len(k))
        for pid, e in ETA.items():
            eta[pdg == pid] = e
        m = w * eta
        cop = np.floor(m) + (rng.random(len(m)) < (m - np.floor(m)))
        keep = cop > 0
        x, y, lag, cop = x[keep], y[keep], lag[keep], cop[keep]
        if len(x) < MIN_PART:
            continue
        depth = sign * s[p] - s_first
        # single-particle lag per r bin
        rp = np.hypot(x - x0, y - y0); bp = np.digitize(rp, R_E) - 1
        for b in range(len(R_E) - 1):
            mb = bp == b
            if mb.sum() >= MIN_PART:
                v = np.repeat(lag[mb], cop[mb].astype(int)) if cop[mb].max() > 1 else lag[mb]
                area = np.pi * (R_E[b + 1] ** 2 - R_E[b] ** 2)
                parts.append((si, depth, b, len(v), float(v.mean())) + qs(v) + (float(cop[mb].sum()) / area * 2.0,))
                xs = np.clip(v / max(np.median(v), 1e-6), X_E[0], X_E[-1] * 0.999)
                shape[b] += np.histogram(xs, bins=X_E)[0] / len(xs); nshape[b] += 1
        # pads
        ix = np.floor(x / PAD).astype(np.int64); iy = np.floor(y / PAD).astype(np.int64)
        key = (ix + (1 << 30)) * (1 << 31) + (iy + (1 << 30))
        o = np.lexsort((lag, key)); key, lag, cop, ix, iy = key[o], lag[o], cop[o], ix[o], iy[o]
        st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        npad = np.add.reduceat(cop, st); first = lag[st]; mean = np.add.reduceat(lag * cop, st) / npad
        r = np.hypot((ix[st] + 0.5) * PAD - x0, (iy[st] + 0.5) * PAD - y0)
        br = np.digitize(r, R_E) - 1; bn = np.digitize(npad, N_E) - 1
        ok = (br >= 0) & (br < len(R_E) - 1)
        cell = br[ok] * len(N_LAB) + bn[ok]; first, mean = first[ok], mean[ok]
        o2 = np.argsort(cell, kind="stable"); cell, first, mean = cell[o2], first[o2], mean[o2]
        st2 = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]]); en2 = np.r_[st2[1:], len(cell)]
        for i0, i1 in zip(st2, en2):
            if i1 - i0 >= MIN_PADS:
                c = int(cell[i0])
                cells.append((si, depth, c // len(N_LAB), c % len(N_LAB), i1 - i0) + qs(first[i0:i1]) + qs(mean[i0:i1]))
    info = dict(si=si, E0=E0, prim=prim, planes=len(tmin), rows=rows, wmax=wmax, front_spread_ns=float(np.median(resid - a)),
                shape=shape, nshape=nshape)
    print(f"{PRIM[prim]} E={E0:.3g} planes={len(tmin)} rows={rows:.3g} max weight={wmax:.3g} "
          f"median (earliest - front) over planes {info['front_spread_ns']:.2f} ns", flush=True)
    return cells, parts, info


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dirs = sorted(d.rstrip("/") for p in PRIM for d in glob.glob(f"{SRC}/{p}/*/*/"))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        res = pool.map(one, list(enumerate(dirs)), chunksize=1)
    cells = np.array([c for r in res for c in r[0]], float)      # si depth rbin ncls npads f16 f50 f84 fstd m16 m50 m84 mstd
    parts = np.array([c for r in res for c in r[1]], float)      # si depth rbin npart mean p16 p50 p84 std mu_pad
    info = [r[2] for r in res]
    E0 = np.array([i["E0"] for i in info]); prim = np.array([i["prim"] for i in info])
    np.savez(f"{OUT}/c8_raw_time_noise.npz", cells=cells, parts=parts, E0=E0, prim=prim, r_edges=R_E, n_edges=N_E,
             wmax=np.array([i.get("wmax", np.nan) for i in info]))
    print(f"\n{len(dirs)} showers ({(prim == 0).sum()} e-, {(prim == 1).sum()} pi+), {int(sum(i['planes'] for i in info))} planes, "
          f"{sum(i.get('rows', 0) for i in info):.3g} particle rows; largest thinning weight {max(i.get('wmax', 0) for i in info):.3g}; "
          f"{len(cells)} pad cells, {len(parts)} particle cells")
    RC = np.sqrt(R_E[:-1] * R_E[1:])
    tm = np.load(TMODEL) if os.path.exists(TMODEL) else None

    def table(title, csel, psel):
        c, p = cells[csel], parts[psel]
        print(f"\n#### {title}\n")
        print("| r [m] | Particles per pad | Single particle: median lag / half-width / sd [ns] | First particle, n = 1: median / half-width [ns] | "
              + " | ".join(f"n = {l}: half-width first / mean [ns]" for l in N_LAB[1:]) + " | LlhamaFit σ [ns] |"
              + (" Mean model at μ 1–2: lag / sd [ns] | at μ ≥ 10: lag / sd [ns] |" if tm is not None else ""))
        print("|---" * (5 + len(N_LAB) - 1 + (2 if tm is not None else 0)) + "|")
        for b in range(0, len(RC), 2):
            pb = p[p[:, 2] == b]
            if len(pb) < 5:
                continue
            row = [f"{R_E[b]:.0f}–{R_E[b + 1]:.0f}", f"{med(pb[:, 9]):.2g}",
                   f"{med(pb[:, 6]):.3g} / {med((pb[:, 7] - pb[:, 5]) / 2):.3g} / {med(pb[:, 8]):.3g}"]
            for j in range(len(N_LAB)):
                cb = c[(c[:, 2] == b) & (c[:, 3] == j)]
                if len(cb) < 5:
                    row.append("n/a"); continue
                hw_f, hw_m = med((cb[:, 7] - cb[:, 5]) / 2), med((cb[:, 11] - cb[:, 9]) / 2)
                row.append(f"{med(cb[:, 6]):.3g} / {hw_f:.3g}" if j == 0 else f"{hw_f:.3g} / {hw_m:.3g}")
            row.append(f"{np.hypot(S0_NS, K_NS * RC[b] ** P_LL):.3g}")
            if tm is not None:
                mr = (tm["r"] >= R_E[b]) & (tm["r"] < R_E[b + 1])
                for lo, hi in ((1, 2), (10, 1e12)):
                    mm = mr & (tm["mu"] >= lo) & (tm["mu"] < hi)
                    row.append(f"{np.median(tm['lag'][mm]):.3g} / {np.median(tm['sd'][mm]):.3g}" if mm.sum() >= 20 else "n/a")
            print("| " + " | ".join(row) + " |")

    table("All showers, all planes (median over shower planes)", np.ones(len(cells), bool), np.ones(len(parts), bool))
    for lo, hi in ((1e5, 1e6), (1e6, 1e7), (1e7, 1e9)):
        sel = np.flatnonzero((E0 >= lo) & (E0 < hi))
        table(f"Primary energy {lo:.0e}–{min(hi, 1e8):.0e} GeV ({len(sel)} showers)", np.isin(cells[:, 0], sel), np.isin(parts[:, 0], sel))
    for lo, hi in ((0, 4000), (4000, 8000), (8000, 1e9)):
        table(f"Plane depth {lo / 1e3:.0f}–{min(hi, 12000) / 1e3:.0f} km behind the first plane",
              (cells[:, 1] >= lo) & (cells[:, 1] < hi), (parts[:, 1] >= lo) & (parts[:, 1] < hi))
    print("\n[write]", f"{OUT}/c8_raw_time_noise.npz")

    # ---- time model for ana_fit_hits.py --tnoise
    nb = len(RC)
    depths = np.unique(np.round(parts[:, 1] / 500.0) * 500.0)
    Mtab = np.full((nb, len(depths)), np.nan)
    for b in range(nb):
        for j, d in enumerate(depths):
            v = parts[(parts[:, 2] == b) & (np.abs(parts[:, 1] - d) < 250), 6]
            if len(v) >= 5:
                Mtab[b, j] = np.median(v)
    lnS = []
    for b in range(nb):
        if 30 <= RC[b] <= 500:
            for j, d in enumerate(depths):
                v = parts[(parts[:, 2] == b) & (np.abs(parts[:, 1] - d) < 250), 6]
                if len(v) >= 5:
                    lnS.append(np.log(v / Mtab[b, j]))
    sig_S = float(np.std(np.concatenate(lnS)))
    for j in range(len(depths)):                              # gaps: interpolate in log r, then nearest depth
        ok = np.isfinite(Mtab[:, j])
        if ok.sum() >= 2:
            Mtab[:, j] = np.exp(np.interp(np.log(RC), np.log(RC[ok]), np.log(Mtab[ok, j])))
    for b in range(nb):
        ok = np.isfinite(Mtab[b])
        Mtab[b] = np.interp(depths, depths[ok], Mtab[b, ok])
    shape = sum(i["shape"] for i in info); nshape = sum(i["nshape"] for i in info)
    Qtab = np.zeros((nb, len(P_GRID)))
    for b in range(nb):
        cdf = np.cumsum(shape[b]) / shape[b].sum()
        Qtab[b] = np.exp(np.interp(P_GRID, cdf, np.log(X_E[1:])))
    np.savez(f"{OUT}/tnoise_model.npz", r_edges=R_E, r_c=RC, depth_first_plane=depths, m_ns=Mtab, p_grid=P_GRID, q=Qtab,
             sig_S=sig_S, jitter_ns=2.0, first_plane_m=500.0)
    print(f"\n#### Time model check: first-particle half-width [ns], model / measured (median over shower planes); "
          f"per-shower factor sd of ln S = {sig_S:.2f}\n")
    NREP = (1, 2, 3.5, 7, 17, 50)
    print("| r [m] | m, median over depths [ns] | " + " | ".join(f"n = {l}" for l in N_LAB) + " |")
    print("|---" * (2 + len(N_LAB)) + "|")
    for b in range(0, nb, 2):
        mm = np.median(Mtab[b]); row = [f"{R_E[b]:.0f}–{R_E[b + 1]:.0f}", f"{mm:.3g}"]
        for j, nn in enumerate(NREP):
            q16, q84 = (np.exp(np.interp(np.log(1 - (1 - pp) ** (1 / nn)), np.log(P_GRID), np.log(Qtab[b]))) for pp in (0.16, 0.84))
            cb = cells[(cells[:, 2] == b) & (cells[:, 3] == j)]
            row.append(f"{mm * (q84 - q16) / 2:.3g} / " + (f"{med((cb[:, 7] - cb[:, 5]) / 2):.3g}" if len(cb) >= 5 else "n/a"))
        print("| " + " | ".join(row) + " |")
    print("\n[write]", f"{OUT}/tnoise_model.npz")
