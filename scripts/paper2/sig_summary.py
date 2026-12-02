"""Cross-test summary of the structure-utility tests (docs/06_structure-utility-test.md): share of ALL showers within
1 deg and within 0.5 deg per layout and test, from the per-shower fit results (ana_fit_hits.py --ps), markdown.

    python scripts/paper2/sig_summary.py [tmp_rings/symscore/sig]
"""
import glob, os, re, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/symscore/sig"
TESTS = (("A", "A/{s}/ps", "A: flat front"), ("C0", "C0/{s}_exp/ps", "C0: delay only"),
         ("C", "C/{s}_exp/ps", "C: delay + scatter"), ("Cp", "C/{s}_poi/ps", "C, Poisson hits"),
         ("B", "B/{s}_exp/ps", "B: Gaussian model"), ("D0", "D/d145/{s}_exp0/ps", "D: fit r^1.45, delay only"),
         ("D", "D/d145/{s}_exp/ps", "D: fit r^1.45, delay + scatter"))
LAB = dict(grid="grid", ugrid="uniform grid", centre="centre blob", disk_r400="disk 400 m", disk_r300="disk 300 m",
           disk_r200="disk 200 m", disk_r150="disk 150 m", disk_r100="disk 100 m", tri33_r25="triplets r 25 m",
           tri33_r10="triplets r 10 m", tri33disk_R150_r25="triplets in disk 150 m", r21_grid="run 21 (grid start)",
           r21_center="run 21 (centre start)", opt_swgotrig_l0p3_k3_a2_lr10_grid_b2048="run 20 (grid start)",
           opt_swgotrig_l0p3_k3_a2_lr10_center_b2048="run 20 (centre start)")
HYB = ((r"core(\d+)_(\d+)_grid(\d+)", "core {0} m ({1}) + grid ({2})"), (r"core(\d+)_(\d+)_disk(\d+)", "core {0} m ({1}) + disk {2} m"),
       (r"graded_R(\d+)", "graded spiral {0} m"), (r"clu(\d+)x(\d+)_r(\d+)_grid(\d+)", "{0} clusters of {1}, r {2} m + grid ({3})"),
       (r"clu(\d+)x(\d+)_r(\d+)", "{0} clusters of {1}, r {2} m"))


def label(k):
    if k in LAB:
        return LAB[k]
    for pat, lab in HYB:
        m = re.fullmatch(pat, k)
        if m:
            return lab.format(*m.groups())
    return k


for s, title in (("c8", "CORSIKA 8 showers"), ("sym", "symbolic showers")):
    R = {}
    for key, pat, _ in TESTS:
        R[key] = {os.path.basename(f)[:-4]: np.load(f) for f in glob.glob(f"{D}/{pat.format(s=s)}/*.npz")}
    names = [k for k in LAB if k in R["A"]] + sorted(k for k in R["A"] if k not in LAB and not k.startswith("opt_"))
    n = len(next(iter(R["A"].values()))["a"])
    for thr in (1.0, 0.5):
        print(f"\n#### {title} ({n}): share of all showers within {thr:g}° [%]\n")
        print("| Layout | Trig. [%] | " + " | ".join(t[2] for t in TESTS) + " |")
        print("|---" * (len(TESTS) + 2) + "|")
        V = {key: {k: 100 * float((R[key][k]["a"] < thr).mean()) for k in names if k in R[key]} for key, _, _ in TESTS}
        best = {key: max(V[key].values()) for key in V}
        for k in names:
            cells = []
            for key, _, _ in TESTS:
                if k not in V[key]:
                    cells.append("n/a"); continue
                c = f"{V[key][k]:.1f}"
                cells.append(f"**{c}**" if V[key][k] == best[key] else c)
            print(f"| {label(k)} | {100 * float(R['A'][k]['ok'].mean()):.0f} | " + " | ".join(cells) + " |")
    print(f"\nMedian error of the triggered showers [°], {title}: "
          + "; ".join(f"{label(k)} " + " / ".join(f"{np.median(R[key][k]['a'][R[key][k]['ok'].astype(bool)]):.2f}"
                                                    for key in ("A", "C0", "C")) for k in ("grid", "disk_r400", "disk_r100"))
          + " (A / C0 / C)")
