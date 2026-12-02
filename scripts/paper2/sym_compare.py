"""Layouts on symbolic showers vs flow matching and CORSIKA 8. Triggered showers, within 1 deg [%] / within 5 deg [%] /
median [deg] per layout, for DeepSets and LlhamaFit v1 / v3, and the rank correlation of the 15-layout ordering.

Sources: flow matching = res3 scoresd_20_all + llhama/fit/fm_llhama_*; CORSIKA 8 = res3 scoresc8ft_20_all +
llhama/fit/c8_llhama_*; symbolic = symscore/score_sym_ds.json + symscore/fit/sym_llhama_* (Jay's symbolic model drawn at
the first 5,000 held-out flow-matching primaries, symbolic/corpus.py).

    python3 scripts/paper2/sym_compare.py [tmp_rings]
"""
import glob, json, sys

T = sys.argv[1] if len(sys.argv) > 1 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings"


def merged(pat):
    o = {}
    for p in sorted(glob.glob(pat)):
        for n, v in json.load(open(p)).items():
            o.setdefault(n, {}).update(v)
    return o


SHORT = {"opt_current_lr10_center_p1_sgd": "SGD Orig. centre", "opt_current_lr10_ugrid_p1_sgd": "SGD Orig. ugrid",
         "opt_swgotrig_l0p3_k3_a2_lr10_center_b2048": "Adam Trig5 P centre",
         "opt_swgotrig_l0p3_k3_a2_lr10_grid_b2048": "Adam Trig5 P grid",
         "opt_swgotrig_l0p3_k3_a2_step_lr10_center_b2048": "Adam Trig5 step centre",
         "opt_swgotrig_l0p3_k3_a2_step_lr10_grid_b2048": "Adam Trig5 step grid"}
SRC = {"FM": (f"{T}/res3/scoresd_20_all.json", f"{T}/llhama/fit/fm_llhama_{{}}_*.json"),
       "C8": (f"{T}/res3/scoresc8ft_20_all.json", f"{T}/llhama/fit/c8_llhama_{{}}_*.json"),
       "Sym": (f"{T}/symscore/score_sym_ds.json", f"{T}/symscore/fit/sym_llhama_{{}}_*.json")}
D = {(s, r): merged(ds if r == "DS" else fit.format(r)) for s, (ds, fit) in SRC.items() for r in ("DS", "v1", "v3")}
names = [a.split("=", 1)[0] for a in open(f"{T}/llhama/list.txt").read().split()]


def cell(d, n):
    if n not in d or "w1_cnt" not in d[n]:
        return "-"
    r = d[n]
    return f"{100 * r['w1_cnt']:.0f} / {100 * r['w5_cnt']:.0f} / {r['med_cnt']:.2f}"


def rho(a, b):
    """Spearman rank correlation (no ties handling needed at this precision)"""
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: -v[i]); r = [0] * len(v)
        for j, i in enumerate(o):
            r[i] = j
        return r
    ra, rb, n = rank(a), rank(b), len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


for r in ("DS", "v1", "v3"):
    print(f"\n### {r}: within 1 deg [%] / within 5 deg [%] / median [deg], triggered showers\n")
    print("| Layout | flow matching | CORSIKA 8 | symbolic |\n|---|---|---|---|")
    for n in names:
        print(f"| {SHORT.get(n, n)} | " + " | ".join(cell(D[(s, r)], n) for s in SRC) + " |")
print("\n### Rank correlation of the 15 layouts, symbolic vs flow matching / CORSIKA 8\n")
print("| Recon | metric | Sym vs FM | Sym vs C8 | FM vs C8 |\n|---|---|---|---|---|")
for r in ("DS", "v1", "v3"):
    for k in ("w1_cnt", "w5_cnt"):
        try:
            v = {s: [D[(s, r)][n][k] for n in names] for s in SRC}
        except KeyError:
            continue
        print(f"| {r} | {k[:2]}° | {rho(v['Sym'], v['FM']):.2f} | {rho(v['Sym'], v['C8']):.2f} | "
              f"{rho(v['FM'], v['C8']):.2f} |")
print("\n### Trigger share (>= 3 detectors with mu >= 1) [%]\n")
print("| Layout | flow matching | CORSIKA 8 | symbolic |\n|---|---|---|---|")
for n in names:
    print(f"| {SHORT.get(n, n)} | " + " | ".join(
        f"{100 * D[(s, 'v1')][n]['n_cnt'] / D[(s, 'v1')][n]['n']:.0f}" if n in D[(s, 'v1')] else "-" for s in SRC) + " |")
