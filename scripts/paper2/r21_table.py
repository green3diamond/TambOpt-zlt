"""Run-21 layouts (Adam Trig. 5 deg P optimized on symbolic showers, step 375) vs fixed layouts, on flow matching,
CORSIKA 8 and symbolic showers, with DeepSets and LlhamaFit v1 / v3. Markdown tables for the status md.

trig: share of all showers triggered (>= 3 detectors with mu >= 1). Angle cells: "all / triggered", where triggered
= within theta among the triggered showers (w*_cnt) and all = trig x that (triggered and within theta, over all
showers; DeepSets' raw w1 also counts its guesses on untriggered showers, so it is not used).

Sources (tmp_rings): DeepSets FM res3/scoresd_20_all, C8 res3/scoresc8ft_20_all (fine-tuned recon), symbolic
symscore/score_sym_ds + symscore/r21/score_r21_utils; LlhamaFit llhama/fit/{fm,c8}_llhama_*, symscore/fit/sym_llhama_*;
new pairs in symscore/r21/ (table.sh, fit.sh). Earlier files take precedence over the r21/ check re-runs.

    python3 scripts/paper2/r21_table.py [tmp_rings]
"""
import glob, json, sys

T = sys.argv[1] if len(sys.argv) > 1 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings"
R = f"{T}/symscore/r21"


def merged(*pats):
    """later patterns fill only names the earlier ones lack"""
    o = {}
    for pat in pats:
        for p in sorted(glob.glob(pat)):
            for n, v in json.load(open(p)).items():
                if n not in o or "w1_cnt" not in o[n]:
                    o[n] = v
    return o


LAY = [("r21_grid", "run 21 Adam from grid"), ("r21_center", "run 21 Adam from centre"), ("grid", "grid"),
       ("ugrid", "uniform grid"), ("centre", "centre (start blob)"), ("disk_r300", "disk 300 m"),
       ("disk_r400", "disk 400 m")]
SRCS = [("fm", "flow matching"), ("c8", "CORSIKA 8"), ("sym", "symbolic")]
D = {
    ("fm", "DS"): merged(f"{T}/res3/scoresd_20_all.json", f"{R}/table_fm_ds.json"),
    ("c8", "DS"): merged(f"{T}/res3/scoresc8ft_20_all.json", f"{R}/table_c8_ds.json"),
    ("sym", "DS"): merged(f"{T}/symscore/score_sym_ds.json", f"{R}/score_r21_utils.json", f"{R}/table_sym_ds.json"),
}
for v in ("v1", "v3"):
    D[("fm", v)] = merged(f"{T}/llhama/fit/fm_llhama_{v}_*.json", f"{R}/fit/fm_llhama_{v}_*.json")
    D[("c8", v)] = merged(f"{T}/llhama/fit/c8_llhama_{v}_*.json", f"{R}/fit/c8_llhama_{v}_*.json")
    D[("sym", v)] = merged(f"{T}/symscore/fit/sym_llhama_{v}_*.json", f"{R}/fit/sym_llhama_{v}_*.json")
miss = [(s, r, n) for (s, r), d in D.items() for n, _ in LAY if n not in d or "w1_cnt" not in d[n]]
if miss:
    print("MISSING:", miss, file=sys.stderr)


def get(s, r, n):
    return D[(s, r)].get(n)


def trig(s, n):
    x = get(s, "DS", n)
    return x["n_cnt"] / x["n"] if x else float("nan")


def cell(s, r, n, k):
    x = get(s, r, n)
    if not x or f"{k}_cnt" not in x:
        return "-"
    t = x["n_cnt"] / x["n"]
    return f"{100 * t * x[f'{k}_cnt']:.0f} / {100 * x[f'{k}_cnt']:.0f}"


print("### Trigger share [% of all showers]\n")
print("| Layout | " + " | ".join(l for _, l in SRCS) + " |\n" + "|---" * (len(SRCS) + 1) + "|")
for n, l in LAY:
    print(f"| {l} | " + " | ".join(f"{100 * trig(s, n):.0f}" for s, _ in SRCS) + " |")
for r, rl in (("DS", "DeepSets"), ("v1", "LlhamaFit v1"), ("v3", "LlhamaFit v3")):
    print(f"\n### {rl}: within 1° and within 5° [%], all showers / triggered showers\n")
    print("| Layout | " + " | ".join(f"{l} 1°" + f" | {l} 5°" for _, l in SRCS) + " |\n" + "|---" * (2 * len(SRCS) + 1) + "|")
    for n, l in LAY:
        print(f"| {l} | " + " | ".join(f"{cell(s, r, n, 'w1')} | {cell(s, r, n, 'w5')}" for s, _ in SRCS) + " |")
# check: grid re-scored in the r21 DeepSets runs vs the earlier files
for s, f in (("fm", "table_fm_ds"), ("c8", "table_c8_ds")):
    try:
        a = json.load(open(f"{R}/{f}.json"))["grid"]["w1_cnt"]; b = D[(s, "DS")]["grid"]["w1_cnt"]
        print(f"\n<!-- check {s} grid w1_cnt: rerun {a:.4f} vs earlier {b:.4f} -->")
    except (OSError, KeyError):
        pass
