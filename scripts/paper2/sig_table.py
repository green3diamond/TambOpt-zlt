"""Structure-seeking (sig) utility on the fixed Malata layouts: markdown tables per shower source.

sig_a<alpha>_d<delta> (score_all.py): per energy bin sum(rb q) / sum(rb)^alpha / n^(1 - alpha), q = d / sqrt(a^2 + d^2).
Here the geometric mean is recomputed from the stored per-bin values over the bins with at least MIN_BIN showers (the
CORSIKA 8 test set has 2 showers above log10 E 6.33, so its third bin is dropped; score_all.py's own sig_* total
includes it and is not used). Cells: value relative to the grid [%] (rank in the column); best in bold.
Also: trigger share (n_cnt / n) and within 1 deg over all showers (triggered and within 1 deg).

    python3 scripts/paper2/sig_table.py [tmp_rings/symscore/sig]
"""
import json, math, sys

D = sys.argv[1] if len(sys.argv) > 1 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/symscore/sig"
MIN_BIN = 200
BIN = ("low E", "mid E", "high E")
LAY = [("grid", "grid"), ("ugrid", "uniform grid"), ("centre", "centre blob"), ("disk_r400", "disk 400 m"),
       ("disk_r300", "disk 300 m"), ("disk_r200", "disk 200 m"), ("disk_r150", "disk 150 m"), ("disk_r100", "disk 100 m"),
       ("tri33_r25", "triplets r 25 m"), ("tri33_r10", "triplets r 10 m"), ("tri33disk_R150_r25", "triplets in disk 150 m")]
COLS = [(al, d) for d in (1.0, 0.5) for al in (0.0, 0.25, 0.5, 1.0)]
for src, title in (("sym", "symbolic showers"), ("c8", "CORSIKA 8 showers")):
    try:
        R = json.load(open(f"{D}/sig_{src}.json"))
    except OSError:
        print(f"MISSING {src}", file=sys.stderr); continue
    lay = [(n, l) for n, l in LAY if n in R]
    g = R["grid"]
    nb = [int(g[f"sig_n_b{i}"]) for i in range(3)]
    use = [i for i in range(3) if nb[i] >= MIN_BIN]

    def gm(x, k):
        return math.exp(sum(math.log(max(x[f"{k}_b{i}"], 1e-12)) for i in use) / len(use))

    print(f"\n#### {title} ({g['n']} showers; per energy bin {nb}; bins used: {', '.join(BIN[i] for i in use)})\n")
    print("| Layout | Trig. [%] | Within 1° all / trig. [%] | " + " | ".join(f"α {al:g}, δ {d:g}°" for al, d in COLS) + " |")
    print("|---" * (len(COLS) + 3) + "|")
    rank = {}
    for al, d in COLS:
        k = f"sig_a{al:g}_d{d:g}"
        order = sorted(lay, key=lambda nl: -gm(R[nl[0]], k))
        rank[k] = {n: i + 1 for i, (n, _) in enumerate(order)}
    for n, l in lay:
        x = R[n]; t = x["n_cnt"] / x["n"]
        cells = []
        for al, d in COLS:
            k = f"sig_a{al:g}_d{d:g}"
            v = f"{100 * gm(x, k) / gm(g, k):.0f} ({rank[k][n]})"
            cells.append(f"**{v}**" if rank[k][n] == 1 else v)
        print(f"| {l} | {100 * t:.0f} | {100 * t * x['w1_cnt']:.0f} / {100 * x['w1_cnt']:.0f} | " + " | ".join(cells) + " |")
    # per bin: expected trigger share (sum rb / n = S(alpha 0) / S(alpha 1)) and mean quality of the triggered showers
    print(f"\nPer energy bin ({' / '.join(BIN[i] for i in use)}): expected trigger share [%] and mean quality q of the "
          f"triggered showers (δ 1°):\n")
    print("| Layout | Trigger share | Mean quality |\n|---|---|---|")
    for n, l in lay:
        x = R[n]
        tr = " / ".join(f"{100 * x[f'sig_a0_d1_b{i}'] / max(x[f'sig_a1_d1_b{i}'], 1e-12):.0f}" for i in use)
        qq = " / ".join(f"{x[f'sig_a1_d1_b{i}']:.2f}" for i in use)
        print(f"| {l} | {tr} | {qq} |")
