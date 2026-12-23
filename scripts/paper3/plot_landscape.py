"""Figures and summary numbers of the landscape tests: eval_<start>.npz of landscape.py -> figures/*.pdf, summary.md.

    python scripts/paper3/plot_landscape.py [data folder] [output folder]
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

H = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else "/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings/run22/landscape"
OUT = sys.argv[2] if len(sys.argv) > 2 else H
os.makedirs(f"{OUT}/figures", exist_ok=True)
Z = {s: dict(np.load(f"{D}/eval_{s}.npz")) for s in ("ugrid", "center")}
K = {k: i for i, k in enumerate(Z["ugrid"]["keys"].tolist())}
SN = {"ugrid": "Start: uniform grid", "center": "Start: centre"}; SRC = {"sym": "Symbolic", "c8": "CORSIKA 8"}
WN = {"centre": "Centre detector", "edge": "Edge detector"}
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "sans-serif", "pdf.fonttype": 42, "axes.linewidth": 0.6})
INK = "0.15"; md = []


def save(fig, name):
    fig.savefig(f"{OUT}/figures/{name}.pdf", bbox_inches="tight", dpi=250); plt.close(fig); print(name)


def cells(ax, xy, v, step, lim):
    """one square per tested position"""
    e, n = (np.arange(xy[:, i].min(), xy[:, i].max() + step / 2, step) for i in (0, 1))
    g = np.full((len(n), len(e)), np.nan)
    g[np.rint((xy[:, 1] - n[0]) / step).astype(int), np.rint((xy[:, 0] - e[0]) / step).astype(int)] = v
    im = ax.pcolormesh(e, n, g, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), shading="nearest", rasterized=True)
    ax.set_aspect("equal"); return im


def dots(ax, xy, star=None):
    ax.plot(*xy.T, ".", ms=2, color=INK, mew=0)
    if star is not None:
        ax.plot(*xy[star], "*", ms=8, color="gold", mec="k", mew=0.5)


def rows(ax2):
    for r, s in enumerate(SRC):
        ax2[r, 0].set_ylabel(f"{SRC[s]}\nNorth [m]")
    for a in ax2[-1]:
        a.set_xlabel("East [m]")


lim_of = lambda vs: max(np.nanmax(np.abs(v)) for v in vs)
PAN = [(s, w) for s in Z for w in WN]


# 1 move one detector: whole slope, +-50 m, +-5 m
def maps(kind, step, pos, name, centred):
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.9 if not centred else 3.8), layout="constrained", sharex=centred, sharey=centred)
    for r, src in enumerate(SRC):
        lim = lim_of(Z[s][f"{src}_{kind}_{w}"][:, K["dU"]] for s, w in PAN)
        for c, (s, w) in enumerate(PAN):
            z = Z[s]; k = int(z[f"det_{w}"]); x0 = z["layout"][k]; p = z[pos.format(w=w)]
            im = cells(ax[r, c], p - x0 if centred else p, z[f"{src}_{kind}_{w}"][:, K["dU"]], step, lim)
            if centred:
                near = z["layout"] - x0; near = near[(np.abs(near) <= 52).all(1)]; ax[r, c].plot(*near.T, ".", ms=4, color=INK, mew=0)
                ax[r, c].plot(0, 0, "*", ms=8, color="gold", mec="k", mew=0.5)
            else:
                dots(ax[r, c], z["layout"], k)
            if r == 0:
                ax[r, c].set_title(f"{SN[s]}\n{WN[w]}")
        fig.colorbar(im, ax=ax[r], label="ΔU", shrink=0.8, aspect=18)
    rows(ax); save(fig, name)


maps("move", 100, "grid100", "fig1_move", False)
maps("patch", 5, "patch_{w}", "fig2_move_50m", True)
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.2), layout="constrained", sharex=True, sharey="row")
for r, src in enumerate(SRC):
    for c, (s, w) in enumerate(PAN):
        z = Z[s]; x0 = z["layout"][int(z[f"det_{w}"])]
        for t, i, col, ls, lb in (("lineE", 0, "#257de0", "-", "East"), ("lineN", 1, "#f47230", "--", "North")):
            v = z[f"{src}_{t}_{w}"]; o = np.arange(-5, 5.01, 0.25)
            ax[r, c].plot(o, v[:, K["dU"]], ls, color=col, lw=1.2, label=f"moved {lb}")
            ax[r, c].fill_between(o, v[:, K["dU"]] - v[:, K["se"]], v[:, K["dU"]] + v[:, K["se"]], color=col, alpha=0.18, lw=0)
        ax[r, c].axhline(0, color="0.6", lw=0.5, zorder=0)
        if r == 0:
            ax[r, c].set_title(f"{SN[s]}\n{WN[w]}")
    ax[r, 0].set_ylabel(f"{SRC[src]}\nΔU")
for a in ax[1]:
    a.set_xlabel("Shift [m]")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False); save(fig, "fig3_move_5m")

# 2 shift all detectors
sh = np.arange(-60, 61, 20); fig, ax = plt.subplots(2, 2, figsize=(4.6, 4.2), layout="constrained", sharex=True, sharey=True)
val = {(s, src): np.where(Z[s]["shift_off"] > 10, np.nan, Z[s][f"{src}_shift"][..., K["dU"]]) for s in Z for src in SRC}
lim = lim_of(val.values())
for r, src in enumerate(SRC):
    for c, s in enumerate(Z):
        im = ax[r, c].pcolormesh(sh, sh, val[s, src], cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), shading="nearest", rasterized=True)
        ax[r, c].plot(0, 0, "*", ms=9, color="gold", mec="k", mew=0.5); ax[r, c].set_aspect("equal")
        for i, b in enumerate(sh):
            for j, a in enumerate(sh):
                if np.isfinite(val[s, src][i, j]) and (a or b):
                    v = val[s, src][i, j]; ax[r, c].text(a, b, f"{v:+.2f}", ha="center", va="center", fontsize=4.5, color="w" if abs(v) > 0.6 * lim else INK)
        if r == 0:
            ax[r, c].set_title(SN[s])
    ax[r, 0].set_ylabel(f"{SRC[src]}\nβ [m]")
for a in ax[1]:
    a.set_xlabel("α [m]")
fig.colorbar(im, ax=ax, label="ΔU", shrink=0.7); save(fig, "fig4_shift")

# 3 add a detector
for s in Z:
    z = Z[s]; q = (("dU", "Utility", "ΔU"), ("dtrig", "Triggered", "points"), ("dw025", "Within 0.25°", "points"), ("dw1", "Within 1°", "points"))
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 4.0), layout="constrained")
    lim = {"dU": lim_of(z[f"{src}_add"][:, K["dU"]] for src in SRC)}
    lim.update(dict.fromkeys(("dtrig", "dw025", "dw1"), lim_of(z[f"{src}_add"][:, K[k]] for src in SRC for k in ("dtrig", "dw025", "dw1"))))
    for r, src in enumerate(SRC):
        for c, (k, t, u) in enumerate(q):
            im = cells(ax[r, c], z["grid50"], z[f"{src}_add"][:, K[k]], 50, lim[k]); dots(ax[r, c], z["layout"])
            if r == 0:
                ax[r, c].set_title(t)
            if c in (0, 3):
                fig.colorbar(im, ax=ax[r, 0] if c == 0 else ax[r, 1:], label="ΔU" if c == 0 else "Change [% of showers]", shrink=0.8,
                             location="left" if c == 0 else "right")
    rows(ax); save(fig, f"fig5_add_{s}")

# 4 remove a 250 m cell
fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.3), layout="constrained", sharey=True)
loss = {(src, s): -Z[s][f"{src}_region"][:, K["dU"]] / Z[s]["cell_n"] for src in SRC for s in Z}
hi, lo = max(v.max() for v in loss.values()), min(v.min() for v in loss.values()); lim = max(hi, -lo)
from matplotlib.patches import Rectangle
for a, (src, s) in zip(ax, loss):
    z = Z[s]
    for p, v, n in zip(z["cells"], loss[src, s], z["cell_n"]):
        a.add_patch(Rectangle(p, 250, 250, fc=plt.get_cmap("RdBu_r")(TwoSlopeNorm(0, -lim, lim)(v)), ec="w", lw=1))
        a.text(p[0] + 125, p[1] + 125, str(n), ha="center", va="center", fontsize=5, color="w" if abs(v) > 0.6 * lim else INK)
    a.set_xlim(Z["ugrid"]["cells"][:, 0].min() - 50, Z["ugrid"]["cells"][:, 0].max() + 300)
    a.set_ylim(Z["ugrid"]["cells"][:, 1].min() - 50, Z["ugrid"]["cells"][:, 1].max() + 300); a.set_aspect("equal")
    a.set_title(f"{SRC[src]}\n{SN[s]}"); a.set_xlabel("East [m]")
ax[0].set_ylabel("North [m]")
fig.colorbar(plt.cm.ScalarMappable(TwoSlopeNorm(0, -lim, lim), "RdBu_r"), ax=ax, label="U lost per detector"); save(fig, "fig6_region")

# 5 remove one at a time
Q = (("U", "Utility"), ("trig", "Triggered [%]"), ("w025", "Within 0.25° [%]"), ("w1", "Within 1° [%]"), ("med", "Median error [°]"))
nl = 100 - np.arange(81)
for s in Z:
    for rc in ("B", "plane"):
        fig, ax = plt.subplots(2, 5, figsize=(7.6, 3.1), layout="constrained", sharex=True)
        for r, src in enumerate(SRC):
            rnd = np.stack([Z[s][f"{src}_removal_{rc}_random{i}"] for i in range(5)])
            for c, (k, t) in enumerate(Q):
                a = ax[r, c]; y = rnd[..., K[k]]
                a.fill_between(nl, y.mean(0) - y.std(0, ddof=1), y.mean(0) + y.std(0, ddof=1), color="0.5", alpha=0.25, lw=0)
                a.plot(nl, y.mean(0), color="0.35", lw=1.2, label="random")
                for nm, col, ls in (("least", "#257de0", "-"), ("most", "#f47230", "--")):
                    a.plot(nl, Z[s][f"{src}_removal_{rc}_{nm}"][:, K[k]], ls, color=col, lw=1.2, label=f"{nm} important first")
                a.set_xlim(100, 20)
                if r == 0:
                    a.set_title(t)
            ax[r, 0].set_ylabel(SRC[src])
        for a in ax[1]:
            a.set_xlabel("Detectors left")
        fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
        save(fig, f"fig7_removal_{s}_{rc}")

# summary: the best position is picked on one half of the showers and scored on the other, both ways
def cross(v):
    i, j = v[:, K["dUa"]].argmax(), v[:, K["dUb"]].argmax()
    return (v[i, K["dUb"]] + v[j, K["dUa"]]) / 2, np.hypot(v[i, K["seb"]], v[j, K["sea"]]) / 2


md += ["| Test | Showers | Start | Detector | U before | dU min | dU median | dU max | best position, cross-checked | positions > 2 SE better / worse [%] |", "|" + "---|" * 10]
for tag, kind in (("move, 100 m grid", "move"), ("move, ±50 m", "patch"), ("move, ±5 m East", "lineE"), ("move, ±5 m North", "lineN"), ("add", "add")):
    for src in SRC:
        for s in Z:
            for w in (WN if kind != "add" else ("-",)):
                v = Z[s][f"{src}_{kind}" + ("" if w == "-" else f"_{w}")]; d = v[:, K["dU"]]; zz = d / np.maximum(v[:, K["se"]], 1e-12); b, e = cross(v)
                md.append(f"| {tag} | {SRC[src]} | {s} | {w} | {Z[s][f'{src}_base'][0]:.3f} | {d.min():+.3f} | {np.median(d):+.3f} | {d.max():+.3f} | "
                          f"{b:+.3f} ± {e:.3f} | {100 * (zz > 2).mean():.0f} / {100 * (zz < -2).mean():.0f} |")
md += ["", "Shift all: dU ± SE by the size of the shift sqrt(α² + β²)", "", "| Showers | Start | 20 m | 28 m | 40-45 m | 57-63 m | 72-85 m | SE | off slope max |", "|" + "---|" * 9]
rad = np.hypot(*np.meshgrid(sh, sh))
for src in SRC:
    for s in Z:
        z = Z[s]; d = z[f"{src}_shift"][..., K["dU"]]; se = z[f"{src}_shift"][..., K["se"]]; ok = z["shift_off"] <= 10
        md.append(f"| {SRC[src]} | {s} | " + " | ".join(f"{d[(rad > a) & (rad < b) & ok].mean():+.3f} [{d[(rad > a) & (rad < b) & ok].min():+.2f}, {d[(rad > a) & (rad < b) & ok].max():+.2f}]"
                  for a, b in ((19, 21), (27, 29), (39, 46), (55, 64), (70, 86))) + f" | {np.median(se):.3f} | {z['shift_off'].max()} |")
md += ["", "Add: change of the shares, median (max) over positions [points]", ""]
for src in SRC:
    for s in Z:
        v = Z[s][f"{src}_add"]; md.append(f"- {SRC[src]}, {s}: " + ", ".join(f"{k} {np.median(v[:, K[k]]):+.2f} ({v[:, K[k]].max():+.2f}, SE {np.median(v[:, K['s' + k[1:]]]):.2f})" for k in ("dtrig", "dw025", "dw1")))
md += ["", "Regions and leave-one-out: U lost per detector", ""]
for src in SRC:
    for s in Z:
        z = Z[s]; v, se = loss[src, s], z[f"{src}_region"][:, K["se"]] / z["cell_n"]; o = np.argsort(-v)[:3]; l = -z[f"{src}_loo"][:, K["dU"]]; ls = z[f"{src}_loo"][:, K["se"]]
        md.append(f"- {SRC[src]}, {s}: cells {v.min():+.4f} to {v.max():+.4f}, mean {z['cell_n'] @ v / z['cell_n'].sum():.4f}; top " + ", ".join(f"({z['cells'][i][0] + 125:.0f}, {z['cells'][i][1] + 125:.0f}) n={z['cell_n'][i]} {v[i]:.4f}±{se[i]:.4f}" for i in o)
                  + f"; single: {l.min():+.4f} to {l.max():+.4f}, mean {l.mean():+.4f}, SE {np.median(ls):.4f}, > 2 SE: {(l > 2 * ls).sum()}, < -2 SE: {(l < -2 * ls).sum()}")
for rc in ("B", "plane"):
    md += ["", f"Removal, reconstruction {rc}", "", "| Showers | Start | Order | " + " | ".join(f"{t} at 100 / 80 / 60 / 40 / 20" for _, t in Q) + " |", "|" + "---|" * 8]
    for src in SRC:
        for s in Z:
            for nm in ("least", "random", "most"):
                v = np.mean([Z[s][f"{src}_removal_{rc}_random{i}"] for i in range(5)], 0) if nm == "random" else Z[s][f"{src}_removal_{rc}_{nm}"]
                md.append(f"| {SRC[src]} | {s} | {nm} | " + " | ".join(" / ".join(f"{v[i, K[k]]:.2f}" for i in (0, 20, 40, 60, 80)) for k, _ in Q) + " |")
open(f"{D}/summary.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
