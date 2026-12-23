"""Reconstruction variants trained on cached kernel outputs (ft_c8.py FT_CACHE=...), no kernel in the loop.

Every variant sees the same rows (shower x layout), order, seed and number of steps, and is scored on the same
validation rows by the angular error of triggered showers (>= 3 detectors with mu >= 1 and a time): median and share
within 0.25 / 0.5 / 1 deg. Per-row validation angles are saved for paired comparisons (--compare).

    python recon_variants.py <variant> <out_dir> --cache '<glob of cache files>' --start <recon dir> [--passes 30]
    python recon_variants.py --compare <out_dir of control> <out_dir of variant> ...

A variant is a subclass of Variant registered with @register; files scripts/paper2/rv_*.py are imported
automatically (`from recon_variants import Variant, register, ...`). Base features: recon.reltime_features with the
reference at the earliest timed detector with >= 1 count (9 per detector, what the "reltime1" recon sees).
"""
import argparse, glob, importlib, json, os, sys, time
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, R); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.surrogates.recon import DeepSetsRecon, reltime_features  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
C_M_PER_NS = 0.299792458
THR = (0.25, 0.5, 1.0)
VARIANTS = {}


def register(cls):
    VARIANTS[cls.name] = cls
    return cls


def load_cache(pattern, device=DEV):
    """(train, val, meta): dicts of tensors over rows; train concatenated over all files, val from the first with one."""
    files = sorted(glob.glob(pattern))
    assert files, f"no cache files match {pattern}"
    parts = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    train = {k: torch.cat([p["train"][k] for p in parts]).to(device) for k in parts[0]["train"]}
    val = next(p["val"] for p in parts if p["val"] is not None)
    return train, {k: v.to(device) for k, v in val.items()}, parts[0]["meta"]


def take(d, idx):
    return {k: v[idx] for k, v in d.items()}


def raw_inputs(b):
    """(B, n, 4) [x, y, log1p E, log1p t_us]: what the production recon is called with"""
    return torch.stack([b["xy"][..., 0], b["xy"][..., 1], b["E"], b["T"]], -1)


def triggered(b):
    return ((b["mu"] >= 1) & (b["T"] > 0)).sum(1) >= 3


def unit(v):
    return torch.nn.functional.normalize(v, dim=-1)


def angle_deg(pred, tgt):
    """angle between predicted and true direction (first three columns), degrees; safe gradient at 0"""
    a, b = unit(pred[:, :3]), unit(tgt[:, :3])
    return torch.rad2deg(torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1)))


def mse_loss(pred, tgt):
    """the current training loss: summed per-axis squared error on (dx, dy, dz, log E)"""
    return ((pred - tgt) ** 2).mean(0).sum()


class Variant:
    """Control: the start reconstruction continued with the current loss. Override what the variant changes."""
    name = "control"
    scratch = False          # True: new weights (input statistics from the training rows), else from --start
    hidden = None            # width of encoder / decoder (None: as the start reconstruction)
    context = None

    def __init__(self, args, ckpt):
        self.args, self.ckpt = args, ckpt

    def extra(self, b):
        """extra per-detector inputs (B, n, k) appended to the 9 base features, or None"""
        return None

    def features(self, b):
        f = reltime_features(raw_inputs(b), 1.0)
        e = self.extra(b)
        return f if e is None else torch.cat([f, e.to(f.dtype)], -1)

    def build(self, train):
        cfg = self.ckpt["config"]; sd = self.ckpt["state_dict"]
        k = self.features(take(train, torch.arange(4, device=train["E"].device))).shape[-1]
        m = DeepSetsRecon(n_det=train["E"].shape[1], input_features=k, hidden=self.hidden or cfg["hidden"],
                          context=self.context or cfg["context"], n_enc=cfg["n_enc"], n_dec=cfg["n_dec"],
                          pool=cfg["pool"], input_mode="raw").to(DEV)
        if self.scratch:
            idx = torch.randperm(len(train["E"]), device=train["E"].device)[:20000]
            f = torch.cat([self.features(take(train, idx[lo:lo + 2000])).reshape(-1, k) for lo in range(0, len(idx), 2000)])
            m.set_normalization(f.mean(0), f.std(0).clamp(min=1e-6), sd["out_mean"].to(DEV), sd["out_std"].to(DEV))
            return m
        sd = dict(sd); w = sd["encoder.0.weight"]; add = k - w.shape[1]
        assert add >= 0 and (self.hidden or cfg["hidden"]) == cfg["hidden"], "a resized network must set scratch = True"
        sd["encoder.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], add)], 1)      # new inputs at zero weight:
        sd["in_mean"] = torch.cat([sd["in_mean"], w.new_zeros(add)])                    # same output as the start
        sd["in_std"] = torch.cat([sd["in_std"], w.new_ones(add)])
        m.load_state_dict(sd)
        return m

    def predict(self, model, b):
        """(B, 4) [dir (3), log E]"""
        return model(self.features(b))

    def loss(self, pred, b):
        return mse_loss(pred, b["target"])

    def fit(self, model, train, val, log):
        """default: AdamW, --passes passes of batch --batch in a seeded order; best validation checkpoint kept"""
        a = self.args
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        g = torch.Generator(device="cpu").manual_seed(a.seed); n = len(train["E"]); best = None
        for ps in range(1, a.passes + 1):
            model.train(); t0 = time.time(); tot, cnt = 0.0, 0
            perm = torch.randperm(n, generator=g).to(train["E"].device)
            for lo in range(0, n - a.batch + 1, a.batch):
                b = take(train, perm[lo:lo + a.batch])
                l = self.loss(self.predict(model, b), b)
                opt.zero_grad(set_to_none=True); l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
                tot += l.item(); cnt += 1
            ev = evaluate(self, model, val)[0]
            log.append(dict(ev, pass_=ps, train=tot / cnt, dt=time.time() - t0))
            print(f"[pass {ps:3d}] train {tot / cnt:.4f}  " + fmt(ev) + f"  {time.time() - t0:.0f}s", flush=True)
            if best is None or ev["score"] > best[0]:
                best = (ev["score"], ps, {k: v.detach().clone() for k, v in model.state_dict().items()})
        model.load_state_dict(best[2])
        return best[1]


register(Variant)


@torch.no_grad()
def evaluate(variant, model, val, chunk=2048):
    """metrics on the validation rows and the per-row angles; score = share of triggered rows within 0.5 deg"""
    model.eval(); n = len(val["E"])
    pred = torch.cat([variant.predict(model, take(val, torch.arange(lo, min(lo + chunk, n), device=val["E"].device)))
                      for lo in range(0, n, chunk)])
    a = angle_deg(pred, val["target"]); tr = triggered(val); at = a[tr]
    ev = dict(mse=float(mse_loss(pred, val["target"])), med_all=float(a.median()), med_trig=float(at.median()),
              n_trig=int(tr.sum()), **{f"w{t:g}": float((at < t).float().mean()) for t in THR})
    ev["score"] = ev["w0.5"]
    return ev, a.cpu().numpy(), tr.cpu().numpy()


def fmt(ev):
    return (f"val mse {ev['mse']:.4f}  median trig {ev['med_trig']:.3f} deg (all {ev['med_all']:.3f})  "
            + "  ".join(f"<={t:g}: {100 * ev[f'w{t:g}']:.1f} %" for t in THR))


def compare(dirs, n_boot=500):
    """paired bootstrap of each run against the first (same validation rows): shares among the triggered rows"""
    runs = [np.load(f"{d}/val.npz") for d in dirs]; ref = runs[0]; tr = ref["trig"]
    rng = np.random.default_rng(0); idx = rng.integers(0, int(tr.sum()), (n_boot, int(tr.sum())))
    print("| Run | Median, trig. [deg] | " + " | ".join(f"<= {t:g} deg [%]" for t in THR) + " | <= 0.5 deg minus first [points] |")
    print("|---|---|" + "---|" * (len(THR) + 1))
    for d, r in zip(dirs, runs):
        a = r["a"][tr]; a0 = ref["a"][tr]
        cells = [f"{100 * np.mean(a < t):.1f} +- {100 * np.std(np.mean(a[idx] < t, 1)):.1f}" for t in THR]
        dd = 100 * (np.mean(a[idx] < 0.5, 1) - np.mean(a0[idx] < 0.5, 1))
        print(f"| {os.path.basename(d.rstrip('/'))} | {np.median(a):.2f} | " + " | ".join(cells)
              + f" | {100 * (np.mean(a < 0.5) - np.mean(a0 < 0.5)):+.1f} +- {dd.std():.1f} |")


def main():
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rv_*.py"))):
        importlib.import_module(os.path.basename(f)[:-3])
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        return compare(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=sorted(VARIANTS)); ap.add_argument("out")
    ap.add_argument("--cache", required=True); ap.add_argument("--start", required=True)
    ap.add_argument("--passes", type=int, default=30); ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--wd", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opt", action="append", default=[], help="key=value passed to the variant (self.opts)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(args.seed)
    train, val, meta = load_cache(args.cache)
    ckpt = torch.load(os.path.join(args.start, "recon.pt"), map_location="cpu", weights_only=False)
    v = VARIANTS[args.variant](args, ckpt); v.opts = dict(o.split("=", 1) for o in args.opt)
    print(f"variant {v.name}  train rows {len(train['E'])}  val rows {len(val['E'])}  cache {meta}  device {DEV}", flush=True)
    model = v.build(train)
    print(f"weights {sum(p.numel() for p in model.parameters())}  inputs per detector {model.encoder[0].in_features}", flush=True)
    ev0 = evaluate(v, model, val)[0]
    print("[start    ] " + fmt(ev0), flush=True)
    log = [dict(ev0, pass_=0)]
    best = v.fit(model, train, val, log)
    ev, a, tr = evaluate(v, model, val)
    print(f"[best: {best}] " + fmt(ev), flush=True)
    np.savez(f"{args.out}/val.npz", a=a.astype(np.float32), trig=tr, shower=val["shower"].cpu().numpy(),
             layout=val["layout"].cpu().numpy())
    torch.save(dict(state_dict=model.state_dict(), variant=v.name, config=dict(self_hidden=v.hidden), opts=v.opts),
               f"{args.out}/model.pt")
    json.dump(dict(variant=v.name, start=ev0, best=ev, best_pass=best, log=log, args=vars(args), cache=meta),
              open(f"{args.out}/log.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    import recon_variants as _RV             # run through the importable module, so rv_*.py register into one registry
    _RV.main()
