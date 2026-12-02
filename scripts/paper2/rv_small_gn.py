"""Test 2: a small network trained from scratch, AdamW (small_adam) vs AdamW warm-up + Levenberg-Marquardt
Gauss-Newton (small_gn), at equal width.

Options (--opt key=value): hidden (64), context (32); small_gn also: warmup (AdamW passes, 5), iters (GN, 300),
minutes (GN wall budget, 40), rows (rows per GN mini-batch, 4096; 4 residuals each), chunk (rows per Jacobian
chunk, 512), damping (initial lambda, 1e-3), solve_dtype (float64 or float32).

GN step as GaussNewton in Interval_PINN_REC/models/pinn_core.py: residuals r = (pred - target) / sqrt(rows), so
sum(r^2) = mse_loss; (J^T J + lam diag(J^T J)) delta = J^T r, theta <- theta - delta, accepted only if the loss
on the same mini-batch drops; lam / 3 on accept, x 10 and re-solve on reject up to 1e10. A fresh mini-batch per
iteration; a fully rejected iteration resets lam to its value before it and the run goes on.
"""
import time
import torch
from torch.func import functional_call, jacrev, vmap
from recon_variants import Variant, register, evaluate, fmt, take, mse_loss


@register
class SmallAdam(Variant):
    name = "small_adam"
    scratch = True

    def build(self, train):
        self.hidden = int(self.opts.get("hidden", 64)); self.context = int(self.opts.get("context", 32))
        return super().build(train)


@register
class SmallGN(SmallAdam):
    name = "small_gn"
    MAX_DAMPING = 1e10

    def fit(self, model, train, val, log):
        o, a = self.opts, self.args
        warm, iters, minutes = int(o.get("warmup", 5)), int(o.get("iters", 300)), float(o.get("minutes", 40))
        rows, chunk, lam = int(o.get("rows", 4096)), int(o.get("chunk", 512)), float(o.get("damping", 1e-3))
        sdt = getattr(torch, o.get("solve_dtype", "float64"))
        best = (-1.0, None, None)
        if warm > 0:                                  # AdamW warm-up with the default fit (best warm-up state kept)
            passes = a.passes; a.passes = warm
            ps = super().fit(model, train, val, log); a.passes = passes
            sc = max(e["score"] for e in log if e.get("pass_", 0) >= 1)
            best = (sc, f"warmup pass {ps}", {k: v.detach().clone() for k, v in model.state_dict().items()})

        names = [n for n, p in model.named_parameters()]
        shapes = [p.shape for p in model.parameters()]; sizes = [p.numel() for p in model.parameters()]
        bufs = dict(model.named_buffers())
        P = sum(sizes); print(f"GN: {P} parameters, {rows} rows x 4 residuals per iteration", flush=True)

        def flat():
            return torch.cat([p.detach().reshape(-1) for p in model.parameters()])

        def put(th):
            with torch.no_grad():
                for p, t in zip(model.parameters(), th.split(sizes)):
                    p.copy_(t.view_as(p))

        def one(params, x, t):                        # residual of one row (4,)
            return functional_call(model, (params, bufs), (x[None],))[0] - t

        jac = vmap(jacrev(one), in_dims=(None, 0, 0))
        g = torch.Generator(device="cpu").manual_seed(a.seed + 1); n = len(train["E"])
        t_start = time.time(); acc = rej = 0; recent = []
        model.eval()
        for it in range(1, iters + 1):
            b = take(train, torch.randperm(n, generator=g)[:rows].to(train["E"].device))
            x, tgt = self.features(b), b["target"]; nb = len(tgt); s = nb ** -0.5
            params = {k: v.detach() for k, v in model.named_parameters()}
            with torch.no_grad():
                r = ((model(x) - tgt) * s).reshape(-1)
            J = torch.empty(r.numel(), P, device=r.device, dtype=r.dtype)
            for lo in range(0, nb, chunk):
                jd = jac(params, x[lo:lo + chunk], tgt[lo:lo + chunk])          # {name: (m, 4, *shape)}
                m = x[lo:lo + chunk].shape[0]
                J[4 * lo:4 * (lo + m)] = torch.cat([jd[k].reshape(m * 4, -1) for k in names], 1) * s
            loss = float((r ** 2).sum())
            if it == 1:                               # check: grad of mse_loss = 2 J^T r
                gl = torch.cat([q.reshape(-1) for q in torch.autograd.grad(mse_loss(model(x), tgt), list(model.parameters()))])
                print(f"GN Jacobian check: |2 J^T r - grad| / |grad| = {float((2 * J.T @ r - gl).norm() / gl.norm()):.2e}", flush=True)
            A =(J.T @ J).to(sdt); gr = (J.T @ r).to(sdt); del J
            d = A.diagonal().clamp(min=1e-12).clone(); th = flat(); M = torch.empty_like(A)
            lam0, ok, new = lam, False, loss
            while lam <= self.MAX_DAMPING:
                M.copy_(A); M.diagonal().add_(lam * d)
                ch, info = torch.linalg.cholesky_ex(M)
                if info == 0:
                    put(th - torch.cholesky_solve(gr[:, None], ch)[:, 0].to(th.dtype))
                    with torch.no_grad():
                        new = float(mse_loss(model(x), tgt))
                    if new < loss:
                        ok = True; used = lam; lam = max(lam / 3, 1e-15); break
                    put(th)
                lam *= 10
            del A, M
            if ok:
                acc += 1; recent.append(new)
            else:
                rej += 1; used = lam; lam = lam0
            el = time.time() - t_start
            if it % 10 == 0 or it == 1 or not ok:
                print(f"GN iter {it}: batch loss {loss:.4f} -> {new:.4f}  damping {used:.2e}"
                      + ("" if ok else "  (rejected)") + f"  {el:.0f}s", flush=True)
            last = it == iters or el > 60 * minutes
            if it % 10 == 0 or last:
                ev = evaluate(self, model, val)[0]; tr = sum(recent[-10:]) / max(len(recent[-10:]), 1)
                log.append(dict(ev, iter=it, train=tr, damping=lam, accepted=acc, rejected=rej, dt=el))
                print(f"[GN {it:4d}] train {tr:.4f}  " + fmt(ev) + f"  acc {acc} rej {rej}  lam {lam:.2e}", flush=True)
                if ev["score"] > best[0]:
                    best = (ev["score"], f"GN iter {it}", {k: v.detach().clone() for k, v in model.state_dict().items()})
            if last:
                break
        print(f"GN: {acc} accepted, {rej} rejected, final damping {lam:.2e}, {time.time() - t_start:.0f}s", flush=True)
        model.load_state_dict(best[2])
        return best[1]
