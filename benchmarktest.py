import argsparse
import json
import statistics
import time

import numpy as np
import ot 
import torch 

from model import SlideBrenierOperator
from opt_transp_util import entropic_map, gaussian_plugin_map, sinkhorn, sq_cost
from problems import Problems, family_subspace, nmse, normalize 

EPS_GRID = (1.0, 2.0, 4.0) 

def sinkhorn_map(x,y,eps):
    xn, yn, mx, my, s = normalize(x,y)
    g, it = sinkhorn(sq_cost(xn,yn), eps, tol=1e-3)
    return (lambda xq: my + s * entropic_map((xq-mx) / s, yn, g, eps)), it

def emd_map(x,y):
    B, n, _ = x.shape
    m = y.shape[1]
    targets = []
    for b in range(B):
        M = sq_cost(x[b:b + 1], y[b:b+1])[0].double().numpy()
        P = ot.emd(np.full(n,1/n), np.full(m, 1/m),M)
        targets.append(torch.from_numpy(P*n).float() @ y[b])
    tgt = torch.stack(targets)

    def T(xq):
        idx = torch.cdist(xq,x).argmin(-1)
        return torch.gather(tgt, 1, idx.unsqueeze(-1).unsqueeze(-1).expand(-1,-1,tgt.shape[-1]))
    return T


def evaluate(method, P, x, y, xq, Tq, yref, eps=None):
    """NMSE per problem; large problems are processed in chunks to bound memory."""
    chunk = max(1, (1 << 24) // (x.shape[1] * y.shape[1]))
    if x.shape[0] > chunk:
        return torch.cat([evaluate(method, P, x[i:i + chunk], y[i:i + chunk], xq[i:i + chunk],
                                   Tq[i:i + chunk], yref[i:i + chunk], eps)
                          for i in range(0, x.shape[0], chunk)])
    with torch.no_grad():
        if method == "sinkhorn":
            T, _ = sinkhorn_map(x, y, eps)
        elif method == "emd":
            T = emd_map(x, y)
        elif method == "plugin":
            T = gaussian_plugin_map(x, y)
        else:
            T = method(x, y)
        return nmse(T(xq), Tq, yref)


def make_test(B, d, seed, family, source, U, n, m, n_query=1024):
    gen = torch.Generator().manual_seed(seed)
    P = Problems(B, d, gen, family=family, source=source, U=U)
    x, y = P.sample_source(n, gen), P.sample_target(m, gen)
    xq = P.sample_source(n_query, gen)
    return P, x, y, xq, P.T(xq), P.sample_target(4096, gen)


def timed(fn, reps):
    fn()                                   
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="bno_d64.pt")
    ap.add_argument("--problems", type=int, default=64)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    torch.set_num_threads(2)

    ck = torch.load(args.ckpt)
    model = SlicedBrenierOperator(**ck["config"]).eval()
    model.load_state_dict(ck["state"])
    d = ck["config"]["d"]
    U = family_subspace(d)
    res = dict(d=d, n=args.n, checkpoint_step=ck["step"])

    families = [
        ("Ridge (training family)", "ridge", "gauss", U),
        ("Ridge, mixture source", "ridge", "gmm", U),
        ("Affine (Gaussian)", "gauss", "gauss", U),
        ("Gated-affine (held-out family)", "lse", "gauss", U),
        ("Ridge, no shared subspace", "ridge", "gauss", None),
    ]

    #1. accuracy at n = m = args.n 
    acc = {}
    for i, (name, fam, src, UU) in enumerate(families):
        # tune Sinkhorn's eps on a separate validation draw of the same family
        val = make_test(16, d, 50_000 + i, fam, src, UU, args.n, args.n)
        eps = min(EPS_GRID, key=lambda e: evaluate("sinkhorn", *val, eps=e).mean().item())
        test = make_test(args.problems, d, 60_000 + i, fam, src, UU, args.n, args.n)
        row = {"sinkhorn_eps": eps}
        for meth, fn in [("sinkhorn", "sinkhorn"), ("emd", "emd"), ("plugin", "plugin"), ("sbno", model)]:
            e = evaluate(fn, *test, eps=eps)
            row[meth] = dict(mean=e.mean().item(), sem=(e.std() / len(e) ** 0.5).item())
        acc[name] = row
        print(f"{name:32s} " + "  ".join(f"{k} {v['mean']:.3f}" for k, v in row.items() if k != "sinkhorn_eps")
              + f"  (eps={eps})", flush=True)
    res["accuracy"] = acc

    #2. discretisation invariance: train at n in {256, 512}, test across n
    sweep = {}
    eps_r = acc["Ridge (training family)"]["sinkhorn_eps"]
    for n in (128, 256, 512, 1024, 2048, 4096):
        test = make_test(32, d, 70_000, "ridge", "gauss", U, n, n)
        sweep[n] = {meth: evaluate(fn, *test, eps=eps_r).mean().item()
                    for meth, fn in [("sinkhorn", "sinkhorn"), ("plugin", "plugin"), ("sbno", model)]}
        print(f"n=m={n:5d}  " + "  ".join(f"{k} {v:.3f}" for k, v in sweep[n].items()), flush=True)
    res["sample_sweep"] = sweep

    #3. wall-clock time per problem (CPU, 2 threads)
    timing = {}
    for n in (512, 1024, 4096):
        P, x, y, xq, _, _ = make_test(1, d, 80_000, "ridge", "gauss", U, n, n)
        row = {}
        with torch.no_grad():
            row["sinkhorn"] = timed(lambda: sinkhorn_map(x, y, eps_r)[0](xq), 5)
            row["sinkhorn_iters"] = sinkhorn_map(x, y, eps_r)[1]
            row["emd"] = timed(lambda: emd_map(x, y)(xq), 3 if n < 4096 else 1)
            row["plugin"] = timed(lambda: gaussian_plugin_map(x, y)(xq), 10)
            row["sbno"] = timed(lambda: model(x, y)(xq), 10)
        timing[n] = row
        print(f"time n=m={n:5d}: " + "  ".join(
            f"{k} {v * 1e3:.1f}ms" if k != "sinkhorn_iters" else f"({v} Sinkhorn iters)" for k, v in row.items()),
            flush=True)
    res["timing_seconds"] = timing

    #4. Brenier structure: monotonicity <T(x)-T(x'), x-x'> >= 0
    P, x, y, xq, _, _ = make_test(8, d, 90_000, "ridge", "gauss", U, args.n, args.n, n_query=2048)
    with torch.no_grad():
        Tx = model(x, y)(xq)
    i, j = torch.randint(2048, (2, 20_000))
    mono = ((Tx[:, i] - Tx[:, j]) * (xq[:, i] - xq[:, j])).sum(-1)
    res["monotonicity_min"] = mono.min().item()
    print(f"min <T(x)-T(x'), x-x'> over 160k random pairs: {mono.min().item():.4f} (>= 0 required)")

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
