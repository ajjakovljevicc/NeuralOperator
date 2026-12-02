#Trains the brenier neural op on a family of d-dim OT problems 
#Supervision comes for free from the problem construction (nu=grad(phi)#mu with a known convex phi)

import argparse
import math
import random
import time

import torch

from model import SlicedBrenierOperator
from problems import Problems, family_subspace, nmse
from opt_transp_util import gaussian_plugin_map


def make_batch(B, d, U, gen, rng, n_choices=(256, 512), n_query=256):
    family = "ridge" if rng.random() < 0.85 else "gauss"
    source = "gauss" if rng.random() < 0.75 else "gmm"
    P = Problems(B, d, gen, family=family, source=source, U=U)
    n, m = rng.choice(n_choices), rng.choice(n_choices)
    x, y = P.sample_source(n, gen), P.sample_target(m, gen)
    xq = P.sample_source(n_query, gen)
    return x, y, xq, P.T(xq)


@torch.no_grad()
def validate(model, val):
    model.eval()
    x, y, xq, Tq = val
    err = nmse(model(x, y)(xq), Tq, y).mean().item()
    model.train()
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--slices", type=int, default=64)
    ap.add_argument("--quantiles", type=int, default=16)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="bno_d64.pt")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    torch.manual_seed(args.seed)
    gen, rng = torch.Generator().manual_seed(args.seed), random.Random(args.seed)
    U = family_subspace(args.d)          # hidden family structure (data generator only)

    config = dict(d=args.d, n_slices=args.slices, n_quantiles=args.quantiles, h=args.hidden, n_layers=args.layers)
    model = SlicedBrenierOperator(**config)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, args.steps) / args.steps)))
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    # fixed validation set (in-distribution ridge family, Gaussian source)
    vgen = torch.Generator().manual_seed(10_000)
    P = Problems(32, args.d, vgen, family="ridge", source="gauss", U=U)
    vx, vy = P.sample_source(512, vgen), P.sample_target(512, vgen)
    vq = P.sample_source(1024, vgen)
    val = (vx, vy, vq, P.T(vq))
    base = nmse(gaussian_plugin_map(vx, vy)(vq), val[3], vy).mean().item()
    print(f"validation NMSE of the Gaussian plug-in baseline: {base:.4f}")

    t0, run, best = time.time(), 0.0, float("inf")
    for step in range(1, args.steps + 1):
        x, y, xq, Tq = make_batch(args.batch, args.d, U, gen, rng)
        loss = nmse(model(x, y)(xq), Tq, y).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0 or step == args.steps:
            v = validate(model, val)
            if v < best:
                best = v
                torch.save(dict(state=model.state_dict(), config=config, step=step, val=v), args.out)
            print(f"step {step:5d}  train {run:.4f}  val {v:.4f}  (plug-in {base:.4f})  "
                  f"{time.time() - t0:6.0f}s", flush=True)
    print(f"best validation NMSE {best:.4f} -> saved {args.out}")


if __name__ == "__main__":
    main()
