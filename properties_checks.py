#Numerical checks of the claims in the README

#1. T is exactly the gradient of the predicted potential phi
#2. T is monotone: <T(x) - T(x'), x - x'> >= 0 for distinct pairs.
#3. phi is midpoint convex on random chords
#4. The PSD projection is needed: A + sum_r lam_r w_r w_r' is indefinite before projection
#5. The learned slice directions point into the family's hidden subspace

import torch
import torch.nn.functional as F

from model import SlicedBrenierOperator
from problems import Problems, family_subspace, normalize

torch.set_num_threads(2)
ck = torch.load("bno_d64.pt")
op = SlicedBrenierOperator(**ck["config"]).eval()
op.load_state_dict(ck["state"])
d = ck["config"]["d"]
U = family_subspace(d)
gen = torch.Generator().manual_seed(123)
P = Problems(16, d, gen, family="ridge", U=U)
x, y = P.sample_source(512, gen), P.sample_target(512, gen)
xq = P.sample_source(256, gen)

with torch.no_grad():
    T = op(x, y)
    Tx = T(xq)
p = T.params

# 1. T == grad phi (up to the constant mean shift)
u = ((xq - p["mx"]) / p["scale"]).requires_grad_(True)
phi = op.potential(x, y)
g = torch.autograd.grad(phi(u).sum(), u)[0]
diff = (Tx - p["my"]) / p["scale"] - g
diff = diff - diff.mean(1, keepdim=True)
print(f"1. max |T - grad phi|                      : {diff.abs().max().item():.1e}")

# 2. monotonicity
i, j = torch.randint(256, (2, 20_000))
keep = i != j
mono = ((Tx[:, i[keep]] - Tx[:, j[keep]]) * (xq[:, i[keep]] - xq[:, j[keep]])).sum(-1)
print(f"2. min <T(x)-T(x'), x-x'> over {mono.numel():,} pairs : {mono.min().item():.3f}  (must be >= 0)")

# 3. midpoint convexity
with torch.no_grad():
    a, b = u.detach(), u.detach()[:, torch.randperm(256)]
    gap = 0.5 * (phi(a) + phi(b)) - phi(0.5 * (a + b))
print(f"3. min midpoint-convexity gap              : {gap.min().item():.3f}  (must be >= 0)")

# 4. PSD projection
with torch.no_grad():
    xn, yn, *_ = normalize(x, y)
    A = op.bures(xn, yn)
    w, _, _, _, lam = op.ridges(xn, yn, A)
    M = A + torch.einsum("br,bri,brj->bij", lam, w, w)
    ev = torch.linalg.eigvalsh(0.5 * (M + M.transpose(-1, -2)).double())[:, 0]
print(f"4. problems with an indefinite quadratic    : {(ev < 0).sum().item()}/{len(ev)} "
      f"(min eigenvalue {ev.min().item():.2f} to {ev.max().item():.2f}) -> projection needed")

# 5. learned directions vs the hidden subspace
share = (F.normalize(op.theta.detach(), dim=-1) @ U).pow(2).sum(-1)       # squared length inside U
rnd = (F.normalize(torch.randn(100_000, d, generator=gen), dim=-1) @ U).pow(2).sum(-1)
print(f"5. learned directions mostly inside subspace: {(share > 0.5).sum().item()}/{len(share)} "
      f"(random: {(rnd > 0.5).float().mean().item() * 100:.3f}%)")
print(f"   mean share of length inside subspace     : learned {share.sqrt().mean().item():.0%}, "
      f"random {rnd.sqrt().mean().item():.0%}")