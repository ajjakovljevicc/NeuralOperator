#entropic optimal transport utilities batched in pytorch 
#conventions
#x: (B, n, d) source samples,  y : (B, m, d) target samples
#C: (B, n, m) cost matrix, C_ij = ||x_i - y_j||^2 / 2
#f: (B, n) source potential,   g : (B, m) target potential 


import math 
import torch 

def sq_cost(x, y):
    x2 = (x * x).sum(-1, keepdim=True)              # (B, n, 1)
    y2 = (y * y).sum(-1).unsqueeze(-2)              # (B, 1, m)
    return (0.5 * (x2 + y2) - x @ y.transpose(-1, -2)).clamp_min(0.0)

def c_transform(g, C, eps):
    m = C.shape[-1]
    return -eps * (torch.logsumexp((g.unsqueeze(-2) - C) / eps, dim=-1) - math.log(m))

def semi_dual(g, C, eps):
    return g.mean(-1) + c_transform(g, C, eps).mean(-1)

def marginal_error(g, C, eps):
    f = c_transform(g, C, eps)                      # rows exact for (f, g)
    g2 = c_transform(f, C.transpose(-1, -2), eps)   # columns exact for (f, g2)
    f2 = c_transform(g2, C, eps)
    return (torch.exp((f - f2) / eps) - 1.0).abs().mean(-1)

@torch.no_grad()
def sinkhorn(C, eps, g0=None, tol=1e-3, max_iter=20000, eps_start=None, scaling=0.5):
    B, n, m = C.shape
    Ct = C.transpose(-1, -2)
    g = torch.zeros(B, m, device=C.device) if g0 is None else g0.clone()
    f_prev, it, k = None, 0, 0
    cur = eps if eps_start is None else max(eps, eps_start)
    while it < max_iter:
        f = c_transform(g, C, cur)
        if cur == eps and f_prev is not None:
            err = (torch.exp((f_prev - f) / eps) - 1.0).abs().mean(-1).max()
            if err <= tol:
                break
        g = c_transform(f, Ct, cur)
        f_prev = f if cur == eps else None
        it += 1
        if cur > eps:
            k += 1
            cur = max(eps, eps_start * scaling**k)
    return g, it

def entropic_map(xp, y, g, eps):
    w = torch.softmax((g.unsqueeze(-2) - sq_cost(xp, y)) / eps, dim=-1)
    return (w @ y) 



