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

#Gaussian layer 
def _spd_power(S, p):
    lam, Q = torch.linalg.eigh(S)
    return (Q * lam.clamp_min(1e-10).pow(p).unsqueeze(-2)) @ Q.transpose(-1, -2)


def gaussian_ot_matrix(S1, S2):
    S1h, S1ih = _spd_power(S1, 0.5), _spd_power(S1, -0.5)
    M = S1h @ S2 @ S1h
    M = 0.5 * (M + M.transpose(-1, -2))
    return S1ih @ _spd_power(M, 0.5) @ S1ih


def ledoit_wolf(xc):
    #Ledoit-Wolf shrunk covariance of centred samples xc (B, n, d)
    B, n, d = xc.shape
    S = xc.transpose(-1, -2) @ xc / n
    I = torch.eye(d, dtype=xc.dtype, device=xc.device)
    mu = torch.diagonal(S, dim1=-2, dim2=-1).mean(-1)
    delta = (S - mu[:, None, None] * I).pow(2).sum((-1, -2))
    sq = xc.pow(2).sum(-1)
    xSx = ((xc @ S) * xc).sum(-1)
    beta = (sq.pow(2) - 2 * xSx + S.pow(2).sum((-1, -2))[:, None]).sum(-1) / n ** 2
    rho = (torch.minimum(beta, delta) / delta).clamp(0, 1)
    return (1 - rho)[:, None, None] * S + (rho * mu)[:, None, None] * I


def gaussian_plugin_map(x, y):
    #Classical baseline: fit Gaussians (Ledoit-Wolf) and use the closed-form map. Returns a function T(xq).
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    A = gaussian_ot_matrix(ledoit_wolf((x - mx).double()), ledoit_wolf((y - my).double())).float()
    return lambda xq: my + (xq - mx) @ A


