import math 
import torch
import torch.nn as nn
import torch.nn.functional as F 

from opt_transp_util import ledoit_wolf, gaussian_ot_matrix
from problems import normalize 

def mlp(i,h,o):
    return nn.Sequential(nn.Linear(i,h), nn.ReLU(), nn.Linear(h,o))


class SlicedBrenierOperator(nn.Module):
    def __init__(self, d, n_slices=64, n_quantiles=16, h=128, n_layers=3, heads=4):
        super().__init__()
        self.d, self.R, self.L = d, n_slices, n_quantiles
        self.theta = nn.Parameter(torch.randn(n_slices, d) / math.sqrt(d))     # slice bank
        self.register_buffer("levels", (torch.arange(n_quantiles) + 0.5) / n_quantiles)
        self.slice_emb = nn.Parameter(torch.zeros(n_slices, h))
        self.feat = mlp(3 * n_quantiles + 3, h, h)
        layer = nn.TransformerEncoderLayer(h, heads, 2 * h, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(h)
        self.head_mix = nn.Linear(h, n_slices)
        self.head_amp = nn.Linear(h, 1)
        self.head_slope = nn.Linear(h, 1)
        self.head_off = nn.Linear(h, 1)
        self.head_lam = nn.Linear(h, 1)
        nn.init.zeros_(self.head_lam.weight)
        nn.init.zeros_(self.head_lam.bias)
        nn.init.zeros_(self.head_mix.weight)
        nn.init.zeros_(self.head_mix.bias)
        nn.init.constant_(self.head_amp.bias, -1.0)

    # pieces
    @staticmethod
    def bures(xn, yn):
        Sx, Sy = ledoit_wolf(xn.double()), ledoit_wolf(yn.double())
        return gaussian_ot_matrix(Sx, Sy).float()

    def quantiles(self, p):
        #p: (B, n, R) projections -> (B, R, L) empirical quantile functions
        return torch.quantile(p.transpose(1, 2), self.levels, dim=-1).permute(1, 2, 0)

    def ridges(self, xn, yn, A):
        Th = F.normalize(self.theta, dim=-1)                          # (R, d)
        px, py, pb = xn @ Th.T, yn @ Th.T, (xn @ A) @ Th.T            # (B, n|m, R)
        qx, qy, qb = self.quantiles(px), self.quantiles(py), self.quantiles(pb)
        feats = torch.cat([qy - qb, qb, qx,
                           px.std(1).unsqueeze(-1), py.std(1).unsqueeze(-1), pb.std(1).unsqueeze(-1)], -1)
        tok = self.ln(self.mixer(self.feat(feats) + self.slice_emb))  # (B, R, h)
        w = F.normalize(Th + self.head_mix(tok) @ Th, dim=-1)        # (B, R, d)
        alpha = F.softplus(self.head_amp(tok)).squeeze(-1)           # amplitude  >= 0
        k = F.softplus(self.head_slope(tok)).squeeze(-1) + 0.1       # steepness  > 0
        c = self.head_off(tok).squeeze(-1)
        lam = self.head_lam(tok).squeeze(-1)
        return w, alpha, k, c, lam

    @staticmethod
    def quadratic(A, w, lam, floor=1e-3):
        #PSD projection of A + sum_r lam_r w_r w_r' (keeps phi convex)
        M = A + torch.einsum("br,bri,brj->bij", lam, w, w)
        ev, Q = torch.linalg.eigh(0.5 * (M + M.transpose(-1, -2)).double())
        return ((Q * ev.clamp_min(floor).unsqueeze(-2)) @ Q.transpose(-1, -2)).float()

    @staticmethod
    def ridge_grad(u, w, alpha, k, c):
        #grad_u sum_r (alpha_r/k_r) softplus(k_r <w_r,u> + c_r)  -> (B, q, d)
        pre = k.unsqueeze(1) * (u @ w.transpose(-1, -2)) + c.unsqueeze(1)
        return (torch.sigmoid(pre) * alpha.unsqueeze(1)) @ w

    # Main API
    def forward(self, x, y):
        #x: (B,n,d) samples of mu, y: (B,m,d) samples of nu (unpaired, any n, m)
        #Returns T, a function mapping query points (B,q,d) -> (B,q,d), original units
        xn, yn, mx, my, s = normalize(x, y)
        A = self.bures(xn, yn)
        w, alpha, k, c, lam = self.ridges(xn, yn, A)
        Q = self.quadratic(A, w, lam)
        shift = -self.ridge_grad(xn, w, alpha, k, c).mean(1, keepdim=True)

        def T(xq):
            u = (xq - mx) / s
            return my + s * (u @ Q + self.ridge_grad(u, w, alpha, k, c) + shift)

        T.params = dict(A=A, Q=Q, w=w, alpha=alpha, k=k, c=c, lam=lam, scale=s, mx=mx, my=my)
        return T

    def potential(self, x, y):
        #phi in the normalised frame, up to the linear mean-correction term
        xn, yn, *_ = normalize(x, y)
        A = self.bures(xn, yn)
        w, alpha, k, c, lam = self.ridges(xn, yn, A)
        Q = self.quadratic(A, w, lam)
        def phi(u):
            pre = k.unsqueeze(1) * (u @ w.transpose(-1, -2)) + c.unsqueeze(1)
            return 0.5 * ((u @ Q) * u).sum(-1) + (F.softplus(pre) * (alpha / k).unsqueeze(1)).sum(-1)
        return phi
