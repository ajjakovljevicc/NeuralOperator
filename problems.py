import math 
import torch 

def random_orth(B,d,gen):
    Q, R = torch.linalg.qr(torch.randn(B,d,d, generator=gen))
    return Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)


def random_spd(B,d,gen,lo,hi):
    Q = random_orth(B,d,gen)
    lam = torch.exp(torch.empty(B, d).uniform_(math.log(lo), math.log(hi), generator=gen))
    S = (Q * lam.unsqueeze(-2)) @ Q.transpose(-1, -2)
    R = (Q * lam.sqrt().unsqueeze(-2)) @ Q.transpose(-1, -2)
    return S, R

def _u(B, gen, lo, hi, *shape):
    return torch.empty(B, *shape).uniform_(lo, hi, generator=gen)

def family_subspace(d, r=8, seed=2026):
    g = torch.Generator().manual_seed(seed)
    return random_orth(1, d, g)[0, :, :r]

class Problems:
    #A batch of B OT problems mu_b -> nu_b in R^d with known Brenier maps.

    def __init__(self, B, d, gen, family="ridge", source="gauss", U=None):
        self.B, self.d, self.family, self.source = B, d, family, source
        self.U = torch.eye(d) if U is None else U
        r = self.U.shape[1]
        #Source measure
        self.m1 = 2.0 * torch.randn(B, d, generator=gen)
        if source == "gauss":
            self.S1, self.L1 = random_spd(B, d, gen, 0.25, 4.0)
        else:                                              # 4 component GMM
            K = 4
            self.gm_mu = 1.5 * torch.randn(B, K, d, generator=gen)
            self.gm_mu -= self.gm_mu.mean(1, keepdim=True)
            Sk, self.gm_L = random_spd(B * K, d, gen, 0.1, 1.0)
            self.gm_L = self.gm_L.view(B, K, d, d)
            Sk = Sk.view(B, K, d, d)
            self.S1 = Sk.mean(1) + torch.einsum("bki,bkj->bij", self.gm_mu, self.gm_mu) / K
        #Map: affine part (all families)
        self.m2 = 2.0 * torch.randn(B, d, generator=gen)
        self.A, _ = random_spd(B, d, gen, 0.5, 2.0)
        if family == "ridge":
            K = 4
            a = torch.randn(B, K, r, generator=gen) @ self.U.T
            self.a = a / a.norm(dim=-1, keepdim=True)
            self.sd = torch.einsum("bki,bij,bkj->bk", self.a, self.S1, self.a).sqrt()
            self.alpha = _u(B, gen, 8.0, 20.0, K)
            self.alpha *= (torch.rand(B, K, generator=gen) < 0.75)     # 0-4 active ridges
            self.c = _u(B, gen, -1.0, 1.0, K)
            self.s = _u(B, gen, 0.05, 0.3, K)
        elif family == "lse":
            K = 3
            self.Ak, _ = random_spd(B * K, r, gen, 0.5, 2.0)
            self.Ak = self.Ak.view(B, K, r, r)
            self.bk = 4.0 * torch.randn(B, K, r, generator=gen)
            self.tau = 2.0

    #Sampling
    def sample_source(self, n, gen):
        B, d = self.B, self.d
        z = torch.randn(B, n, d, generator=gen)
        if self.source == "gauss":
            return self.m1.unsqueeze(1) + z @ self.L1.transpose(-1, -2)
        K = self.gm_mu.shape[1]
        k = torch.randint(K, (B, n), generator=gen)
        zk = torch.einsum("bnj,bkij->bkni", z, self.gm_L)              # (B,K,n,d)
        pick = k[:, None, :, None].expand(B, 1, n, d)
        noise = torch.gather(zk, 1, pick).squeeze(1)
        mk = self.gm_mu[torch.arange(B)[:, None], k]
        return self.m1.unsqueeze(1) + mk + noise

    def T(self, x):
        #Exact Brenier map, x: (B, q, d) -> (B, q, d)
        xc = x - self.m1.unsqueeze(1)
        out = self.m2.unsqueeze(1) + xc @ self.A           # A symmetric
        if self.family == "ridge":
            u = (xc @ self.a.transpose(-1, -2)) / self.sd.unsqueeze(1)    # (B,q,K)
            sig = torch.sigmoid((u - self.c.unsqueeze(1)) / self.s.unsqueeze(1))
            out = out + (sig * self.alpha.unsqueeze(1)) @ self.a
        elif self.family == "lse":
            # grad of tau * LSE_k(q_k(U'x)/tau), q_k(z) = z'A_k z/2 + b_k'z
            z = xc @ self.U                                               # (B,q,r)
            Az = torch.einsum("bkij,bqj->bqki", self.Ak, z)               # (B,q,K,r)
            q = 0.5 * (z.unsqueeze(2) * Az).sum(-1) + (z.unsqueeze(2) * self.bk.unsqueeze(1)).sum(-1)
            w = torch.softmax(q / self.tau, dim=-1)
            out = out + (w.unsqueeze(-1) * (Az + self.bk.unsqueeze(1))).sum(2) @ self.U.T
        return out

    def sample_target(self, m, gen):
        return self.T(self.sample_source(m, gen))


def normalize(x, y):
    #Center each cloud and divide both by a common scale s
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    xc, yc = x - mx, y - my
    d = x.shape[-1]
    s = torch.sqrt(0.5 * (xc.pow(2).sum(-1).mean(1) + yc.pow(2).sum(-1).mean(1)) / d)
    s = s.view(-1, 1, 1)
    return xc / s, yc / s, mx, my, s


def nmse(T_hat, T_true, y_ref):
    #Normalised map error E||T_hat - T*||^2 / Var(nu)
    var = (y_ref - y_ref.mean(1, keepdim=True)).pow(2).sum(-1).mean(1)
    return (T_hat - T_true).pow(2).sum(-1).mean(1) / var
