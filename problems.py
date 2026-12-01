import math 
import torch 

def random_orth(B,d,gen):
    Q, R = torch.linalg.qr(torch.randn(B,d,d, generator=gen))
    return Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)


def random_spd(B,d,gen,lo,hi):
    Q = random_orth(B,d,gen)
    lam = torch.exp(torch.empty(B,d).uniform_(lo,hi, generator=gen))
    S = (Q * lam.unsqueeze(-2)) @ Q.transpose(-1, -2)
    R = (Q * lam.sqrt().unsqueeze(-2)) @ Q.transpose(-1, -2)
    return S, R

def _u(B, gen, lo, hi, *shape):
    return torch.empty(B, *shape).uniform_(lo, hi, generator=gen)

def family_subspace(d, r=8, seed=2026):
    g = torch.Generator().manual_seed(seed)
    return random_orth(1, d, g)[0, :, :r]

