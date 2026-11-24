import math 
import torch 

def random_orth(B,d,gen):
    Q, R = torch.linalg.qr(torch.randn(B,d,d, generator=gen))
    return Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)


def random_spd(B,d,gen,lo,hi):
    Q = random_orth(B,d,gen)
    lam = torch.exp(torch.empty(B,d).uniform_(lo,hi, generator=gen))