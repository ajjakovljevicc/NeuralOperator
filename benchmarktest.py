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
        return torch.gather(tgt, 1, idx.un)