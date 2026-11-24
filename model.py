import math 
import torch.nn as nn 
import torch.nn.functional as F 

from ot_utils import ledoit_wolf, gaussian_ot_matrix
from problems import normalize 

def mlp(i,h,o):
    return nn.Sequential(nn.Linear(i,h), nn.ReLU(), nn.Linear(h,o))

