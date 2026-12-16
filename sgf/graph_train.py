from __future__ import annotations
import copy, json, time, os
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence, Tuple, Union, Dict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from torch_geometric.nn import TransformerConv
from torch_geometric.data import Data

from .models import CNN,Cells
from .common import B,measures
v=SimpleNamespace(CNN=CNN,Cells=Cells,B=B,measures=measures)
window=SimpleNamespace(v=v)

from .models import GraphNLayer
STEPS=100
def train_arm(n_layers, h, b, target, y, sp, e_np, a_np, device, cnn_val, scale, cut, base, seed):
    fit, val = sp["fit"], sp["val"]
    window.v.B.set_seed(seed)
    model = GraphNLayer(n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    e_t = torch.as_tensor(e_np, device=device)
    a_t = torch.as_tensor(a_np, device=device)
    best = float(cnn_val)
    epoch = 0
    pred = base.copy()
    best_state = None
    for step in range(1, STEPS + 1):
        model.train()
        opt.zero_grad()
        q = model(h, e_t, a_t, b)
        (q[fit] - target[fit]).square().mean().backward()
        opt.step()
        if step == 1 or step % 5 == 0 or step == STEPS:
            model.eval()
            with torch.no_grad():
                qn = model(h, e_t, a_t, b).cpu().numpy() * scale
            score = window.v.measures(y[val], qn[val], cut)["vector_rmse"]
            if score < best:
                best, epoch, pred = score, step, qn
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
    del model, opt
    torch.cuda.empty_cache()
    if best_state is None:
        pred, epoch, best = base.copy(), 0, cnn_val
    return pred, epoch, best, best_state
