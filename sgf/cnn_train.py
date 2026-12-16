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
def train_cnn(x, shape, vec, sp, d, device, seed: int):
    """Same as window.train but with configurable seed."""
    fi, vi = sp["fit"], sp["val"]
    mean = vec[fi].mean(0)
    scale = float(max(np.sqrt(np.mean(np.var(vec[fi], axis=0))), 1e-6))
    vn = ((vec - mean) / scale).astype("float32")
    cut = float(np.quantile(np.linalg.norm(vec[fi], axis=1), 0.1))
    window.v.B.set_seed(seed)
    model = window.v.CNN().to(device)
    loader = DataLoader(
        window.v.Cells(x, shape, vn, fi), batch_size=96, shuffle=True, num_workers=0
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 80)

    def infer(ids):
        model.eval()
        pp, hh = [], []
        with torch.no_grad():
            for xx, ss, yy in DataLoader(
                window.v.Cells(x, shape, vn, ids), batch_size=256
            ):
                h = model.encode(xx.to(device), ss.to(device))
                pp.append(model.head(h).cpu().numpy() * scale + mean)
                hh.append(h.cpu().numpy())
        return np.concatenate(pp), np.concatenate(hh)

    best = np.inf
    state = None
    bestep = 0
    curve = []
    start = time.time()
    for ep in range(1, 81):
        model.train()
        losses = []
        for xx, ss, yy in loader:
            opt.zero_grad()
            loss = (model(xx.to(device), ss.to(device)) - yy.to(device)).square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == 80:
            pred, _ = infer(vi)
            m = window.v.measures(vec[vi], pred, cut)
            curve.append({"epoch": ep, "fit_loss": float(np.mean(losses)), "val": m})
            print(d.name, "seed", seed, "epoch", ep, "val_vector_RMSE", m["vector_rmse"], flush=True)
            if m["vector_rmse"] < best:
                best = m["vector_rmse"]
                bestep = ep
                state = copy.deepcopy(model.state_dict())
            window.v.B.save_json(d / "curve.json", curve)
    model.load_state_dict(state)
    pred, h = infer(np.arange(len(vec)))
    torch.save(
        {
            "state_dict": state,
            "vector_mean_fit": mean.tolist(),
            "vector_scale_fit_shared": scale,
            "best_epoch": bestep,
            "selection": "val_vector_rmse",
            "seed": seed,
        },
        d / "local.pt",
    )
    np.savez_compressed(d / "predictions.npz", pred_vector=pred, emb=h)
    result = {
        "best_epoch": bestep,
        "seed": seed,
        "seconds": time.time() - start,
        "parameters": sum(t.numel() for t in model.parameters()),
        **{k: window.v.measures(vec[sp[k]], pred[sp[k]], cut) for k in ("fit", "val", "test")},
    }
    del model, opt
    torch.cuda.empty_cache()
    return result
