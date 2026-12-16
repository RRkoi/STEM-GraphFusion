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

from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }
def metrics_from_pred(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    return regression_metrics(y_true[m], y_pred[m])
def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
def save_json(p, obj):
    tmp = str(p)+'.tmp'
    with open(tmp,'w') as f: json.dump(obj,f,indent=2,allow_nan=False)
    os.replace(tmp,p)

B=SimpleNamespace(metrics_from_pred=metrics_from_pred,set_seed=set_seed,save_json=save_json)
def measures(y,p,angle_cut):
 e=p-y;mag=np.linalg.norm(y,axis=1);pmag=np.linalg.norm(p,axis=1);good=mag>angle_cut;pn=pmag[good];cos=np.sum(p[good]*y[good],axis=1)/np.maximum(pn*mag[good],1e-12);angle=np.degrees(np.arccos(np.clip(cos,-1,1)));angle[pn<1e-8]=180
 return {'vector_rmse':float(np.sqrt(np.mean(e**2))),'mean_vector_l2_error':float(np.linalg.norm(e,axis=1).mean()),'Px':B.metrics_from_pred(y[:,0],p[:,0]),'Py':B.metrics_from_pred(y[:,1],p[:,1]),'derived_magnitude':B.metrics_from_pred(mag,pmag),'angle_degrees':{'true_magnitude_above_fit_p10':float(angle_cut),'n':int(good.sum()),'mean':float(angle.mean()),'median':float(np.median(angle)),'p90':float(np.quantile(angle,.9)),'zero_prediction_count_penalized_180':int((pn<1e-8).sum())}}
def build_typed_edges(g, fit: np.ndarray):
    src, dst = g.edge_index.numpy()
    keep = src != dst
    src, dst = src[keep], dst[keep]
    rel = g.pos.numpy()[src] - g.pos.numpy()[dst]
    edge = np.column_stack((np.linalg.norm(rel, axis=1), rel)).astype(np.float32)
    pitch = float(
        np.median(edge[np.isin(dst, fit) & np.isin(src, fit), 0])
    )
    edge = edge / max(pitch, 1e-8)
    n = int(g.num_nodes)
    angles = np.arctan2(rel[:, 1], rel[:, 0])
    length = np.linalg.norm(rel, axis=1)
    nearest = np.full(n, np.inf)
    np.minimum.at(nearest, dst, length)
    eligible = (
        (length > 0)
        & np.isin(src, fit)
        & np.isin(dst, fit)
        & (length <= 1.2 * nearest[dst])
    )
    orientation = np.angle(np.exp(4j * angles[eligible]).mean()) / 4
    offset = angles - orientation
    directions = np.round(offset / (np.pi / 2)).astype(int) % 4
    deviation = np.abs(
        np.arctan2(
            np.sin(offset - directions * np.pi / 2),
            np.cos(offset - directions * np.pi / 2),
        )
    )
    axial = (deviation <= np.pi / 8).astype(np.float32)
    edge = np.column_stack((edge, axial, 1.0 - axial)).astype(np.float32)
    return src, dst, edge, float(axial.mean()), float(pitch)



EPS=1e-5
CLIP=8.0
def bit_constant_mask(emb: np.ndarray) -> np.ndarray:
    """True where float32 bit-pattern is identical across all nodes."""
    x = emb.astype(np.float32)
    return np.array(
        [len(np.unique(x[:, j].view(np.uint32))) == 1 for j in range(x.shape[1])],
        dtype=bool,
    )

def build_clean_emb(emb: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, dict]:
    """float64 z-score; strictly zero confirmed-constant aux64 channels."""
    emb64 = emb.astype(np.float64)
    mu = emb64[fit].mean(0)
    sd = emb64[fit].std(0)
    sdf = np.maximum(sd, EPS)
    h = np.clip((emb64 - mu) / sdf, -CLIP, CLIP)
    const = bit_constant_mask(emb)
    aux_const = const.copy()
    aux_const[:128] = False  # only aux
    aux_const[192:] = False
    h[:, aux_const] = 0.0
    # safety: if any aux left non-zero but marked const elsewhere — already handled
    params = {
        "mu": mu.astype(np.float64),
        "sd": sd.astype(np.float64),
        "sd_floor": sdf.astype(np.float64),
        "const_mask_all": const,
        "aux_const_mask": aux_const,
        "eps": EPS,
        "clip": CLIP,
        "n_aux_const": int(aux_const.sum()),
        "n_img_bit_const": int(const[:128].sum()),
        "aux_absmax_after_zero": float(np.abs(h[:, 128:192]).max()),
    }
    return h.astype(np.float32), params
