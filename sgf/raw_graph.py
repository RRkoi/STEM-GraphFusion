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

import h5py
NODE_KEYS_SCALAR=["alpha","Vol","I1","I2","I3","I4","I5"]
def clean(arr: np.ndarray) -> np.ndarray:
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

def resolve_haadf_scale_A_per_px(data_dir: str, fov_id: str) -> float:
    """Return Angstrom per pixel from HAADF Scale × Units(m)."""
    cands = [
        os.path.join(data_dir, f"{fov_id}_HAADF.h5"),
        os.path.join(data_dir, f"{fov_id.replace('Sm', 'SM')}_HAADF.h5"),
    ]
    path = next((p for p in cands if os.path.isfile(p)), None)
    if path is None:
        hits = [
            p
            for p in glob.glob(os.path.join(data_dir, "*HAADF*.h5"))
            if all(part in os.path.basename(p) for part in fov_id.split("_")[1:])
        ]
        path = hits[0] if hits else None
    if path is None:
        # fallback: 0.015625 nm/px = 0.15625 Å/px (dataset default)
        return 0.15625
    with h5py.File(path, "r") as f:
        scale = float(np.asarray(f["Scale"]).reshape(-1)[0])
        units_m = float(np.asarray(f["Units(m)"]).reshape(-1)[0]) if "Units(m)" in f else 1e-9
    # scale * units_m → meters/px → Angstrom/px
    return scale * units_m * 1e10

def lattice_lengths(f: h5py.File, n_nodes: int) -> np.ndarray:
    """||a||, ||b|| from 2×N lattice vectors (pixel components)."""
    a = clean(np.asarray(f["a"], dtype=np.float64))
    b = clean(np.asarray(f["b"], dtype=np.float64))
    if a.shape == (2, n_nodes):
        a = a.T
    if b.shape == (2, n_nodes):
        b = b.T
    a_len = np.linalg.norm(a, axis=1, keepdims=True)
    b_len = np.linalg.norm(b, axis=1, keepdims=True)
    return np.concatenate([a_len, b_len], axis=1).astype(np.float32)

def ab_length(f: h5py.File, n_nodes: int) -> np.ndarray:
    """||ab|| from 2×N ab vectors in the parameterization."""
    ab = clean(np.asarray(f["ab"], dtype=np.float64))
    if ab.shape == (2, n_nodes):
        ab = ab.T
    if ab.shape != (n_nodes, 2):
        raise ValueError(f"ab shape {ab.shape} incompatible with N={n_nodes}")
    return np.linalg.norm(ab, axis=1, keepdims=True).astype(np.float32)

def extract_node_features(f: h5py.File, n_nodes: int) -> np.ndarray:
    parts = [lattice_lengths(f, n_nodes)]
    for key in NODE_KEYS_SCALAR:
        arr = clean(np.asarray(f[key], dtype=np.float64)).reshape(-1)
        if arr.size != n_nodes:
            raise ValueError(f"{key} size {arr.size} != N={n_nodes}")
        parts.append(arr.reshape(n_nodes, 1).astype(np.float32))
    parts.append(ab_length(f, n_nodes))
    return np.concatenate(parts, axis=1).astype(np.float32)
