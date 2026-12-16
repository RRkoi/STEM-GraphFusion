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

import glob,h5py
from scipy.spatial import cKDTree
from typing import Optional
def resolve_haadf_path(data_dir: str, fov_id: str) -> str:
    """Match Sm_10_0 -> SM_10_0_HAADF.h5 or Sm_10_0_HAADF.h5."""
    cands = [
        os.path.join(data_dir, f"{fov_id}_HAADF.h5"),
        os.path.join(data_dir, f"{fov_id.replace('Sm', 'SM')}_HAADF.h5"),
        os.path.join(data_dir, f"{fov_id.upper()}_HAADF.h5"),
    ]
    for p in cands:
        if os.path.isfile(p):
            return p
    # fuzzy
    hits = [
        p
        for p in glob.glob(os.path.join(data_dir, "*HAADF*.h5"))
        if fov_id.lower().replace("sm", "") in os.path.basename(p).lower().replace("sm", "")
        and all(part in os.path.basename(p) for part in fov_id.split("_")[1:])
    ]
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(f"No HAADF for {fov_id} in {data_dir}")

def load_haadf(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        img = np.asarray(f["MainImage"][:], dtype=np.float32)
        scale = np.asarray(f["Scale"][:], dtype=np.float32).reshape(-1)
    return img, scale

UC_DIR=Path("data/Dataset")
INPUT_ROOT=Path("work/inputs")
def build_fov_inputs(fv: str, g):
    """Pre-lock mid_y bands; 80×80 from xy_COM-40; gap≥80 across splits."""
    ix = g.keep_index_original.numpy()
    with h5py.File(UC_DIR / f"{fv}_UCParameterization.h5", "r") as f:
        com = np.asarray(f["xy_COM"], dtype=np.float64).T[ix]  # (N,2) x,y in HAADF
        y_lab = np.asarray(f["Pxy"], dtype=np.float32).T[ix]
    # window80 origin so that center ≈ COM
    origin = np.floor(com - 40.0 + 1e-9).astype(int)
    y_coord = origin[:, 1]

    # Use all keep nodes (no bounded prior on most FOVs)
    a, b = np.quantile(y_coord, [0.6, 0.8])
    sp = {
        "fit": np.flatnonzero(y_coord < a - 40),
        "val": np.flatnonzero(y_coord >= b + 40),
        "test": np.flatnonzero((y_coord >= a + 40) & (y_coord < b - 40)),
    }
    # If too small, widen by shrinking margins once
    if min(map(len, sp.values())) < 400:
        sp = {
            "fit": np.flatnonzero(y_coord < a - 20),
            "val": np.flatnonzero(y_coord >= b + 20),
            "test": np.flatnonzero((y_coord >= a + 20) & (y_coord < b - 20)),
        }
    assert min(map(len, sp.values())) >= 300, {k: len(v) for k, v in sp.items()}

    gaps = {}
    for left, right in [("fit", "val"), ("fit", "test"), ("val", "test")]:
        d = cKDTree(origin[sp[left]]).query(origin[sp[right]], p=np.inf)[0]
        gap = float(d.min())
        assert gap >= 80, (fv, left, right, gap)
        assert int((d < 80).sum()) == 0
        gaps[f"{left}_{right}"] = gap

    image, _ = load_haadf(resolve_haadf_path(str(UC_DIR), fv))
    image = image.T
    H, W = image.shape

    def bounds(i):
        c0, r0 = origin[i]
        return max(0, c0), min(W, c0 + 80), max(0, r0), min(H, r0 + 80), c0, r0

    covered = np.zeros((H, W), dtype=bool)
    for i in sp["fit"]:
        c, e, r, f, _, _ = bounds(i)
        if c < e and r < f:
            covered[r:f, c:e] = True
    pix = image[covered & np.isfinite(image)]
    assert pix.size > 1000
    lo, hi = np.quantile(pix, [0.01, 0.99])
    fill = float(np.median(pix))

    patches = np.zeros((len(ix), 1, 80, 80), dtype=np.float32)
    mask = np.zeros((len(ix), 1, 80, 80), dtype=np.float32)
    for i in range(len(ix)):
        c, e, r, f, c0, r0 = bounds(i)
        if not (c < e and r < f):
            continue
        patch = image[r:f, c:e]
        vals = np.clip(
            (np.where(np.isfinite(patch), patch, fill) - lo) / max(hi - lo, 1e-6), 0, 1
        ).astype(np.float32)
        patches[i, 0, r - r0 : f - r0, c - c0 : e - c0] = vals
        mask[i, 0, r - r0 : f - r0, c - c0 : e - c0] = 1.0

    # same local contrast norm as Sm_7_4 mid_y spatial inputs
    m = patches.mean((2, 3), keepdims=True)
    sd = patches.std((2, 3), keepdims=True)
    patches = (patches - m) / np.maximum(sd, 1e-6)
    patches = patches / 2
    np.tanh(patches, out=patches)
    patches = (patches + 1) * 0.5
    patches[sd.ravel() < 1e-6] = 0

    fd = INPUT_ROOT / fv
    fd.mkdir(parents=True, exist_ok=True)
    np.save(fd / f"{fv}.npy", patches)
    np.savez_compressed(
        fd / "window80_meta.npz",
        mask=mask,
        canvas_origin_xy=origin,
        original_uc_index=ix,
        xy_COM=com.astype(np.float32),
        split_fit=sp["fit"],
        split_val=sp["val"],
        split_test=sp["test"],
    )

    for k, ids in sp.items():
        setattr(g, f"split_{k}", torch.from_numpy(ids))
    # keep graph edges; light-touch node feature placeholder unused by CNN/Graph emb path
    torch.save([g], fd / "graphs.pt")

    audit = {
        "fov": fv,
        "split_rule": {
            "axis": "canvas_origin_y_from_xy_COM_minus_40",
            "quantiles": [0.6, 0.8],
            "layout": "fit below / test mid / val above",
            "a": float(a),
            "b": float(b),
        },
        "counts": {k: int(len(v)) for k, v in sp.items()},
        "buffer": int(len(ix) - sum(map(len, sp.values()))),
        "min_chebyshev_origin_distance_px": gaps,
        "window80_cross_split_overlap_passed": True,
        "intensity_fit_only": [float(lo), float(hi), fill],
        "y_ranges_origin": {
            k: [int(origin[v, 1].min()), int(origin[v, 1].max())] for k, v in sp.items()
        },
        "image_shape_hw": [int(H), int(W)],
    }
    (fd / "audit.json").write_text(json.dumps(audit, indent=2))
    assert np.max(np.abs(np.linalg.norm(y_lab, axis=1) - g.y.numpy().ravel())) < 3e-6
    return g, sp, patches, mask, y_lab, audit
