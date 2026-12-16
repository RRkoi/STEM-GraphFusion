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
class _ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(x + h, inplace=True)

class _StrongTower(nn.Module):
    def __init__(self, emb_dim: int, in_ch: int = 1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.block1 = _ResBlock(64)
        self.down = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.block2 = _ResBlock(128)
        self.block3 = _ResBlock(128)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(128, emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.block1(h)
        h = self.down(h)
        h = self.block2(h)
        h = self.block3(h)
        h = self.pool(h).flatten(1)
        return self.proj(h)

class StrongSingleScalePatchCNN(nn.Module):
    """Single-resolution residual CNN for unit-cell-scale HAADF crops."""

    def __init__(self, emb_dim: int = 128, in_ch: int = 1, feat_dim: int = 0):
        super().__init__()
        self.tower = _StrongTower(emb_dim, in_ch=in_ch)
        self.feat_dim = int(feat_dim)
        head_in = emb_dim + self.feat_dim
        self.feat_mlp = None
        if self.feat_dim > 0:
            self.feat_mlp = nn.Sequential(
                nn.Linear(self.feat_dim, emb_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
            )
            head_in = emb_dim + emb_dim // 2
        self.head = nn.Sequential(
            nn.Linear(head_in, emb_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(emb_dim // 2, 1),
        )
        self.emb_dim = emb_dim

    def encode(self, x, feats=None):
        h = self.tower(x)
        if self.feat_mlp is not None:
            if feats is None:
                raise ValueError("feats required when feat_dim > 0")
            h = torch.cat([h, self.feat_mlp(feats)], dim=-1)
        return h

    def forward(self, x, feats=None):
        return self.head(self.encode(x, feats=feats)).view(-1)

OldCNN=StrongSingleScalePatchCNN
class SingleCellCNN(OldCNN):
    def __init__(self,emb_dim=128,in_ch=2,feat_dim=0):super().__init__(emb_dim,in_ch=2,feat_dim=feat_dim)
def masked_mean(h,mask):
    weights=F.adaptive_avg_pool2d(mask,h.shape[-2:])
    denom=weights.sum((-2,-1))
    if bool((denom<=0).any()):raise ValueError('empty single-cell mask')
    return (h*weights).sum((-2,-1))/denom

class MaskedPoolCNN(SingleCellCNN):
    def encode(self,x,feats=None):
        mask=x[:,1:2];t=self.tower
        h=t.stem(x);h=t.block1(h);h=t.down(h);h=t.block2(h);h=t.block3(h)
        h=t.proj(masked_mean(h,mask))
        if self.feat_mlp is not None:
            if feats is None:raise ValueError('shape features required')
            h=torch.cat([h,self.feat_mlp(feats)],dim=-1)
        return h

parent=SimpleNamespace(v=SimpleNamespace(MaskedPoolCNN=MaskedPoolCNN))
class CNN(parent.v.MaskedPoolCNN):
 def __init__(self):
  super().__init__(emb_dim=128,feat_dim=9);self.head[-1]=nn.Linear(64,2)
 def forward(self,x,s):return self.head(self.encode(x,s))

class Cells(Dataset):
 def __init__(self,x,s,y,ids):self.x,self.s,self.y,self.ids=x,s,y,ids
 def __len__(self):return len(self.ids)
 def __getitem__(self,k):
  i=self.ids[k];return torch.from_numpy(self.x[i]),torch.from_numpy(self.s[i]),torch.from_numpy(self.y[i])
class GraphNLayer(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        assert n_layers in (1, 2)
        self.encoder = nn.Linear(192, 128)
        self.convs = nn.ModuleList(
            [
                TransformerConv(128, 32, heads=4, edge_dim=7, dropout=0.1, beta=True)
                for _ in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(128) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 2)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, e, a, base):
        h = F.relu(self.encoder(x))
        for conv, norm in zip(self.convs, self.norms):
            h = h + F.dropout(F.relu(norm(conv(h, e, a))), 0.1, self.training)
        return base + self.head(h)
class Graph2(nn.Module):
    def __init__(self, edge_dim: int):
        super().__init__()
        self.edge_dim = edge_dim
        self.encoder = nn.Linear(192, 128)
        self.convs = nn.ModuleList(
            [
                TransformerConv(128, 32, heads=4, edge_dim=edge_dim, dropout=0.1, beta=True)
                for _ in range(2)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(128) for _ in range(2)])
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 2)
        )

    def forward(self, x, e, a, base):
        h = F.relu(self.encoder(x))
        for conv, norm in zip(self.convs, self.norms):
            h = h + F.dropout(F.relu(norm(conv(h, e, a))), 0.1, self.training)
        return base + self.head(h)
