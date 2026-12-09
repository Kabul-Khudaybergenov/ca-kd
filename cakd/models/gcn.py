"""Spatio-temporal GCN branch of one LFHAR stream (pure PyTorch, no DGL).

Eq. (10) of HILF-GT:  H^(0) = phi_s(X_s),
                      H^(l+1) = sigma( sum_{r in R_s} A~_s^(r) H^(l) W^(l,r) ),
followed in every block by a temporal convolution, batch normalisation, a
residual connection and ReLU. Default: L = 3 blocks with 64, 128, 256 channels.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


class GraphConv(nn.Module):
    """Multi-relation graph convolution ``sum_r A_r H W_r``.

    ``A``: ``(R, N, N)`` normalised relation stack. A learnable edge-importance
    mask (initialised to 1, restricted to the existing edges) refines it.
    Implemented with ``matmul`` (no einsum) so that it exports cleanly to ONNX
    and TensorRT.
    """

    def __init__(self, cin: int, cout: int, A: np.ndarray, learn_edges: bool = True):
        super().__init__()
        A = torch.as_tensor(A, dtype=torch.float32)
        self.R, self.N = A.shape[0], A.shape[1]
        self.cout = cout
        self.register_buffer("A", A)
        self.edge_importance = nn.Parameter(torch.ones_like(A)) if learn_edges else None
        self.conv = nn.Conv2d(cin, cout * self.R, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # x: (B, C, T, N)
        B, _, T, N = x.shape
        A = self.A if self.edge_importance is None else self.A * self.edge_importance
        y = self.conv(x).view(B, self.R, self.cout * T, N)         # B,R,C'T,N
        y = torch.matmul(y, A.transpose(1, 2))                     # sum_n y[n] A[m, n]
        return y.sum(1).view(B, self.cout, T, N)


class STBlock(nn.Module):
    def __init__(self, cin: int, cout: int, A: np.ndarray, stride: int = 1,
                 t_kernel: int = 9, dropout: float = 0.0, residual: bool = True):
        super().__init__()
        self.gcn = GraphConv(cin, cout, A)
        self.bn1 = nn.BatchNorm2d(cout)
        pad = (t_kernel - 1) // 2
        self.tcn = nn.Sequential(
            nn.Conv2d(cout, cout, (t_kernel, 1), (stride, 1), (pad, 0)),
            nn.BatchNorm2d(cout),
            nn.Dropout(dropout, inplace=False),
        )
        if not residual:
            self.res = None
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.tcn(self.relu(self.bn1(self.gcn(x))))
        if self.res is not None:
            y = y + self.res(x)
        return self.relu(y)


class StreamGCN(nn.Module):
    """One latent-feature stream: data BN -> projection phi_s -> L ST-GCN blocks
    -> global average pooling (time, nodes, persons) -> embedding ``h`` ->
    linear softmax classifier ``z = W h + b``.

    Input  ``(B, M, C, T, N)``; output ``(z, h)`` with ``z: (B, num_classes)``
    and ``h: (B, channels[-1])``.
    """

    def __init__(self, in_channels: int, A: np.ndarray, num_classes: int,
                 channels: Sequence[int] = (64, 128, 256), strides: Sequence[int] = (1, 2, 2),
                 t_kernel: int = 9, dropout: float = 0.0, num_person: int = 1):
        super().__init__()
        N = A.shape[-1]
        self.num_person = num_person
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * N)
        self.phi = nn.Sequential(nn.Conv2d(in_channels, channels[0], 1), nn.BatchNorm2d(channels[0]),
                                 nn.ReLU(inplace=True))
        blocks, cin = [], channels[0]
        for i, (c, s) in enumerate(zip(channels, strides)):
            blocks.append(STBlock(cin, c, A, stride=s, t_kernel=t_kernel, dropout=dropout,
                                  residual=True))
            cin = c
        self.blocks = nn.ModuleList(blocks)
        self.embed_dim = channels[-1]
        self.fc = nn.Linear(self.embed_dim, num_classes)

    def embed(self, f: torch.Tensor) -> torch.Tensor:
        B, M, C, T, N = f.shape
        f = f.permute(0, 1, 4, 2, 3).reshape(B, M * N * C, T)        # BN over (person, node, channel)
        f = self.data_bn(f)
        f = f.view(B, M, N, C, T).permute(0, 1, 3, 4, 2).reshape(B * M, C, T, N)
        h = self.phi(f)
        for blk in self.blocks:
            h = blk(h)
        h = h.mean(dim=(2, 3)).view(B, M, -1).mean(1)               # B, D
        return h

    def forward(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(f)
        return self.fc(h), h
