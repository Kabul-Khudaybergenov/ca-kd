"""Five-stream LFHAR teacher with class-wise ensemble fusion.

Each stream ``s`` (GLF, JDLF, ADLF, LALF, FDLF) has its own GCN branch that
produces logits ``z_s`` and an embedding ``h_s``. A one-dimensional convolution
across the stream axis learns one weight ``w_{s,c}`` for every stream-class
pair, so the fused score of class ``c`` is ``sum_s w_{s,c} z_{s,c} (+ b_c)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from ..features import TEACHER_STREAMS, DescriptorSelection, FeatureBank
from .gcn import StreamGCN


@dataclass
class TeacherOutput:
    logits: torch.Tensor          # fused logits            (B, C)
    stream_logits: torch.Tensor   # z_s                     (B, S, C)
    embedding: torch.Tensor       # fused embedding h^T     (B, D)
    stream_embeddings: torch.Tensor  # h_s                  (B, S, D)


class ClassWiseFusion(nn.Module):
    """Class-wise ensemble: depth-wise ``Conv1d`` over the stream axis.

    ``weight[c, 0, s] = w_{s,c}``; initialised to ``1/S`` (plain averaging).
    """

    def __init__(self, num_streams: int, num_classes: int, bias: bool = True):
        super().__init__()
        self.S, self.C = num_streams, num_classes
        self.conv = nn.Conv1d(num_classes, num_classes, kernel_size=num_streams,
                              groups=num_classes, bias=bias)
        nn.init.constant_(self.conv.weight, 1.0 / num_streams)
        if bias:
            nn.init.zeros_(self.conv.bias)

    @property
    def w(self) -> torch.Tensor:
        """Fusion weights ``w_{s,c}`` as an ``(S, C)`` tensor."""
        return self.conv.weight[:, 0, :].t()

    def alpha(self) -> torch.Tensor:
        """Eq. (1): ``alpha_{s,c} = softmax_s(w_{s,c})``, ``(S, C)``."""
        return torch.softmax(self.w, dim=0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:      # z: (B, S, C)
        return self.conv(z.transpose(1, 2)).squeeze(-1)       # (B, C)


class LFHARTeacher(nn.Module):
    def __init__(self, num_classes: int, selection: Optional[DescriptorSelection] = None,
                 skeleton: str = "coco17", streams: Sequence[str] = TEACHER_STREAMS,
                 channels: Sequence[int] = (64, 128, 256), strides: Sequence[int] = (1, 2, 2),
                 t_kernel: int = 9, dropout: float = 0.0, num_person: int = 1):
        super().__init__()
        self.streams = tuple(streams)
        self.features = FeatureBank(selection, skeleton=skeleton)
        self.branches = nn.ModuleDict({
            s: StreamGCN(self.features.channels(s), self.features.graph(s), num_classes,
                         channels, strides, t_kernel, dropout, num_person)
            for s in self.streams
        })
        self.fusion = ClassWiseFusion(len(self.streams), num_classes)
        self.num_classes = num_classes
        self.embed_dim = channels[-1]

    def alpha(self) -> torch.Tensor:
        return self.fusion.alpha()

    def fusion_weights(self) -> torch.Tensor:
        return self.fusion.w

    def forward(self, x: torch.Tensor) -> TeacherOutput:
        """``x``: normalised keypoints ``(B, M, T, V, 3)`` or ``(B, T, V, 3)``."""
        if x.dim() == 4:
            x = x.unsqueeze(1)
        zs, hs = [], []
        for s in self.streams:
            z, h = self.branches[s](self.features(x, s))
            zs.append(z)
            hs.append(h)
        z = torch.stack(zs, 1)                                    # B,S,C
        h = torch.stack(hs, 1)                                    # B,S,D
        # fused embedding h^T: streams weighted by their class-averaged trust
        a = self.alpha().mean(1)                                  # S
        hT = (a.view(1, -1, 1) * h).sum(1)
        return TeacherOutput(self.fusion(z), z, hT, h)

    def stream_state_dicts(self) -> Dict[str, dict]:
        return {s: b.state_dict() for s, b in self.branches.items()}
