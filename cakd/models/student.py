"""Single-stream student and the training-only projection head psi."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..features import STUDENT_INPUTS, DescriptorSelection, FeatureBank
from .gcn import StreamGCN


class Student(nn.Module):
    """One GCN branch with the block structure of an LFHAR stream followed by a
    standard softmax classifier ``z^ = W h^S + b``.

    ``input_type``: ``fdlf`` (default), ``jm`` (joint + motion) or ``fdlf_m``
    (FDLF + motion).
    """

    def __init__(self, num_classes: int, input_type: str = "fdlf",
                 selection: Optional[DescriptorSelection] = None, skeleton: str = "coco17",
                 channels: Sequence[int] = (64, 128, 256), strides: Sequence[int] = (1, 2, 2),
                 t_kernel: int = 9, dropout: float = 0.0, num_person: int = 1):
        super().__init__()
        if input_type not in STUDENT_INPUTS:
            raise ValueError(f"input_type must be one of {STUDENT_INPUTS}")
        self.input_type = input_type
        self.features = FeatureBank(selection, skeleton=skeleton)
        self.branch = StreamGCN(self.features.channels(input_type), self.features.graph(input_type),
                                num_classes, channels, strides, t_kernel, dropout, num_person)
        self.num_classes = num_classes
        self.embed_dim = channels[-1]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``x``: normalised keypoints ``(B, M, T, V, 3)`` or ``(B, T, V, 3)``.
        Returns logits ``z^`` and embedding ``h^S``."""
        if x.dim() == 4:
            x = x.unsqueeze(1)
        return self.branch(self.features(x, self.input_type))


class DeployWrapper(nn.Module):
    """Inference-only wrapper used for export: keypoints -> class probabilities."""

    def __init__(self, model: nn.Module, probs: bool = True):
        super().__init__()
        self.model, self.probs = model, probs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.model(x)
        z = z[0] if isinstance(z, tuple) else z.logits if hasattr(z, "logits") else z
        return torch.softmax(z, -1) if self.probs else z


class ProjectionHead(nn.Module):
    """``psi``: maps the student embedding to the teacher-embedding space.
    Used only during training and discarded afterwards."""

    def __init__(self, in_dim: int, out_dim: int, hidden: Optional[int] = None):
        super().__init__()
        hidden = hidden or max(in_dim, out_dim)
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden),
                                 nn.ReLU(inplace=True), nn.Linear(hidden, out_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)
