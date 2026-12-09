"""Latent-feature descriptors of LFHAR (GLF, JDLF, ADLF, LALF, FDLF) and the
alternative student inputs (joint+motion, FDLF+motion).

Definitions follow Section 3.1 of the HILF-GT paper (Information 2026, 17(8), 729):

* GLF   ``Y_t = A' P_t`` with the row-normalised adjacency ``A' = D^-1 (A + I)``.
* JDLF  ``d_i(t) = ||p_u(t) - p_v(t)|| / rho_t`` for ``P`` selected non-bone pairs,
        ``rho_t`` = sum of limb (bone) lengths in frame ``t``.
* ADLF  ``D_i(t) = ||p_i(t) - p_i(t+1)||`` (frame-to-frame joint displacement).
* LALF  limb angle at vertex ``b`` of adjacent bones ``a-b``/``b-c`` from the law of
        cosines, encoded as ``[sin, cos]``, for ``U`` selected triplets.
* FDLF  ``Stack(JDLF, ADLF, LALF)`` - concatenated along the node axis.

Everything is computed in PyTorch on batched tensors so that the feature
extraction is part of the exported ONNX graph (the deployed model consumes
normalised keypoints directly).

Tensor conventions
------------------
input  ``x``: ``(B, M, T, V, 3)`` - (x, y, confidence) per joint, ``M`` persons.
output       ``(B, M, C, T, N)`` - ``C`` channels on ``N`` graph nodes.
A joint with confidence 0 is treated as missing; every quantity that uses it is 0.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .graph import (
    Skeleton,
    angle_candidates,
    default_angles,
    default_pairs,
    get_skeleton,
    pair_candidates,
    row_normalized_adjacency,
    spatial_partition,
    two_relations,
)

EPS = 1e-6
TEACHER_STREAMS = ("glf", "jdlf", "adlf", "lalf", "fdlf")
STUDENT_INPUTS = ("fdlf", "jm", "fdlf_m")
ALL_STREAMS = TEACHER_STREAMS + ("jm", "fdlf_m")


# --------------------------------------------------------------------------
# normalisation (numpy; applied in the data loader and in the live pipeline)
# --------------------------------------------------------------------------
def normalize_skeleton(seq: np.ndarray, skel: Skeleton, scale: bool = True) -> np.ndarray:
    """Translate (and optionally scale) a sequence.

    The origin is the "middle of the spine" (``skel.origin``) in the first frame
    in which those joints are detected. For 2D CCTV keypoints in pixels the
    sequence is additionally divided by the median torso length so that the
    features are independent of the person's distance from the camera.

    ``seq``: ``(T, V, 3)`` or ``(M, T, V, 3)``; returns a new float32 array.
    """
    seq = np.array(seq, dtype=np.float32, copy=True)
    if seq.ndim == 3:
        return _normalize_one(seq, skel, scale)
    for m in range(seq.shape[0]):
        seq[m] = _normalize_one(seq[m], skel, scale)
    return seq


def _normalize_one(s: np.ndarray, skel: Skeleton, scale: bool) -> np.ndarray:
    xy, conf = s[..., :2], s[..., 2]
    valid = conf > 0
    org = list(skel.origin)
    ok = valid[:, org].all(1)
    if not ok.any():                      # empty person slot or origin never seen
        ok_any = valid.any(1)
        if not ok_any.any():
            return np.zeros_like(s)
        t0 = int(np.argmax(ok_any))
        origin = xy[t0][valid[t0]].mean(0)
    else:
        t0 = int(np.argmax(ok))
        origin = xy[t0, org].mean(0)
    out = s.copy()
    out[..., :2] = (xy - origin) * valid[..., None]
    if scale:
        g1, g2 = (list(g) for g in skel.torso)
        both = valid[:, g1].all(1) & valid[:, g2].all(1)
        if both.any():
            torso = np.linalg.norm(xy[both][:, g1].mean(1) - xy[both][:, g2].mean(1), axis=-1)
            L = float(np.median(torso))
        else:                              # fall back to the bounding-box diagonal
            pts = xy[valid]
            L = float(np.linalg.norm(pts.max(0) - pts.min(0))) / 3.0
        if L > EPS:
            out[..., :2] /= L
    return out


# --------------------------------------------------------------------------
# descriptor selection
# --------------------------------------------------------------------------
@dataclass
class DescriptorSelection:
    skeleton: str
    pairs: List[Tuple[int, int]]
    angles: List[Tuple[int, int, int]]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(
            {"skeleton": self.skeleton, "pairs": self.pairs, "angles": self.angles}, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "DescriptorSelection":
        d = json.loads(Path(path).read_text())
        return cls(d["skeleton"], [tuple(p) for p in d["pairs"]], [tuple(a) for a in d["angles"]])

    @classmethod
    def default(cls, skeleton: str, P: int = 32, U: int = 14) -> "DescriptorSelection":
        sk = get_skeleton(skeleton)
        return cls(skeleton, default_pairs(sk, P), default_angles(sk, U))


@torch.no_grad()
def select_descriptors(sequences: Iterable[np.ndarray], skeleton: str = "coco17",
                       P: int = 32, U: int = 14) -> Tuple[DescriptorSelection, Dict[str, np.ndarray]]:
    """Rank JDLF pairs and LALF triplets by their variation score on the training
    split: the mean absolute frame-to-frame change of the normalised distance /
    angle. Selected once per dataset.

    ``sequences`` yields normalised ``(T, V, 3)`` arrays.
    """
    sk = get_skeleton(skeleton)
    pc, ac = pair_candidates(sk), angle_candidates(sk)
    bank = FeatureBank(DescriptorSelection(skeleton, pc, ac))
    s_pair = torch.zeros(len(pc), dtype=torch.float64)
    n_pair = torch.zeros(len(pc), dtype=torch.float64)
    s_ang = torch.zeros(len(ac), dtype=torch.float64)
    n_ang = torch.zeros(len(ac), dtype=torch.float64)
    for seq in sequences:
        x = torch.as_tensor(seq, dtype=torch.float32)[None, None]   # 1,1,T,V,3
        m = (x[..., 2] > 0).float()
        d = bank.jdlf(x)[0, 0, 0]                                  # T,P
        mp = m[0, 0][:, bank.pair_idx[:, 0]] * m[0, 0][:, bank.pair_idx[:, 1]]
        w = mp[1:] * mp[:-1]
        s_pair += ((d[1:] - d[:-1]).abs() * w).sum(0).double()
        n_pair += w.sum(0).double()
        sc = bank.lalf(x)[0, 0]                                    # 2,T,U
        th = torch.atan2(sc[0], sc[1])
        ma = (m[0, 0][:, bank.angle_idx[:, 0]] * m[0, 0][:, bank.angle_idx[:, 1]]
              * m[0, 0][:, bank.angle_idx[:, 2]])
        w = ma[1:] * ma[:-1]
        s_ang += ((th[1:] - th[:-1]).abs() * w).sum(0).double()
        n_ang += w.sum(0).double()
    v_pair = (s_pair / n_pair.clamp_min(1)).numpy()
    v_ang = (s_ang / n_ang.clamp_min(1)).numpy()
    top_p = np.argsort(-v_pair, kind="stable")[:P]
    top_a = np.argsort(-v_ang, kind="stable")[:U]
    sel = DescriptorSelection(skeleton, [tuple(map(int, pc[i])) for i in sorted(top_p)],
                              [tuple(map(int, ac[i])) for i in sorted(top_a)])
    return sel, {"pair_scores": v_pair, "angle_scores": v_ang}


# --------------------------------------------------------------------------
# feature bank
# --------------------------------------------------------------------------
class FeatureBank(nn.Module):
    """Computes every latent-feature stream from normalised keypoints and holds
    the relation graph of each stream."""

    def __init__(self, selection: Optional[DescriptorSelection] = None, skeleton: str = "coco17",
                 P: int = 32, U: int = 14):
        super().__init__()
        if selection is None:
            selection = DescriptorSelection.default(skeleton, P, U)
        self.selection = selection
        self.skel = sk = get_skeleton(selection.skeleton)
        self.V = sk.num_joints
        self.P = len(selection.pairs)
        self.U = len(selection.angles)
        self.register_buffer("A_glf", torch.from_numpy(row_normalized_adjacency(sk)), persistent=False)
        self.register_buffer("pair_idx", torch.tensor(selection.pairs, dtype=torch.long).view(-1, 2),
                             persistent=False)
        self.register_buffer("angle_idx", torch.tensor(selection.angles, dtype=torch.long).view(-1, 3),
                             persistent=False)
        self.register_buffer("bone_idx", torch.tensor(sk.bones, dtype=torch.long), persistent=False)
        self._graphs: Dict[str, np.ndarray] = {}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _split(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return x[..., :2], (x[..., 2] > 0).to(x.dtype)

    @staticmethod
    def _dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(((a - b) ** 2).sum(-1) + EPS * EPS)

    def _limb_sum(self, p: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        a, b = self.bone_idx[:, 0], self.bone_idx[:, 1]
        L = self._dist(p[..., a, :], p[..., b, :]) * m[..., a] * m[..., b]
        return L.sum(-1).clamp_min(EPS)                              # B,M,T

    def _motion(self, p: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        d = (p[:, :, 1:] - p[:, :, :-1]) * (m[:, :, 1:] * m[:, :, :-1]).unsqueeze(-1)
        return torch.cat([d, torch.zeros_like(d[:, :, :1])], dim=2)  # B,M,T,V,2

    # ---------------------------------------------------------------- streams
    def glf(self, x: torch.Tensor) -> torch.Tensor:
        """Graph latent feature, ``(B,M,3,T,V)``."""
        y = torch.matmul(self.A_glf, x)                              # B,M,T,V,3
        return y.permute(0, 1, 4, 2, 3).contiguous()

    def jdlf(self, x: torch.Tensor) -> torch.Tensor:
        """Joint-distance latent feature, ``(B,M,1,T,P)``."""
        p, m = self._split(x)
        u, v = self.pair_idx[:, 0], self.pair_idx[:, 1]
        d = self._dist(p[..., u, :], p[..., v, :]) * m[..., u] * m[..., v]
        d = d / self._limb_sum(p, m).unsqueeze(-1)
        return d.unsqueeze(2)

    def adlf(self, x: torch.Tensor) -> torch.Tensor:
        """Adjacent(-frame) joint-distance latent feature, ``(B,M,1,T,V)``;
        the last frame is zero-padded."""
        p, m = self._split(x)
        d = self._dist(p[:, :, 1:], p[:, :, :-1]) * (m[:, :, 1:] * m[:, :, :-1])   # B,M,T-1,V
        return torch.cat([d, torch.zeros_like(d[:, :, :1])], dim=2).unsqueeze(2)

    def lalf(self, x: torch.Tensor) -> torch.Tensor:
        """Limb-angle latent feature ``[sin, cos]``, ``(B,M,2,T,U)``."""
        p, m = self._split(x)
        a, b, c = self.angle_idx[:, 0], self.angle_idx[:, 1], self.angle_idx[:, 2]
        pa, pb, pc = p[..., a, :], p[..., b, :], p[..., c, :]
        lab, lbc, lac = self._dist(pa, pb), self._dist(pb, pc), self._dist(pa, pc)
        cos = (lab ** 2 + lbc ** 2 - lac ** 2) / (2.0 * lab * lbc + EPS)   # law of cosines
        cos = cos.clamp(-1.0, 1.0)
        sin = torch.sqrt((1.0 - cos ** 2).clamp_min(1e-8))              # angle in [0, pi]
        mask = m[..., a] * m[..., b] * m[..., c]
        return torch.stack([sin * mask, cos * mask], dim=2)

    @staticmethod
    def _pad_c(f: torch.Tensor, C: int) -> torch.Tensor:
        if f.shape[2] == C:
            return f
        z = torch.zeros_like(f[:, :, :1]).expand(-1, -1, C - f.shape[2], -1, -1)
        return torch.cat([f, z], dim=2)

    def fdlf(self, x: torch.Tensor) -> torch.Tensor:
        """Fused-distance latent feature ``Stack(JDLF, ADLF, LALF)``, ``(B,M,2,T,P+V+U)``."""
        return torch.cat([self._pad_c(self.jdlf(x), 2), self._pad_c(self.adlf(x), 2), self.lalf(x)], dim=-1)

    def jm(self, x: torch.Tensor) -> torch.Tensor:
        """Joint + motion input ``[x, y, c, dx, dy]``, ``(B,M,5,T,V)``."""
        p, m = self._split(x)
        f = torch.cat([x, self._motion(p, m)], dim=-1)               # B,M,T,V,5
        return f.permute(0, 1, 4, 2, 3).contiguous()

    def fdlf_m(self, x: torch.Tensor) -> torch.Tensor:
        """FDLF plus joint-motion nodes ``[dx, dy]``, ``(B,M,2,T,P+V+U+V)``."""
        p, m = self._split(x)
        mot = self._motion(p, m).permute(0, 1, 4, 2, 3)              # B,M,2,T,V
        return torch.cat([self.fdlf(x), mot], dim=-1)

    def forward(self, x: torch.Tensor, stream: str) -> torch.Tensor:
        if x.dim() == 4:
            x = x.unsqueeze(1)
        return getattr(self, stream)(x)

    # ----------------------------------------------------------------- graphs
    def channels(self, stream: str) -> int:
        return {"glf": 3, "jdlf": 1, "adlf": 1, "lalf": 2, "fdlf": 2, "jm": 5, "fdlf_m": 2}[stream]

    def num_nodes(self, stream: str) -> int:
        V, P, U = self.V, self.P, self.U
        return {"glf": V, "jdlf": P, "adlf": V, "lalf": U, "fdlf": P + V + U, "jm": V,
                "fdlf_m": P + 2 * V + U}[stream]

    def _pair_edges(self) -> List[Tuple[int, int]]:
        pairs = self.selection.pairs
        return [(i, j) for i, j in combinations(range(len(pairs)), 2) if set(pairs[i]) & set(pairs[j])]

    def _angle_edges(self) -> List[Tuple[int, int]]:
        bones = [{frozenset((a, b)), frozenset((b, c))} for a, b, c in self.selection.angles]
        return [(i, j) for i, j in combinations(range(len(bones)), 2) if bones[i] & bones[j]]

    def _fdlf_edges(self) -> List[Tuple[int, int]]:
        P, V = self.P, self.V
        e = list(self._pair_edges())                                       # pair  <-> pair
        e += [(P + i, P + j) for i, j in self.skel.bones]                  # joint <-> joint
        e += [(P + V + i, P + V + j) for i, j in self._angle_edges()]      # angle <-> angle
        e += [(k, P + j) for k, pr in enumerate(self.selection.pairs) for j in pr]   # pair  <-> its joints
        e += [(P + V + k, P + t[1]) for k, t in enumerate(self.selection.angles)]    # angle <-> its vertex
        return e

    def graph(self, stream: str) -> np.ndarray:
        """Normalised relation stack ``(R, N, N)`` of a stream (Eq. 10 of HILF-GT):
        3 relations (identity, inward, outward) for GLF and joint+motion; 2
        (identity, neighbour) for the descriptor streams."""
        if stream in self._graphs:
            return self._graphs[stream]
        if stream in ("glf", "jm"):
            A = spatial_partition(self.skel)
        elif stream == "jdlf":
            A = two_relations(self.P, self._pair_edges())
        elif stream == "adlf":
            A = two_relations(self.V, self.skel.bones)
        elif stream == "lalf":
            A = two_relations(self.U, self._angle_edges())
        elif stream == "fdlf":
            A = two_relations(self.P + self.V + self.U, self._fdlf_edges())
        elif stream == "fdlf_m":
            P, V, U = self.P, self.V, self.U
            off = P + V + U
            e = self._fdlf_edges()
            e += [(off + i, off + j) for i, j in self.skel.bones]           # motion <-> motion
            e += [(off + v, P + v) for v in range(V)]                       # motion <-> ADLF node
            A = two_relations(off + V, e)
        else:
            raise ValueError(f"unknown stream {stream!r}")
        self._graphs[stream] = A
        return A
