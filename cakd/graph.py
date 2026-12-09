"""Skeleton layouts and graph utilities.

Two layouts are supported:

* ``coco17`` - the 17 COCO keypoints produced by YOLOv8/YOLO26-Pose (HARUZ, CCTV).
* ``ntu25``  - the 25 Kinect v2 joints of NTU RGB+D (used for the teacher on the
  public benchmarks; for NTU->HARUZ transfer the NTU skeletons are mapped to
  ``coco17`` with :data:`NTU25_TO_COCO17`).

All indices are 0-based.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np

Edge = Tuple[int, int]


@dataclass(frozen=True)
class Skeleton:
    name: str
    num_joints: int
    bones: Tuple[Edge, ...]
    # joints whose hop distance defines the "centre" for the ST-GCN spatial
    # partition (identity / inward / outward)
    centre: Tuple[int, ...]
    # joints whose mean in the first valid frame is the coordinate origin
    # ("middle of the spine")
    origin: Tuple[int, ...]
    # two joint groups whose mid-points define the torso length used for scale
    torso: Tuple[Tuple[int, ...], Tuple[int, ...]]
    joint_names: Tuple[str, ...] = field(default=())

    @property
    def body_joints(self) -> Tuple[int, ...]:
        return tuple(range(self.num_joints))


COCO17 = Skeleton(
    name="coco17",
    num_joints=17,
    bones=(
        (0, 1), (0, 2), (1, 3), (2, 4),            # face
        (3, 5), (4, 6),                            # ears -> shoulders
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),   # arms
        (5, 11), (6, 12), (11, 12),                # torso
        (11, 13), (13, 15), (12, 14), (14, 16),    # legs
    ),
    centre=(5, 6, 11, 12),
    origin=(5, 6, 11, 12),
    torso=((5, 6), (11, 12)),
    joint_names=(
        "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
        "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
        "l_knee", "r_knee", "l_ankle", "r_ankle",
    ),
)

_NTU_BONES_1B = (
    (1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7),
    (9, 21), (10, 9), (11, 10), (12, 11), (13, 1), (14, 13), (15, 14),
    (16, 15), (17, 1), (18, 17), (19, 18), (20, 19), (22, 23), (23, 8),
    (24, 25), (25, 12),
)

NTU25 = Skeleton(
    name="ntu25",
    num_joints=25,
    bones=tuple((a - 1, b - 1) for a, b in _NTU_BONES_1B),
    centre=(20,),          # spine-shoulder
    origin=(1,),           # middle of the spine
    torso=((20,), (0,)),   # spine-shoulder -> spine-base
    joint_names=(
        "spine_base", "spine_mid", "neck", "head", "l_shoulder", "l_elbow",
        "l_wrist", "l_hand", "r_shoulder", "r_elbow", "r_wrist", "r_hand",
        "l_hip", "l_knee", "l_ankle", "l_foot", "r_hip", "r_knee", "r_ankle",
        "r_foot", "spine_shoulder", "l_hand_tip", "l_thumb", "r_hand_tip",
        "r_thumb",
    ),
)

SKELETONS: Dict[str, Skeleton] = {"coco17": COCO17, "ntu25": NTU25}

# NTU (Kinect) joint -> COCO keypoint for NTU->HARUZ transfer: 13 shared joints
# (shoulders, elbows, wrists, hips, knees, ankles, head->nose). Eyes and ears
# have no Kinect counterpart and are zero-filled with confidence 0.
NTU25_TO_COCO17: Dict[int, int] = {
    3: 0,                    # head -> nose
    4: 5, 8: 6,              # shoulders
    5: 7, 9: 8,              # elbows
    6: 9, 10: 10,            # wrists
    12: 11, 16: 12,          # hips
    13: 13, 17: 14,          # knees
    14: 15, 18: 16,          # ankles
}


def get_skeleton(name: str) -> Skeleton:
    try:
        return SKELETONS[name]
    except KeyError as e:
        raise ValueError(f"unknown skeleton {name!r}; choose from {list(SKELETONS)}") from e


# --------------------------------------------------------------------------
# generic graph helpers
# --------------------------------------------------------------------------
def adjacency(num_nodes: int, edges: Sequence[Edge]) -> np.ndarray:
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    return A


def hop_distance(num_nodes: int, edges: Sequence[Edge], sources: Sequence[int]) -> np.ndarray:
    """Multi-source BFS hop distance (inf for unreachable nodes)."""
    nbr: List[List[int]] = [[] for _ in range(num_nodes)]
    for i, j in edges:
        nbr[i].append(j)
        nbr[j].append(i)
    dist = np.full(num_nodes, np.inf)
    q = deque()
    for s in sources:
        dist[s] = 0
        q.append(s)
    while q:
        u = q.popleft()
        for v in nbr[u]:
            if dist[v] == np.inf:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def normalize_relations(A: np.ndarray) -> np.ndarray:
    """Symmetric normalisation of a stack of relation matrices ``(R, N, N)``.

    The degree is taken from the union of all relations (ST-GCN convention), so
    the relations are comparable in scale.
    """
    deg = A.sum(axis=(0, 1))
    inv = np.where(deg > 0, deg ** -0.5, 0.0)
    return (inv[None, :, None] * A * inv[None, None, :]).astype(np.float32)


def spatial_partition(skel: Skeleton) -> np.ndarray:
    """ST-GCN spatial partition: identity(+same-hop), inward, outward. ``(3, V, V)``."""
    V = skel.num_joints
    d = hop_distance(V, skel.bones, skel.centre)
    A = np.zeros((3, V, V), dtype=np.float32)
    for i in range(V):
        A[0, i, i] = 1.0
    for i, j in skel.bones:
        for a, b in ((i, j), (j, i)):           # message b -> a
            if d[b] == d[a]:
                A[0, a, b] = 1.0
            elif d[b] < d[a]:
                A[1, a, b] = 1.0                # inward (towards centre)
            else:
                A[2, a, b] = 1.0                # outward
    return normalize_relations(A)


def two_relations(num_nodes: int, edges: Sequence[Edge]) -> np.ndarray:
    """Identity + neighbour relations ``(2, N, N)``."""
    A = np.stack([np.eye(num_nodes, dtype=np.float32), adjacency(num_nodes, edges)])
    return normalize_relations(A)


def row_normalized_adjacency(skel: Skeleton) -> np.ndarray:
    """``A' = D^{-1}(A + I)`` used by the graph latent feature (GLF)."""
    A = adjacency(skel.num_joints, skel.bones) + np.eye(skel.num_joints, dtype=np.float32)
    return (A / A.sum(1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------
# descriptor candidates (JDLF pairs, LALF angle triplets)
# --------------------------------------------------------------------------
def pair_candidates(skel: Skeleton) -> List[Edge]:
    """All joint pairs that are *not* connected by a bone."""
    bones = {tuple(sorted(b)) for b in skel.bones}
    return [p for p in combinations(range(skel.num_joints), 2) if p not in bones]


def angle_candidates(skel: Skeleton) -> List[Tuple[int, int, int]]:
    """Triplets ``(a, b, c)`` of two adjacent bones ``a-b`` and ``b-c`` (vertex ``b``)."""
    nbr: Dict[int, List[int]] = {i: [] for i in range(skel.num_joints)}
    for i, j in skel.bones:
        nbr[i].append(j)
        nbr[j].append(i)
    out = []
    for b in range(skel.num_joints):
        for a, c in combinations(sorted(nbr[b]), 2):
            out.append((a, b, c))
    return out


def default_pairs(skel: Skeleton, P: int) -> List[Edge]:
    """Data-free fallback for the JDLF pairs: the ``P`` non-bone pairs that are
    farthest apart in the skeleton graph (ties broken by index). Use
    ``scripts/select_descriptors.py`` to rank by temporal variation instead."""
    cands = pair_candidates(skel)
    hop = {}
    for u in range(skel.num_joints):
        hop[u] = hop_distance(skel.num_joints, skel.bones, [u])
    cands.sort(key=lambda p: (-hop[p[0]][p[1]], p))
    return cands[:P]


# hand-picked limb angles for COCO-17: elbows, knees, shoulders, hips, head tilt
_COCO17_ANGLES = [
    (5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16),
    (7, 5, 11), (8, 6, 12), (6, 5, 7), (5, 6, 8),
    (5, 11, 13), (6, 12, 14), (12, 11, 13), (11, 12, 14),
    (3, 5, 7), (4, 6, 8),
]


def default_angles(skel: Skeleton, U: int) -> List[Tuple[int, int, int]]:
    """Data-free fallback for the LALF triplets (limb angles first). Use
    ``scripts/select_descriptors.py`` to rank by temporal variation instead."""
    cands = angle_candidates(skel)
    if skel.name == "coco17":
        pref = [t for t in _COCO17_ANGLES if t in cands]
        cands = pref + [t for t in cands if t not in pref]
    return cands[:U]
