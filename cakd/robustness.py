"""Test-time corruptions of Section 6.4 (applied to pixel-space keypoints
``(T, M, V, 3)`` before normalisation).

* ``noise:<s>``     Gaussian keypoint noise, sigma = s x bounding-box diagonal
                    (s in {0.02, 0.05});
* ``occlusion:<r>`` a fraction r of the joints (0.2 / 0.3) is removed for the whole
                    sequence: coordinates and confidence set to 0;
* ``drop:<r>``      a fraction r of the frames (0.3 / 0.5) is dropped; a dropped
                    frame repeats the last received frame, as in the live buffer.

Several corruptions can be chained with ``+``, e.g. ``noise:0.02+drop:0.3``.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

Corruption = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def keypoint_noise(x: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    x = x.copy()
    valid = x[..., 2] > 0                                              # T,M,V
    big = 1e9
    lo = np.where(valid[..., None], x[..., :2], big).min(-2)            # T,M,2
    hi = np.where(valid[..., None], x[..., :2], -big).max(-2)
    diag = np.linalg.norm(hi - lo, axis=-1)
    diag = np.where(valid.any(-1), diag, 0.0)                          # T,M
    noise = rng.normal(0.0, 1.0, x[..., :2].shape) * (sigma * diag)[..., None, None]
    x[..., :2] += (noise * valid[..., None]).astype(np.float32)
    return x


def joint_occlusion(x: np.ndarray, rng: np.random.Generator, ratio: float) -> np.ndarray:
    x = x.copy()
    V = x.shape[-2]
    k = int(round(ratio * V))
    if k > 0:
        j = rng.choice(V, k, replace=False)
        x[..., j, :] = 0.0
    return x


def frame_drop(x: np.ndarray, rng: np.random.Generator, ratio: float) -> np.ndarray:
    T = x.shape[0]
    k = int(round(ratio * (T - 1)))
    if k <= 0:
        return x.copy()
    drop = np.zeros(T, bool)
    drop[1 + rng.choice(T - 1, k, replace=False)] = True              # frame 0 is always kept
    src = np.arange(T)
    src[drop] = 0
    src = np.maximum.accumulate(src)                                   # index of last kept frame
    return x[src].copy()


_OPS = {"noise": keypoint_noise, "occlusion": joint_occlusion, "drop": frame_drop}


def parse_corruption(spec: Optional[str]) -> Optional[Corruption]:
    """``"noise:0.02"``, ``"occlusion:0.3"``, ``"drop:0.5"``, chained with ``+``;
    ``None``/``"clean"`` -> no corruption."""
    if not spec or spec == "clean":
        return None
    ops = []
    for part in spec.split("+"):
        name, val = part.split(":")
        if name not in _OPS:
            raise ValueError(f"unknown corruption {name!r}; use one of {list(_OPS)}")
        ops.append((_OPS[name], float(val)))

    def apply(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        for f, v in ops:
            x = f(x, rng, v)
        return x
    return apply


ROBUSTNESS_SUITE = ("clean", "noise:0.02", "noise:0.05", "occlusion:0.2", "occlusion:0.3",
                    "drop:0.3", "drop:0.5")
