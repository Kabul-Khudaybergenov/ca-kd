"""Data handling: HARUZ CSV and NTU RGB+D loaders, sequence store, splits,
augmentation and the PyTorch dataset.

Pipeline of one sample (``SkeletonDataset.__getitem__``)::

    raw sequence (L, M, V, 3) in pixels
      -> temporal crop-and-resample (train) / uniform resample (eval) to T
      -> optional corruption (robustness tests; operates in pixels)
      -> normalisation (origin = middle of the spine, scale = torso length)
      -> augmentation (train): rotation +-15 deg, scaling 0.9-1.1, jitter sigma^2 = 0.01
      -> tensor (M, T, V, 3)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import normalize_skeleton
from .graph import NTU25_TO_COCO17, get_skeleton

HARUZ_CLASSES = ("Walking", "Standing", "Sitting", "Reading", "Writing",
                 "Running", "Falling", "Fighting", "Pushing", "Throwing")
HARUZ_DANGEROUS = ("Running", "Falling", "Fighting", "Pushing", "Throwing")

# NTU RGB+D training subjects / cameras (official protocols)
NTU60_XSUB_TRAIN = (1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38)
NTU120_XSUB_TRAIN = NTU60_XSUB_TRAIN + (
    45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78, 80, 81, 82, 83, 84, 85,
    86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103)
NTU_XVIEW_TRAIN_CAMERAS = (2, 3)


# --------------------------------------------------------------------------
# sequence store
# --------------------------------------------------------------------------
@dataclass
class SequenceStore:
    """Variable-length sequences packed into one array.

    ``frames``: ``(F, M, V, 3)`` float32 (x, y, confidence; pixels or sensor units)
    ``offsets``: ``(N + 1,)``; sequence ``i`` is ``frames[offsets[i]:offsets[i+1]]``
    ``labels``: ``(N,)`` int64; ``meta``: per-sequence arrays (video, subject, camera, ...)
    """
    frames: np.ndarray
    offsets: np.ndarray
    labels: np.ndarray
    classes: List[str]
    skeleton: str = "coco17"
    meta: Dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.labels)

    def sequence(self, i: int) -> np.ndarray:
        return self.frames[self.offsets[i]:self.offsets[i + 1]]

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, frames=self.frames, offsets=self.offsets, labels=self.labels,
                            classes=np.array(self.classes), skeleton=np.array(self.skeleton),
                            **{f"meta_{k}": np.asarray(v) for k, v in self.meta.items()})

    @classmethod
    def load(cls, path: str | Path) -> "SequenceStore":
        d = np.load(path, allow_pickle=False)
        meta = {k[5:]: d[k] for k in d.files if k.startswith("meta_")}
        return cls(d["frames"], d["offsets"], d["labels"], [str(c) for c in d["classes"]],
                   str(d["skeleton"]), meta)

    @classmethod
    def from_list(cls, seqs: List[np.ndarray], labels: Sequence[int], classes: Sequence[str],
                  skeleton: str, meta: Optional[Dict[str, Sequence]] = None) -> "SequenceStore":
        seqs = [s if s.ndim == 4 else s[:, None] for s in seqs]            # (L, M, V, 3)
        M = max(s.shape[1] for s in seqs)
        seqs = [np.pad(s, ((0, 0), (0, M - s.shape[1]), (0, 0), (0, 0))) for s in seqs]
        offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
        return cls(np.concatenate(seqs).astype(np.float32), offsets, np.asarray(labels, np.int64),
                   list(classes), skeleton, {k: np.asarray(v) for k, v in (meta or {}).items()})

    def subset(self, idx: Sequence[int]) -> "SequenceStore":
        idx = np.asarray(idx)
        return SequenceStore.from_list([self.sequence(i) for i in idx], self.labels[idx], self.classes,
                                       self.skeleton, {k: v[idx] for k, v in self.meta.items()})

    @property
    def num_person(self) -> int:
        return int(self.frames.shape[1])


# --------------------------------------------------------------------------
# HARUZ
# --------------------------------------------------------------------------
_WIDE_A = re.compile(r"^(?:kp_?|j_?|joint_?)?(\d+)_?(x|y|c|conf|score|v|s)$", re.I)
_WIDE_B = re.compile(r"^(x|y|c|conf|score|v|s)_?(\d+)$", re.I)


def _keypoint_columns(columns: Sequence[str], V: int) -> Optional[List[str]]:
    """Find wide keypoint columns (``x0,y0,c0,...`` / ``kp_0_x,...``) in order."""
    found: Dict[Tuple[int, int], str] = {}
    for col in columns:
        m = _WIDE_A.match(col)
        if m:
            j, k = int(m.group(1)), m.group(2).lower()
        else:
            m = _WIDE_B.match(col)
            if not m:
                continue
            k, j = m.group(1).lower(), int(m.group(2))
        found[(j, {"x": 0, "y": 1}.get(k, 2))] = col
    if not found:
        return None
    base = min(j for j, _ in found)                                  # 0- or 1-based
    try:
        return [found[(base + j, c)] for j in range(V) for c in range(3)]
    except KeyError:
        return None


def load_haruz_csv(paths: Sequence[str | Path], classes: Sequence[str] = HARUZ_CLASSES,
                   min_len: int = 16, max_gap: int = 15, window: int = 0, window_stride: int = 32,
                   col_video: str = "video_id", col_frame: str = "frame_id",
                   col_subject: str = "subject_id", col_label: str = "label",
                   col_keypoints: str = "keypoints") -> SequenceStore:
    """Build sequences from frame-level HARUZ CSV rows.

    Each row: video ID, frame ID, subject (track) ID, 17 keypoints (x, y, conf) and
    the action label. Keypoints are either wide columns (``x0, y0, c0, ...``) or one
    column ``keypoints`` holding 51 numbers (JSON list or space/comma separated).
    Optional columns ``camera_id``, ``institution_id`` and ``segment_id`` are kept
    as metadata (needed for the CC / CI protocols).

    A sequence is a maximal run of frames of one subject in one video with the same
    label and no gap larger than ``max_gap`` frames. With ``window > 0`` long runs
    are cut into windows of ``window`` frames with stride ``window_stride``.
    """
    import pandas as pd

    V = 17
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    kp_cols = _keypoint_columns(df.columns, V)
    if kp_cols is not None:
        kp = df[kp_cols].to_numpy(np.float32).reshape(-1, V, 3)
    elif col_keypoints in df.columns:
        def parse(s):
            s = str(s).strip()
            vals = json.loads(s) if s.startswith("[") else [float(v) for v in re.split(r"[,\s;]+", s) if v]
            return np.asarray(vals, np.float32).reshape(V, 3)
        kp = np.stack([parse(s) for s in df[col_keypoints]])
    else:
        raise ValueError("no keypoint columns found in the CSV")
    kp = np.nan_to_num(kp)

    lab = df[col_label]
    if not pd.api.types.is_numeric_dtype(lab):
        cmap = {c.lower(): i for i, c in enumerate(classes)}
        y = lab.map(lambda s: cmap[str(s).strip().lower()]).to_numpy(np.int64)
    else:
        y = lab.to_numpy(np.int64)
        if y.min() == 1 and y.max() == len(classes):
            y = y - 1

    extra = [c for c in ("camera_id", "institution_id", "segment_id") if c in df.columns]
    df = df.assign(_y=y, _row=np.arange(len(df)))
    df = df.sort_values([col_video, col_subject, col_frame])
    seqs, labels, meta = [], [], {k: [] for k in ["video", "subject", "start_frame"] + extra}
    for (vid, sid), g in df.groupby([col_video, col_subject], sort=False):
        f = g[col_frame].to_numpy()
        yy = g["_y"].to_numpy()
        seg = g["segment_id"].to_numpy() if "segment_id" in g else np.zeros(len(g))
        brk = np.flatnonzero((np.diff(f) > max_gap) | (np.diff(yy) != 0) | (np.diff(seg) != 0)) + 1
        for run in np.split(np.arange(len(g)), brk):
            if len(run) < min_len:
                continue
            starts = [0] if window <= 0 or len(run) <= window else range(0, len(run) - window + 1, window_stride)
            for s0 in starts:
                r = run[s0:s0 + window] if window > 0 else run
                rows = g["_row"].to_numpy()[r]
                seqs.append(kp[rows])
                labels.append(int(yy[r[0]]))
                meta["video"].append(str(vid))
                meta["subject"].append(str(sid))
                meta["start_frame"].append(int(f[r[0]]))
                for k in extra:
                    meta[k].append(str(g[k].to_numpy()[r[0]]))
    if not seqs:
        raise ValueError("no sequences built; check min_len / column names")
    return SequenceStore.from_list(seqs, labels, classes, "coco17", meta)


# --------------------------------------------------------------------------
# NTU RGB+D (.skeleton files) -> 2D colour projections
# --------------------------------------------------------------------------
_NTU_NAME = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")


def read_ntu_skeleton(path: str | Path, max_person: int = 2, use_color: bool = True) -> np.ndarray:
    """Parse one NTU ``.skeleton`` file into ``(T, M, 25, 3)``: 2D colour-image
    coordinates (``colorX, colorY``) or 3D ``x, y`` and a confidence derived from
    the Kinect tracking state (2 -> 1.0, 1 -> 0.5, 0 -> 0)."""
    lines = Path(path).read_text().split("\n")
    pos = 0

    def nxt():
        nonlocal pos
        pos += 1
        return lines[pos - 1]

    T = int(nxt())
    bodies: Dict[str, Dict[int, np.ndarray]] = {}
    for t in range(T):
        nb = int(nxt())
        for _ in range(nb):
            bid = nxt().split()[0]
            nj = int(nxt())
            J = np.zeros((25, 3), np.float32)
            for j in range(nj):
                v = nxt().split()
                if j < 25:
                    J[j, 0], J[j, 1] = (float(v[5]), float(v[6])) if use_color else (float(v[0]), float(v[1]))
                    J[j, 2] = float(v[11]) / 2.0
            bodies.setdefault(bid, {})[t] = J
    # keep the bodies seen in most frames (ties: larger motion)
    def energy(fr):
        a = np.stack(list(fr.values()))[..., :2]
        return len(fr), float(a.std(0).sum())
    keep = sorted(bodies, key=lambda b: energy(bodies[b]), reverse=True)[:max_person]
    out = np.zeros((T, max_person, 25, 3), np.float32)
    for m, b in enumerate(keep):
        for t, J in bodies[b].items():
            out[t, m] = J
    return out


def ntu_to_coco17(seq: np.ndarray) -> np.ndarray:
    """Map NTU-25 joints to COCO-17 (13 shared joints; eyes/ears zero, conf 0)."""
    out = np.zeros(seq.shape[:-2] + (17, 3), np.float32)
    for n, c in NTU25_TO_COCO17.items():
        out[..., c, :] = seq[..., n, :]
    return out


def load_ntu(skeleton_dir: str | Path, to_coco: bool = False, max_person: int = 2,
             missing_list: Optional[str | Path] = None, num_classes: int = 60,
             use_color: bool = True) -> SequenceStore:
    files = sorted(Path(skeleton_dir).glob("*.skeleton"))
    skip = set()
    if missing_list:
        skip = {ln.strip() for ln in Path(missing_list).read_text().split() if ln.strip()}
    seqs, labels = [], []
    meta = {k: [] for k in ("video", "setup", "camera", "subject")}
    for f in files:
        m = _NTU_NAME.search(f.stem)
        if not m or f.stem in skip:
            continue
        s, c, p, _, a = map(int, m.groups())
        if a > num_classes:
            continue
        seq = read_ntu_skeleton(f, max_person, use_color)
        if to_coco:
            seq = ntu_to_coco17(seq)
        seqs.append(seq)
        labels.append(a - 1)
        meta["video"].append(f.stem)
        meta["setup"].append(s)
        meta["camera"].append(c)
        meta["subject"].append(p)
    classes = [f"A{i + 1:03d}" for i in range(num_classes)]
    return SequenceStore.from_list(seqs, labels, classes, "coco17" if to_coco else "ntu25", meta)


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------
def _group_val_split(store: SequenceStore, idx: np.ndarray, val_frac: float, seed: int,
                     group_key: str = "video") -> Tuple[np.ndarray, np.ndarray]:
    """Hold out ``val_frac`` of the training *groups* (videos) for validation."""
    if val_frac <= 0:
        return idx, idx[:0]
    groups = store.meta[group_key][idx] if group_key in store.meta else idx
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    val_groups = set(rng.choice(uniq, max(1, int(round(val_frac * len(uniq)))), replace=False).tolist())
    is_val = np.array([g in val_groups for g in groups])
    return idx[~is_val], idx[is_val]


def make_split(store: SequenceStore, protocol: str, test_values: Sequence = (),
               val_frac: float = 0.1, seed: int = 0,
               split_file: Optional[str | Path] = None) -> Dict[str, np.ndarray]:
    """Return ``{"train", "val", "test"}`` index arrays.

    Protocols:
      * ``cc``  - HARUZ cross-camera: test on cameras ``test_values`` (meta ``camera_id``);
      * ``ci``  - HARUZ cross-institution: test on ``test_values`` (meta ``institution_id``);
      * ``xsub`` / ``xview`` / ``xset`` - NTU RGB+D 60/120 official protocols
        (``test_values`` unused; the training subjects/cameras are built in);
      * ``file`` - JSON ``{"train": [video ids], "val": [...], "test": [...]}``.
    10% of the training videos are held out for validation unless given in the file.
    """
    N = len(store)
    allidx = np.arange(N)
    if protocol == "file":
        d = json.loads(Path(split_file).read_text())
        vids = store.meta["video"].astype(str)
        out = {k: allidx[np.isin(vids, np.asarray(d[k], str))] for k in d}
        if "val" not in out:
            out["train"], out["val"] = _group_val_split(store, out["train"], val_frac, seed)
        return out
    if protocol in ("cc", "ci"):
        key = "camera_id" if protocol == "cc" else "institution_id"
        if key not in store.meta:
            raise ValueError(f"protocol {protocol} needs the '{key}' column in the CSV")
        is_test = np.isin(store.meta[key].astype(str), np.asarray(list(test_values), str))
    elif protocol == "xsub":
        train_subj = NTU120_XSUB_TRAIN if len(store.classes) > 60 else NTU60_XSUB_TRAIN
        is_test = ~np.isin(store.meta["subject"].astype(int), train_subj)
    elif protocol == "xview":
        is_test = ~np.isin(store.meta["camera"].astype(int), NTU_XVIEW_TRAIN_CAMERAS)
    elif protocol == "xset":
        is_test = store.meta["setup"].astype(int) % 2 == 1
    else:
        raise ValueError(f"unknown protocol {protocol!r}")
    tr, va = _group_val_split(store, allidx[~is_test], val_frac, seed)
    return {"train": tr, "val": va, "test": allidx[is_test]}


def few_shot_indices(store: SequenceStore, idx: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """``k`` training sequences per class (few-shot fine-tuning)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(store.labels[idx]):
        cand = idx[store.labels[idx] == c]
        out.extend(rng.choice(cand, min(k, len(cand)), replace=False).tolist())
    return np.sort(np.asarray(out))


# --------------------------------------------------------------------------
# temporal sampling and augmentation
# --------------------------------------------------------------------------
def resample(seq: np.ndarray, T: int, start: int = 0, length: Optional[int] = None) -> np.ndarray:
    """Nearest-frame resampling of ``seq[start:start+length]`` to ``T`` frames."""
    L = len(seq) if length is None else length
    idx = np.round(np.linspace(start, start + L - 1, T)).astype(int)
    return seq[np.clip(idx, 0, len(seq) - 1)]


def random_crop_resample(seq: np.ndarray, T: int, rng: np.random.Generator,
                         min_ratio: float = 0.8) -> np.ndarray:
    L = len(seq)
    length = max(1, int(round(L * rng.uniform(min_ratio, 1.0))))
    start = int(rng.integers(0, L - length + 1))
    return resample(seq, T, start, length)


@dataclass
class AugmentConfig:
    rotation_deg: float = 15.0
    scale: Tuple[float, float] = (0.9, 1.1)
    jitter_var: float = 0.01
    crop_min_ratio: float = 0.8


def augment(x: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig) -> np.ndarray:
    """In-plane rotation, isotropic scaling and Gaussian jitter of a normalised
    sequence ``(T, M, V, 3)``; missing joints (confidence 0) stay at 0."""
    x = x.copy()
    valid = (x[..., 2] > 0)[..., None]
    th = np.deg2rad(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    s = rng.uniform(*cfg.scale)
    xy = (x[..., :2] @ R.T) * s
    if cfg.jitter_var > 0:
        xy = xy + rng.normal(0.0, np.sqrt(cfg.jitter_var), xy.shape).astype(np.float32)
    x[..., :2] = xy * valid
    return x


# --------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------
class SkeletonDataset(Dataset):
    def __init__(self, store: SequenceStore, indices: Optional[Sequence[int]] = None, T: int = 64,
                 train: bool = False, aug: Optional[AugmentConfig] = None,
                 corruption: Optional[Callable[[np.ndarray, np.random.Generator], np.ndarray]] = None,
                 scale_norm: bool = True, seed: int = 0):
        self.store = store
        self.idx = np.arange(len(store)) if indices is None else np.asarray(indices)
        self.T, self.train = T, train
        self.aug = aug or AugmentConfig()
        self.corruption = corruption
        self.skel = get_skeleton(store.skeleton)
        self.scale_norm = scale_norm
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.idx)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def labels(self) -> np.ndarray:
        return self.store.labels[self.idx]

    def __getitem__(self, k: int):
        i = int(self.idx[k])
        seq = self.store.sequence(i)                                     # L,M,V,3
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, i, torch.initial_seed() % 2**31))
            x = random_crop_resample(seq, self.T, rng, self.aug.crop_min_ratio)
        else:
            rng = np.random.default_rng((self.seed, i))                  # deterministic corruption
            x = resample(seq, self.T)
        if self.corruption is not None:
            x = self.corruption(x, rng)
        x = normalize_skeleton(x.transpose(1, 0, 2, 3), self.skel, self.scale_norm)  # M,T,V,3
        x = x.transpose(1, 0, 2, 3)
        if self.train:
            x = augment(x, rng, self.aug)
        x = np.ascontiguousarray(x.transpose(1, 0, 2, 3), dtype=np.float32)          # M,T,V,3
        return torch.from_numpy(x), int(self.store.labels[i])


def synthetic_store(n: int = 64, num_classes: int = 10, L: Tuple[int, int] = (40, 120),
                    skeleton: str = "coco17", num_person: int = 1, seed: int = 0) -> SequenceStore:
    """Random pixel-space sequences with class-dependent motion (tests / demos only)."""
    rng = np.random.default_rng(seed)
    V = get_skeleton(skeleton).num_joints
    base = rng.uniform(-60, 60, (V, 2)).astype(np.float32)
    seqs, labels = [], []
    for i in range(n):
        c = i % num_classes
        T = int(rng.integers(*L))
        t = np.arange(T)[:, None, None]
        xy = base[None] + 400 + 20 * np.sin(0.05 * (c + 1) * t + rng.uniform(0, 6, (1, V, 1)))
        xy = xy + rng.normal(0, 2, xy.shape)
        conf = rng.uniform(0.3, 1.0, (T, V, 1))
        s = np.concatenate([xy, conf], -1).astype(np.float32)[:, None].repeat(num_person, 1)
        seqs.append(s)
        labels.append(c)
    meta = {"video": [f"v{i // 4}" for i in range(n)], "camera_id": [str(i % 3) for i in range(n)],
            "institution_id": [str(i % 2) for i in range(n)]}
    classes = list(HARUZ_CLASSES[:num_classes]) if num_classes <= 10 else [f"c{i}" for i in range(num_classes)]
    return SequenceStore.from_list(seqs, labels, classes, skeleton, meta)
