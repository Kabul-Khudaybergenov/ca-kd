"""Real-time HAR stage of the CCTV pipeline (Section 5).

Pose detector + tracker (YOLO-Pose + ByteTrack, see ``scripts/realtime.py``)
deliver, per frame, track IDs and 17 COCO keypoints. Each identity owns a FIFO
buffer of ``T = 64`` frames; HAR runs on every identity every ``stride = 8``
frames (~270 ms at 30 fps), batched over identities. Only the student runs.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from .data import resample
from .features import normalize_skeleton
from .graph import get_skeleton


class HARBackend:
    """Runs normalised keypoints ``(B, 1, T, V, 3)`` -> probabilities ``(B, C)``
    with an ONNX model (onnxruntime; TensorRT / CUDA providers if available) or a
    PyTorch checkpoint."""

    def __init__(self, model_path: str | Path, device: str = "auto"):
        model_path = Path(model_path)
        self.kind = "onnx" if model_path.suffix == ".onnx" else "torch"
        if self.kind == "onnx":
            import onnxruntime as ort
            avail = ort.get_available_providers()
            prov = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider",
                                "CPUExecutionProvider") if p in avail]
            self.sess = ort.InferenceSession(str(model_path), providers=prov)
            self.input = self.sess.get_inputs()[0].name
            cls_file = model_path.with_suffix(".classes.txt")
            self.classes = cls_file.read_text().split("\n") if cls_file.exists() else None
        else:
            import torch
            from .models import DeployWrapper
            from .utils import get_device, load_model
            self.torch = torch
            self.device = get_device(device)
            model, ck = load_model(model_path, self.device)
            self.model = DeployWrapper(model).to(self.device).eval()
            self.classes = ck["classes"]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "onnx":
            return self.sess.run(None, {self.input: x.astype(np.float32)})[0]
        with self.torch.no_grad():
            return self.model(self.torch.from_numpy(x).to(self.device)).float().cpu().numpy()


@dataclass
class Track:
    buf: deque
    last_seen: int = 0
    last_run: int = -10 ** 9
    probs: Optional[np.ndarray] = None
    history: deque = field(default_factory=lambda: deque(maxlen=3))


class RealtimeHAR:
    def __init__(self, backend: HARBackend, T: int = 64, stride: int = 8, min_frames: int = 32,
                 max_age: int = 30, smooth: int = 3, skeleton: str = "coco17", scale_norm: bool = True):
        self.backend, self.T, self.stride = backend, T, stride
        self.min_frames, self.max_age, self.smooth = min_frames, max_age, smooth
        self.skel = get_skeleton(skeleton)
        self.scale_norm = scale_norm
        self.tracks: Dict[int, Track] = {}

    def update(self, frame_idx: int, ids: Sequence[int], keypoints: np.ndarray) -> Dict[int, np.ndarray]:
        """Feed one frame. ``keypoints``: ``(n, V, 3)`` pixel coordinates + confidence
        for the ``n`` tracked people. Returns ``{id: probs}`` for identities that were
        (re-)classified in this frame."""
        for tid, kp in zip(ids, keypoints):
            tr = self.tracks.get(int(tid))
            if tr is None:
                tr = self.tracks[int(tid)] = Track(deque(maxlen=self.T), history=deque(maxlen=self.smooth))
            tr.buf.append(np.asarray(kp, np.float32))
            tr.last_seen = frame_idx
        for tid in [t for t, tr in self.tracks.items() if frame_idx - tr.last_seen > self.max_age]:
            del self.tracks[tid]                                             # lost identities

        due = [tid for tid, tr in self.tracks.items()
               if tr.last_seen == frame_idx and len(tr.buf) >= self.min_frames
               and frame_idx - tr.last_run >= self.stride]
        if not due:
            return {}
        batch = []
        for tid in due:
            seq = np.stack(self.tracks[tid].buf)                              # L,V,3
            if len(seq) < self.T:
                seq = resample(seq, self.T)
            batch.append(normalize_skeleton(seq, self.skel, self.scale_norm)[None])   # 1,T,V,3
        probs = self.backend(np.stack(batch))                                  # B,C
        out = {}
        for tid, p in zip(due, probs):
            tr = self.tracks[tid]
            tr.last_run = frame_idx
            tr.history.append(p)
            tr.probs = np.mean(tr.history, 0)                                  # light temporal smoothing
            out[tid] = tr.probs
        return out

    def current(self) -> Dict[int, np.ndarray]:
        return {t: tr.probs for t, tr in self.tracks.items() if tr.probs is not None}
