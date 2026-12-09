"""Training / evaluation loops shared by the scripts (Algorithm 1)."""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import AugmentConfig, SequenceStore, SkeletonDataset, few_shot_indices
from .losses import DistillationLoss
from .metrics import classification_report
from .models import LFHARTeacher, ProjectionHead


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def make_loaders(cfg: Dict, store: SequenceStore, split: Dict[str, np.ndarray],
                 corruption=None) -> Dict[str, DataLoader]:
    d, t, a = cfg["data"], cfg["train"], cfg["augment"]
    aug = AugmentConfig(a["rotation_deg"], tuple(a["scale"]), a["jitter_var"], a["crop_min_ratio"])
    train_idx = split["train"]
    if d.get("few_shot", 0):
        train_idx = few_shot_indices(store, train_idx, int(d["few_shot"]), cfg["seed"])
    kw = dict(num_workers=d["num_workers"], pin_memory=torch.cuda.is_available(),
              persistent_workers=d["num_workers"] > 0)
    out = {"train": DataLoader(
        SkeletonDataset(store, train_idx, d["T"], True, aug, None, d["scale_norm"], cfg["seed"]),
        batch_size=t["batch_size"], shuffle=True, drop_last=len(train_idx) > t["batch_size"], **kw)}
    for k in ("val", "test"):
        if k in split and len(split[k]):
            out[k] = DataLoader(
                SkeletonDataset(store, split[k], d["T"], False, aug, corruption, d["scale_norm"], cfg["seed"]),
                batch_size=t["batch_size"], shuffle=False, **kw)
    return out


# --------------------------------------------------------------------------
# optimisation
# --------------------------------------------------------------------------
def make_optimizer(params, cfg: Dict, steps_per_epoch: int):
    t = cfg["train"]
    opt = torch.optim.SGD(params, lr=t["lr"], momentum=t["momentum"], nesterov=t["nesterov"],
                          weight_decay=t["weight_decay"])
    total = max(1, t["epochs"] * steps_per_epoch)
    warm = t.get("warmup_epochs", 0) * steps_per_epoch

    def lr_lambda(step: int) -> float:                       # (linear warm-up +) cosine decay
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def _amp(device: torch.device, enabled: bool):
    return torch.autocast(device.type, enabled=enabled and device.type == "cuda")


# --------------------------------------------------------------------------
# teacher
# --------------------------------------------------------------------------
def train_teacher_epoch(teacher: LFHARTeacher, loader: DataLoader, opt, sched, scaler,
                        device: torch.device, aux_weight: float = 1.0, amp: bool = True) -> Dict[str, float]:
    """Fused CE + ``aux_weight`` x mean per-stream CE (keeps every ``z_s`` a
    meaningful classifier, which CA-KD relies on)."""
    teacher.train()
    tot, n = {"loss": 0.0, "fused": 0.0, "streams": 0.0}, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with _amp(device, amp):
            out = teacher(x)
            l_f = F.cross_entropy(out.logits, y)
            S = out.stream_logits.shape[1]
            l_s = F.cross_entropy(out.stream_logits.flatten(0, 1), y.repeat_interleave(S))
            loss = l_f + aux_weight * l_s
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        b = len(y)
        n += b
        for k, v in (("loss", loss), ("fused", l_f), ("streams", l_s)):
            tot[k] += float(v.detach()) * b
    return {k: v / max(n, 1) for k, v in tot.items()}


# --------------------------------------------------------------------------
# student (Algorithm 1)
# --------------------------------------------------------------------------
def train_student_epoch(student: nn.Module, psi: Optional[ProjectionHead], teacher: Optional[LFHARTeacher],
                        loss_fn: DistillationLoss, loader: DataLoader, opt, sched, scaler,
                        device: torch.device, amp: bool = True) -> Dict[str, float]:
    student.train()
    if psi is not None:
        psi.train()
    w = teacher.fusion_weights().detach() if teacher is not None else None
    tot, n = {}, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        t_out = None
        if teacher is not None:                     # frozen teacher on the *augmented* x
            with torch.no_grad(), _amp(device, amp):
                t_out = teacher(x)
            t_out.stream_logits = t_out.stream_logits.float()
            t_out.logits = t_out.logits.float()
            t_out.embedding = t_out.embedding.float()
        with _amp(device, amp):
            z, h = student(x)
            hp = psi(h) if (psi is not None and loss_fn.uses_features) else None
        losses = loss_fn(z.float(), y, t_out, w, hp.float() if hp is not None else None)
        opt.zero_grad(set_to_none=True)
        scaler.scale(losses["loss"]).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        b = len(y)
        n += b
        for k in ("loss", "ce", "kd", "feat"):
            tot[k] = tot.get(k, 0.0) + float(losses[k].detach()) * b
    return {k: v / max(n, 1) for k, v in tot.items()}


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
def _logits(out):
    if isinstance(out, tuple):
        return out[0]
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device,
            return_streams: bool = False) -> Dict[str, np.ndarray]:
    model.eval()
    ys, ps, ss = [], [], []
    for x, y in loader:
        out = model(x.to(device))
        ps.append(torch.softmax(_logits(out).float(), -1).cpu())
        ys.append(y)
        if return_streams and hasattr(out, "stream_logits"):
            ss.append(torch.softmax(out.stream_logits.float(), -1).cpu())
    res = {"y_true": torch.cat(ys).numpy(), "probs": torch.cat(ps).numpy()}
    res["y_pred"] = res["probs"].argmax(1)
    if ss:
        res["stream_probs"] = torch.cat(ss).numpy()
    return res


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, C: int) -> Dict:
    r = predict(model, loader, device)
    rep = classification_report(r["y_true"], r["y_pred"], C)
    rep["y_pred"] = r["y_pred"].tolist()
    rep["y_true"] = r["y_true"].tolist()
    return rep


class CSVLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = None

    def log(self, row: Dict) -> None:
        row = {"time": time.strftime("%H:%M:%S"), **row}
        new = self.header is None
        if new:
            self.header = list(row)
        with self.path.open("a" if not new else "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.header, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
