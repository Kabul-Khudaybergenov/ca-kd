"""Evaluation metrics: accuracy, macro-F1, per-class scores, confusion matrix,
McNemar's test, and model cost (parameters, GFLOPs, throughput)."""
from __future__ import annotations

import math
import time
from typing import Dict, Sequence

import numpy as np
import torch


def confusion(y_true: np.ndarray, y_pred: np.ndarray, C: int) -> np.ndarray:
    cm = np.zeros((C, C), np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def classification_report(y_true: Sequence[int], y_pred: Sequence[int], C: int) -> Dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion(y_true, y_pred, C)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    pred = cm.sum(0).astype(float)
    recall = np.divide(tp, support, out=np.zeros(C), where=support > 0)        # = per-class accuracy
    precision = np.divide(tp, pred, out=np.zeros(C), where=pred > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(C),
                   where=(precision + recall) > 0)
    present = support > 0
    return {
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class_acc": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "confusion": cm.tolist(),
    }


def mcnemar(y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int]) -> Dict[str, float]:
    """McNemar's test on paired predictions of two models.

    ``b``: A correct & B wrong, ``c``: A wrong & B correct. Exact two-sided
    binomial test when ``b + c < 25``, otherwise chi-square with continuity
    correction.
    """
    y, a, b_ = map(np.asarray, (y_true, pred_a, pred_b))
    ca, cb = a == y, b_ == y
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}
    if n < 25:
        k = min(b, c)
        p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        return {"b": b, "c": c, "statistic": float(k), "p_value": min(1.0, 2 * p)}
    stat = (abs(b - c) - 1) ** 2 / n
    p = math.erfc(math.sqrt(stat / 2))                          # chi2(1) survival function
    return {"b": b, "c": c, "statistic": float(stat), "p_value": float(p)}


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def gflops(model: torch.nn.Module, x: torch.Tensor) -> float:
    """FLOPs of one forward pass (``torch.utils.flop_counter``; multiply-add = 2 FLOPs)
    divided by the batch size, in GFLOPs."""
    from torch.utils.flop_counter import FlopCounterMode
    model.eval()
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / x.shape[0] / 1e9


@torch.no_grad()
def throughput(model: torch.nn.Module, x: torch.Tensor, warmup: int = 20, iters: int = 100) -> float:
    """Sequences per second for input batch ``x``."""
    model.eval()
    for _ in range(warmup):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    return iters * x.shape[0] / (time.perf_counter() - t0)
