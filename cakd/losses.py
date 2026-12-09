"""CA-KD objective (Section 4.3) and the distillation baselines.

Notation (main.tex):
    alpha_{s,c} = softmax_s(w_{s,c})                                    Eq. (1)
    beta_s(x,y) = alpha_{s,y} p_s(y|x)^gamma / sum_s' (...)             Eq. (2)
    q^tau(x,y)  = sum_s beta_s softmax(z_s / tau)                       Eq. (2)
    omega_c     = 1 + eta * Delta_c / max_c' Delta_c'                   Eq. (3)
    L_KD        = omega_y tau^2 KL(q^tau || softmax(z^/tau))            Eq. (4)
    L_F         = || psi(h^S)/||psi(h^S)|| - h^T/||h^T|| ||^2           Eq. (4)
    L           = L_CE + lambda1 L_KD + lambda2 L_F                     Eq. (5)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KD_MODES = ("none", "vanilla", "dkd", "avg", "fitnet", "cakd")


# --------------------------------------------------------------------------
# CA-KD target and class weights
# --------------------------------------------------------------------------
def cakd_target(stream_logits: torch.Tensor, w: torch.Tensor, y: torch.Tensor,
                tau: float = 4.0, gamma: float = 1.0, uniform_beta: bool = False):
    """Class-conditioned, confidence-gated mixture of the stream distributions.

    Args:
        stream_logits: ``z_s``, ``(B, S, C)``.
        w: teacher fusion weights ``w_{s,c}``, ``(S, C)``.
        y: ground-truth labels ``(B,)``.
        uniform_beta: ``beta_s = 1/S`` (multi-teacher averaging baseline).
    Returns:
        ``q`` ``(B, C)`` and ``beta`` ``(B, S)``.
    Special cases: ``S = 1`` -> vanilla KD; ``gamma = 0`` -> fixed class-wise prior.
    """
    B, S, C = stream_logits.shape
    if uniform_beta:
        beta = stream_logits.new_full((B, S), 1.0 / S)
    else:
        log_alpha = torch.log_softmax(w, dim=0)                      # S,C
        log_alpha_y = log_alpha[:, y].t()                            # B,S
        log_p_y = torch.log_softmax(stream_logits, -1).gather(
            -1, y.view(B, 1, 1).expand(B, S, 1)).squeeze(-1)         # B,S
        beta = torch.softmax(log_alpha_y + gamma * log_p_y, dim=1)   # normalised over streams
    q = (beta.unsqueeze(-1) * torch.softmax(stream_logits / tau, -1)).sum(1)
    return q, beta


def class_weights(acc_teacher: Sequence[float], acc_student: Sequence[float],
                  eta: float = 1.0) -> np.ndarray:
    """Eq. (3): ``omega_c = 1 + eta * Delta_c / max Delta``,
    ``Delta_c = max(0, A^T_c - A^0_c)`` from per-class validation accuracies."""
    d = np.maximum(0.0, np.asarray(acc_teacher, float) - np.asarray(acc_student, float))
    m = d.max() if d.size else 0.0
    return (1.0 + eta * d / m) if m > 0 else np.ones_like(d)


def kl_to_target(student_logits: torch.Tensor, q: torch.Tensor, tau: float,
                 weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``tau^2 KL(q || softmax(z^/tau))`` per sample, optionally weighted, averaged."""
    log_s = torch.log_softmax(student_logits / tau, -1)
    kl = (q * (torch.log(q.clamp_min(1e-12)) - log_s)).sum(-1) * tau ** 2
    if weight is not None:
        kl = kl * weight
    return kl.mean()


def feature_loss(h_student_proj: torch.Tensor, h_teacher: torch.Tensor,
                 normalize: bool = True) -> torch.Tensor:
    """``L_F``: squared distance between L2-normalised embeddings (``normalize``) or
    plain MSE (FitNets hint loss)."""
    if normalize:
        return (F.normalize(h_student_proj, dim=-1) - F.normalize(h_teacher, dim=-1)).pow(2).sum(-1).mean()
    return F.mse_loss(h_student_proj, h_teacher)


def dkd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, y: torch.Tensor,
             alpha: float = 1.0, beta: float = 8.0, tau: float = 4.0) -> torch.Tensor:
    """Decoupled KD (Zhao et al., CVPR 2022): target-class KD + non-target-class KD."""
    gt = F.one_hot(y, student_logits.shape[-1]).bool()
    ps = torch.softmax(student_logits / tau, -1)
    pt = torch.softmax(teacher_logits / tau, -1)
    # binary (target vs. rest) distributions
    bs = torch.stack([(ps * gt).sum(-1), (ps * ~gt).sum(-1)], -1).clamp_min(1e-12)
    bt = torch.stack([(pt * gt).sum(-1), (pt * ~gt).sum(-1)], -1).clamp_min(1e-12)
    tckd = (bt * (bt.log() - bs.log())).sum(-1).mean() * tau ** 2
    # distributions over non-target classes
    mask = gt.float() * 1000.0
    log_ps_nt = torch.log_softmax(student_logits / tau - mask, -1)
    pt_nt = torch.softmax(teacher_logits / tau - mask, -1)
    nckd = (pt_nt * (torch.log(pt_nt.clamp_min(1e-12)) - log_ps_nt)).sum(-1).mean() * tau ** 2
    return alpha * tckd + beta * nckd


# --------------------------------------------------------------------------
# combined objective
# --------------------------------------------------------------------------
@dataclass
class KDConfig:
    mode: str = "cakd"            # one of KD_MODES
    tau: float = 4.0
    gamma: float = 1.0
    lambda1: float = 1.0          # weight of L_KD
    lambda2: float = 0.5          # weight of L_F (0 disables psi)
    use_omega: bool = True        # class emphasis omega_y
    dkd_alpha: float = 1.0
    dkd_beta: float = 8.0
    label_smoothing: float = 0.0


class DistillationLoss(nn.Module):
    """Computes ``L = L_CE + lambda1 L_KD + lambda2 L_F`` for every studied mode.

    * ``none``    - cross-entropy only (student without KD);
    * ``vanilla`` - Hinton KD on the fused teacher logits;
    * ``dkd``     - decoupled KD on the fused teacher logits;
    * ``avg``     - multi-teacher averaging of the stream distributions (beta = 1/S);
    * ``fitnet``  - feature-only KD (MSE hint on psi(h^S) vs h^T, no logit term);
    * ``cakd``    - the proposed class-aware target with omega_y and normalised L_F.
    """

    def __init__(self, cfg: KDConfig, omega: Optional[torch.Tensor] = None):
        super().__init__()
        if cfg.mode not in KD_MODES:
            raise ValueError(f"mode must be one of {KD_MODES}")
        self.cfg = cfg
        if omega is not None:
            self.register_buffer("omega", torch.as_tensor(omega, dtype=torch.float32))
        else:
            self.omega = None

    @property
    def needs_teacher(self) -> bool:
        return self.cfg.mode != "none"

    @property
    def uses_features(self) -> bool:
        return self.cfg.mode == "fitnet" or (self.cfg.mode == "cakd" and self.cfg.lambda2 > 0)

    def forward(self, student_logits: torch.Tensor, y: torch.Tensor,
                teacher=None, teacher_w: Optional[torch.Tensor] = None,
                h_student_proj: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        c = self.cfg
        out = {"ce": F.cross_entropy(student_logits, y, label_smoothing=c.label_smoothing)}
        zero = student_logits.new_zeros(())
        kd, feat = zero, zero
        if c.mode == "vanilla":
            q = torch.softmax(teacher.logits / c.tau, -1)
            kd = kl_to_target(student_logits, q, c.tau)
        elif c.mode == "dkd":
            kd = dkd_loss(student_logits, teacher.logits, y, c.dkd_alpha, c.dkd_beta, c.tau)
        elif c.mode == "avg":
            q, _ = cakd_target(teacher.stream_logits, teacher_w, y, c.tau, uniform_beta=True)
            kd = kl_to_target(student_logits, q, c.tau)
        elif c.mode == "cakd":
            q, beta = cakd_target(teacher.stream_logits, teacher_w, y, c.tau, c.gamma)
            wy = self.omega[y] if (c.use_omega and self.omega is not None) else None
            kd = kl_to_target(student_logits, q, c.tau, wy)
            out["beta_mean"] = beta.mean(0).detach()
        if self.uses_features:
            feat = feature_loss(h_student_proj, teacher.embedding, normalize=(c.mode == "cakd"))
        lam1 = 0.0 if c.mode in ("none", "fitnet") else c.lambda1
        lam2 = c.lambda2 if self.uses_features else 0.0
        if c.mode == "fitnet" and lam2 == 0:
            lam2 = 1.0
        out["kd"], out["feat"] = kd, feat
        out["loss"] = out["ce"] + lam1 * kd + lam2 * feat
        return out
