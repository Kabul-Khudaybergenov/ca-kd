"""Smoke tests on random / synthetic tensors (no real data, no full training).

    python -m pytest tests -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cakd.data import SkeletonDataset, make_split, synthetic_store, SequenceStore, ntu_to_coco17  # noqa: E402
from cakd.features import DescriptorSelection, FeatureBank, normalize_skeleton  # noqa: E402
from cakd.graph import COCO17, NTU25, angle_candidates, pair_candidates  # noqa: E402
from cakd.losses import (KD_MODES, DistillationLoss, KDConfig, cakd_target, class_weights,  # noqa: E402
                         kl_to_target)
from cakd.metrics import classification_report, mcnemar  # noqa: E402
from cakd.models import LFHARTeacher, ProjectionHead, Student  # noqa: E402
from cakd.robustness import ROBUSTNESS_SUITE, parse_corruption  # noqa: E402

SMALL = dict(channels=(8, 16, 32))


def rand_x(B=2, M=1, T=32, V=17):
    x = torch.randn(B, M, T, V, 3)
    x[..., 2] = 1.0
    return x


# ------------------------------------------------------------------ graphs / features
def test_candidates():
    assert len(pair_candidates(COCO17)) == 17 * 16 // 2 - len(COCO17.bones)
    assert all(t[0] < t[2] for t in angle_candidates(COCO17))
    assert len(pair_candidates(NTU25)) == 25 * 24 // 2 - len(NTU25.bones)


@pytest.mark.parametrize("stream", ["glf", "jdlf", "adlf", "lalf", "fdlf", "jm", "fdlf_m"])
def test_feature_shapes_and_graphs(stream):
    fb = FeatureBank()
    f = fb(rand_x(), stream)
    assert f.shape == (2, 1, fb.channels(stream), 32, fb.num_nodes(stream))
    A = fb.graph(stream)
    assert A.shape[1] == A.shape[2] == fb.num_nodes(stream)
    assert torch.isfinite(f).all()


def test_feature_values():
    fb = FeatureBank(DescriptorSelection("coco17", [(9, 10)], [(5, 7, 9)]))
    x = torch.zeros(1, 1, 4, 17, 3)
    x[..., 2] = 1
    x[..., 5, :2] = torch.tensor([0.0, 0.0])
    x[..., 7, :2] = torch.tensor([1.0, 0.0])
    x[..., 9, :2] = torch.tensor([1.0, 1.0])          # right angle at the elbow
    sc = fb.lalf(x)[0, 0, :, 0, 0]
    assert torch.allclose(sc, torch.tensor([1.0, 0.0]), atol=1e-4)
    # JDLF is scale invariant (divided by the limb-length sum)
    d1 = fb.jdlf(x + torch.tensor([0, 0, 0.0]))
    x2 = x.clone()
    x2[..., :2] *= 3
    assert torch.allclose(d1, fb.jdlf(x2), atol=1e-5)
    # ADLF of a static skeleton is zero; missing joints give zeros
    assert fb.adlf(x).abs().max() < 1e-5
    x[..., 9, 2] = 0
    assert fb.lalf(x)[0, 0, :, :, 0].abs().max() == 0


def test_normalize():
    s = synthetic_store(1).sequence(0)[:, 0]
    n = normalize_skeleton(s, COCO17)
    o = n[0, list(COCO17.origin), :2].mean(0)
    assert np.allclose(o, 0, atol=1e-4)


# ------------------------------------------------------------------ CA-KD target
def test_cakd_target_special_cases():
    B, S, C, tau = 4, 5, 10, 4.0
    z = torch.randn(B, S, C)
    w = torch.randn(S, C)
    y = torch.randint(0, C, (B,))
    q, beta = cakd_target(z, w, y, tau, 1.0)
    assert torch.allclose(q.sum(-1), torch.ones(B), atol=1e-5)
    assert torch.allclose(beta.sum(-1), torch.ones(B), atol=1e-5)
    # explicit formula
    alpha = torch.softmax(w, 0)
    p = torch.softmax(z, -1)
    num = alpha[:, y].t() * p[torch.arange(B), :, y]
    assert torch.allclose(beta, num / num.sum(1, keepdim=True), atol=1e-5)
    # gamma = 0 -> fixed class-wise prior alpha_{s,y}
    _, b0 = cakd_target(z, w, y, tau, 0.0)
    assert torch.allclose(b0, alpha[:, y].t(), atol=1e-6)
    # S = 1 -> vanilla KD target
    q1, _ = cakd_target(z[:, :1], w[:1], y, tau, 1.0)
    assert torch.allclose(q1, torch.softmax(z[:, 0] / tau, -1), atol=1e-6)
    # uniform beta -> multi-teacher averaging
    qa, _ = cakd_target(z, w, y, tau, uniform_beta=True)
    assert torch.allclose(qa, torch.softmax(z / tau, -1).mean(1), atol=1e-6)


def test_class_weights():
    w = class_weights([0.9, 0.8, 0.7], [0.9, 0.6, 0.65], eta=1.0)
    assert np.allclose(w, [1.0, 2.0, 1.25])
    assert np.allclose(class_weights([0.5, 0.5], [0.6, 0.7]), [1, 1])


def test_kl_zero_when_equal():
    z = torch.randn(3, 10)
    assert kl_to_target(z, torch.softmax(z / 4, -1), 4.0).abs() < 1e-5


@pytest.mark.parametrize("mode", KD_MODES)
def test_distillation_modes_backprop(mode):
    C = 10
    teacher = LFHARTeacher(C, **SMALL).eval()
    student = Student(C, **SMALL)
    psi = ProjectionHead(student.embed_dim, teacher.embed_dim)
    x, y = rand_x(4), torch.randint(0, C, (4,))
    with torch.no_grad():
        t = teacher(x)
    loss_fn = DistillationLoss(KDConfig(mode=mode), omega=torch.linspace(1, 2, C))
    z, h = student(x)
    out = loss_fn(z, y, t, teacher.fusion_weights(), psi(h) if loss_fn.uses_features else None)
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert student.branch.fc.weight.grad is not None


# ------------------------------------------------------------------ models
def test_teacher_outputs_and_fusion():
    C = 10
    t = LFHARTeacher(C, **SMALL).eval()
    o = t(rand_x(3))
    assert o.logits.shape == (3, C) and o.stream_logits.shape == (3, 5, C)
    assert o.embedding.shape == (3, 32) and o.stream_embeddings.shape == (3, 5, 32)
    # fused score of class c = sum_s w_{s,c} z_{s,c} + b_c
    manual = (t.fusion_weights()[None] * o.stream_logits).sum(1) + t.fusion.conv.bias
    assert torch.allclose(manual, o.logits, atol=1e-5)
    assert torch.allclose(t.alpha().sum(0), torch.ones(C))


@pytest.mark.parametrize("inp", ["fdlf", "jm", "fdlf_m"])
def test_student_inputs(inp):
    z, h = Student(10, inp, **SMALL).eval()(rand_x(2))
    assert z.shape == (2, 10) and h.shape == (2, 32)


def test_ntu_two_person():
    t = LFHARTeacher(60, skeleton="ntu25", num_person=2, **SMALL).eval()
    o = t(rand_x(2, M=2, V=25))
    assert o.logits.shape == (2, 60)


# ------------------------------------------------------------------ data / robustness / metrics
def test_store_split_dataset(tmp_path):
    st = synthetic_store(24)
    st.save(tmp_path / "s.npz")
    st2 = SequenceStore.load(tmp_path / "s.npz")
    assert len(st2) == 24 and st2.classes == st.classes
    sp = make_split(st2, "cc", ["2"], 0.25, 0)
    assert set(sp["train"]) | set(sp["val"]) | set(sp["test"]) == set(range(24))
    assert not set(sp["train"]) & set(sp["test"])
    x, y = SkeletonDataset(st2, sp["train"], T=48, train=True)[0]
    assert x.shape == (1, 48, 17, 3) and torch.isfinite(x).all()


def test_ntu_to_coco():
    s = np.random.rand(10, 2, 25, 3).astype(np.float32)
    c = ntu_to_coco17(s)
    assert c.shape == (10, 2, 17, 3)
    assert (c[..., [1, 2, 3, 4], :] == 0).all()
    assert np.allclose(c[..., 9, :], s[..., 6, :])           # left wrist


@pytest.mark.parametrize("spec", ROBUSTNESS_SUITE)
def test_corruptions(spec):
    x = synthetic_store(1, L=(64, 65)).sequence(0)
    f = parse_corruption(spec)
    y = x if f is None else f(x, np.random.default_rng(0))
    assert y.shape == x.shape
    if spec.startswith("occlusion"):
        r = float(spec.split(":")[1])
        assert ((y[..., 2] == 0).all(axis=(0, 1))).sum() == round(r * 17)


def test_metrics():
    rep = classification_report([0, 1, 2, 2], [0, 1, 1, 2], 3)
    assert math.isclose(rep["accuracy"], 0.75)
    m = mcnemar([0] * 30, [0] * 30, [1] * 30)
    assert m["b"] == 30 and m["p_value"] < 1e-5


# ------------------------------------------------------------------ export / pipeline / loop
def test_onnx_export_and_pipeline(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    from export_onnx import export
    from cakd.pipeline import HARBackend, RealtimeHAR
    model = Student(10, "fdlf", **SMALL).eval()
    path = export(model, tmp_path / "s.onnx", T=32, check=True)
    x = rand_x(3).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"keypoints": x})[0]
    with torch.no_grad():
        ref = torch.softmax(model(torch.from_numpy(x))[0], -1).numpy()
    assert np.abs(got - ref).max() < 1e-4
    har = RealtimeHAR(HARBackend(path), T=32, stride=8, min_frames=16)
    seq = synthetic_store(1, L=(60, 61)).sequence(0)[:, 0]
    n_out = 0
    for i, kp in enumerate(seq):
        n_out += len(har.update(i, [7], kp[None]))
    assert n_out == len(range(15, 60, 8))
    assert har.current()[7].shape == (10,)


def test_one_training_step_each_mode(tmp_path):
    """A single optimisation pass over 8 synthetic sequences (checks the loop, not accuracy)."""
    from cakd.engine import make_loaders, make_optimizer, train_student_epoch, train_teacher_epoch
    from cakd.utils import load_config
    cfg = load_config(str(ROOT / "configs" / "smoke.yaml"))
    st = synthetic_store(16)
    split = make_split(st, "cc", ["2"], 0.25, 0)
    loaders = make_loaders(cfg, st, split)
    dev = torch.device("cpu")
    teacher = LFHARTeacher(10, **SMALL)
    opt, sch = make_optimizer(teacher.parameters(), cfg, len(loaders["train"]))
    scaler = torch.amp.GradScaler(enabled=False)
    train_teacher_epoch(teacher, loaders["train"], opt, sch, scaler, dev, amp=False)
    teacher.eval().requires_grad_(False)
    for mode in ("none", "cakd"):
        student = Student(10, **SMALL)
        psi = ProjectionHead(32, 32)
        loss_fn = DistillationLoss(KDConfig(mode=mode), torch.ones(10))
        opt, sch = make_optimizer(list(student.parameters()) + list(psi.parameters()), cfg,
                                  len(loaders["train"]))
        r = train_student_epoch(student, psi, teacher if mode != "none" else None, loss_fn,
                                loaders["train"], opt, sch, scaler, dev, amp=False)
        assert math.isfinite(r["loss"])
