"""Export a trained student (or teacher) to ONNX for TensorRT.

The exported graph takes *normalised* keypoints ``(B, 1, T, 17, 3)`` (see
``cakd.features.normalize_skeleton``) and returns class probabilities ``(B, C)``.
The feature extraction (FDLF etc.) is part of the graph::

    python scripts/export_onnx.py --ckpt runs/cakd_cc/best.pt --out export/student.onnx
    trtexec --onnx=export/student.onnx --saveEngine=export/student_fp16.engine --fp16 \
        --minShapes=keypoints:1x1x64x17x3 --optShapes=keypoints:8x1x64x17x3 --maxShapes=keypoints:32x1x64x17x3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch

from cakd.models import DeployWrapper
from cakd.utils import load_model


def export(model: torch.nn.Module, out: str | Path, T: int = 64, V: int = 17, M: int = 1,
           opset: int = 17, dynamic_batch: bool = True, check: bool = True) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wrapper = DeployWrapper(model).eval()
    x = torch.randn(2, M, T, V, 3)
    x[..., 2] = 1.0
    kwargs = dict(input_names=["keypoints"], output_names=["probs"], opset_version=opset,
                  do_constant_folding=True)
    if dynamic_batch:
        kwargs["dynamic_axes"] = {"keypoints": {0: "batch"}, "probs": {0: "batch"}}
    try:
        torch.onnx.export(wrapper, (x,), str(out), dynamo=False, **kwargs)
    except TypeError:                                    # older torch without the dynamo flag
        torch.onnx.export(wrapper, (x,), str(out), **kwargs)
    if check:
        import onnx
        onnx.checker.check_model(onnx.load(str(out)))
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            ref = wrapper(x).detach().numpy()
            got = sess.run(None, {"keypoints": x.numpy()})[0]
            err = float(np.abs(ref - got).max())
            print(f"onnxruntime check: max |torch - onnx| = {err:.2e}")
        except ImportError:
            print("onnxruntime not installed: skipped numerical check")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--static-batch", action="store_true")
    a = p.parse_args()
    model, ck = load_model(a.ckpt)
    V = model.features.V
    out = export(model.eval(), a.out, a.T, V, ck["num_person"], a.opset, not a.static_batch)
    (out.with_suffix(".classes.txt")).write_text("\n".join(ck["classes"]))
    print(f"exported {ck['kind']} -> {out} (+ {out.with_suffix('.classes.txt').name})")


if __name__ == "__main__":
    main()
