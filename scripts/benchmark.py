"""Parameters, GFLOPs per sequence and throughput (sequences/s) of the student,
the teacher and the individual teacher streams::

    python scripts/benchmark.py --T 64 --device cuda --batch 1
    python scripts/benchmark.py --ckpt runs/cakd_cc/best.pt
"""
from __future__ import annotations

import argparse

import _common  # noqa: F401
import torch

from cakd.metrics import count_parameters, gflops, throughput
from cakd.models import LFHARTeacher, Student
from cakd.utils import get_device, load_model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--classes", type=int, default=10)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--iters", type=int, default=100)
    a = p.parse_args()
    dev = get_device(a.device)
    if a.ckpt:
        m, ck = load_model(a.ckpt)
        models = {ck["kind"]: m}
    else:
        models = {f"student[{t}]": Student(a.classes, t) for t in ("fdlf", "jm", "fdlf_m")}
        models["teacher"] = LFHARTeacher(a.classes)
    for name, m in models.items():
        m = m.to(dev).eval()
        x = torch.randn(a.batch, 1, a.T, m.features.V, 3, device=dev)
        x[..., 2] = 1.0
        print(f"{name:>18s}: {count_parameters(m) / 1e6:6.2f} M params, {gflops(m, x):6.2f} GFLOPs/seq, "
              f"{throughput(m, x, iters=a.iters):8.1f} seq/s on {dev}")
        if isinstance(m, LFHARTeacher):
            for s, b in m.branches.items():
                print(f"{'  stream ' + s:>18s}: {count_parameters(b) / 1e6:6.2f} M params")


if __name__ == "__main__":
    main()
