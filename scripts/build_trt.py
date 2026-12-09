"""Build a TensorRT engine (FP16 or INT8) from the exported ONNX model.

INT8 uses entropy calibration on 500 HARUZ sequences (normalised exactly as at
inference)::

    python scripts/build_trt.py --onnx export/student.onnx --precision fp16 --out export/student_fp16.engine
    python scripts/build_trt.py --onnx export/student.onnx --precision int8 --out export/student_int8.engine \
        -c configs/haruz_cc.yaml --calib-n 500

Requires the ``tensorrt`` Python package (10.x) and a CUDA GPU; ``trtexec`` can be
used instead for FP16 (see export_onnx.py).
"""
from __future__ import annotations

from pathlib import Path

import _common
import numpy as np


def calibration_batches(cfg: dict, n: int, batch: int, seed: int = 0):
    from cakd.data import SkeletonDataset
    store, split = _common.load_store_and_split(cfg)
    rng = np.random.default_rng(seed)
    idx = rng.choice(split["train"], min(n, len(split["train"])), replace=False)
    ds = SkeletonDataset(store, idx, cfg["data"]["T"], train=False, scale_norm=cfg["data"]["scale_norm"])
    xs = np.stack([ds[i][0].numpy() for i in range(len(ds))]).astype(np.float32)
    for s in range(0, len(xs) - batch + 1, batch):
        yield xs[s:s + batch]


def main():
    p = _common.base_parser(__doc__)
    p.add_argument("--onnx", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp16")
    p.add_argument("--calib-n", type=int, default=500)
    p.add_argument("--calib-batch", type=int, default=8)
    p.add_argument("--min-batch", type=int, default=1)
    p.add_argument("--opt-batch", type=int, default=8)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--workspace-gb", type=float, default=2.0)
    a = p.parse_args()
    cfg = _common.config_from_args(a)

    import tensorrt as trt
    import torch  # CUDA buffers for the calibrator

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(a.onnx).read_bytes()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(a.workspace_gb * (1 << 30)))
    inp = network.get_input(0)
    shape = list(inp.shape)[1:]
    prof = builder.create_optimization_profile()
    prof.set_shape(inp.name, [a.min_batch] + shape, [a.opt_batch] + shape, [a.max_batch] + shape)
    config.add_optimization_profile(prof)
    if a.precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if a.precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_calibration_profile(prof)

        class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self, batches, cache: Path):
                super().__init__()
                self.batches, self.cache, self.buf = iter(batches), cache, None

            def get_batch_size(self):
                return a.calib_batch

            def get_batch(self, names):
                try:
                    b = next(self.batches)
                except StopIteration:
                    return None
                self.buf = torch.from_numpy(b).cuda()
                return [int(self.buf.data_ptr())]

            def read_calibration_cache(self):
                return self.cache.read_bytes() if self.cache.exists() else None

            def write_calibration_cache(self, data):
                self.cache.write_bytes(bytes(data))

        cache = Path(a.out).with_suffix(".calib")
        config.int8_calibrator = EntropyCalibrator(
            calibration_batches(cfg, a.calib_n, a.calib_batch, cfg["seed"]), cache)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise SystemExit("engine build failed")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(engine)
    print(f"saved {a.precision} engine -> {a.out}")


if __name__ == "__main__":
    main()
