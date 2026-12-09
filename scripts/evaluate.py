"""Evaluate a checkpoint on the test split: accuracy, macro-F1, per-class F1,
optional robustness suite (Section 6.4) and McNemar's test against another model::

    python scripts/evaluate.py -c configs/haruz_cc.yaml --ckpt runs/cakd_cc/best.pt --robustness
    python scripts/evaluate.py -c configs/haruz_cc.yaml --ckpt runs/cakd_cc/best.pt \
        --compare runs/nokd_cc/best.pt --out runs/cakd_cc/eval.json
"""
from __future__ import annotations

import _common

from cakd.engine import evaluate, make_loaders
from cakd.metrics import mcnemar
from cakd.robustness import ROBUSTNESS_SUITE, parse_corruption
from cakd.utils import get_device, load_model, save_json


def main():
    p = _common.base_parser(__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--corruption", default=None, help="e.g. noise:0.02, occlusion:0.3, drop:0.5")
    p.add_argument("--robustness", action="store_true", help="run the whole corruption suite")
    p.add_argument("--compare", default=None, help="second checkpoint for McNemar's test")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    cfg = _common.config_from_args(a)
    dev = get_device(cfg["device"])
    store, split = _common.load_store_and_split(cfg)
    C = len(store.classes)
    model, ck = load_model(a.ckpt, dev)
    model.to(dev)
    other = load_model(a.compare, dev)[0].to(dev) if a.compare else None

    specs = ROBUSTNESS_SUITE if a.robustness else (a.corruption or "clean",)
    results = {}
    for spec in specs:
        loader = make_loaders(cfg, store, split, parse_corruption(spec))[a.split]
        rep = evaluate(model, loader, dev, C)
        line = f"{spec:>14s}: acc {rep['accuracy'] * 100:6.2f}  macro-F1 {rep['macro_f1'] * 100:6.2f}"
        if other is not None:
            rep_o = evaluate(other, loader, dev, C)
            rep["compare"] = {"ckpt": a.compare, "accuracy": rep_o["accuracy"],
                              "mcnemar": mcnemar(rep["y_true"], rep["y_pred"], rep_o["y_pred"])}
            line += f"  | other {rep_o['accuracy'] * 100:6.2f}  p={rep['compare']['mcnemar']['p_value']:.3g}"
        print(line)
        results[spec] = rep
    if a.robustness and "clean" in results:
        clean = results["clean"]["accuracy"]
        print("relative drop vs clean: " + ", ".join(
            f"{s} {100 * (clean - r['accuracy']):.2f} pp" for s, r in results.items() if s != "clean"))
    per_class = results[specs[0]]["per_class_f1"]
    print("per-class F1: " + ", ".join(f"{c} {f * 100:.1f}" for c, f in zip(store.classes, per_class)))
    if a.out:
        save_json({"ckpt": a.ckpt, "classes": store.classes, "results": results}, a.out)


if __name__ == "__main__":
    main()
