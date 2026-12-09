"""Train the five-stream LFHAR teacher (stream branches + class-wise fusion).

If you already have a trained LFHAR model, convert its weights into this layout
instead (``branches.<stream>.*`` and ``fusion.conv.weight`` of shape ``(C, 1, S)``)
and skip this step::

    python scripts/train_teacher.py -c configs/haruz_cc.yaml --set out_dir=runs/teacher_cc
"""
from __future__ import annotations

import _common
import torch

from cakd.engine import CSVLogger, make_loaders, make_optimizer, predict, train_teacher_epoch
from cakd.metrics import classification_report
from cakd.utils import build_teacher, get_device, load_selection, save_checkpoint, save_json, set_seed


def main():
    a = _common.base_parser(__doc__).parse_args()
    cfg = _common.config_from_args(a)
    set_seed(cfg["seed"])
    dev = get_device(cfg["device"])
    store, split = _common.load_store_and_split(cfg)
    loaders = make_loaders(cfg, store, split)
    C = len(store.classes)
    teacher = build_teacher(cfg, C, load_selection(cfg), store.num_person).to(dev)
    opt, sched = make_optimizer(teacher.parameters(), cfg, len(loaders["train"]))
    scaler = torch.amp.GradScaler(enabled=cfg["train"]["amp"] and dev.type == "cuda")
    out = cfg["out_dir"]
    log = CSVLogger(f"{out}/log.csv")
    best = -1.0
    for ep in range(cfg["train"]["epochs"]):
        loaders["train"].dataset.set_epoch(ep)
        tr = train_teacher_epoch(teacher, loaders["train"], opt, sched, scaler, dev,
                                 cfg["teacher"]["aux_stream_loss"], cfg["train"]["amp"])
        row = {"epoch": ep + 1, "lr": opt.param_groups[0]["lr"], **tr}
        if "val" in loaders and (ep + 1) % cfg["train"]["eval_every"] == 0:
            r = predict(teacher, loaders["val"], dev, return_streams=True)
            row["val_acc"] = float((r["y_pred"] == r["y_true"]).mean())
            for s, name in enumerate(teacher.streams):
                row[f"val_acc_{name}"] = float((r["stream_probs"][:, s].argmax(1) == r["y_true"]).mean())
            if row["val_acc"] > best:
                best = row["val_acc"]
                save_checkpoint(f"{out}/best.pt", teacher, cfg, "teacher", store.classes, store.num_person,
                                {"epoch": ep + 1, "val_acc": best})
        log.log(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    save_checkpoint(f"{out}/last.pt", teacher, cfg, "teacher", store.classes, store.num_person)
    if "test" in loaders:
        ck = torch.load(f"{out}/best.pt", map_location=dev, weights_only=False) if best >= 0 else None
        if ck:
            teacher.load_state_dict(ck["state_dict"])
        r = predict(teacher, loaders["test"], dev, return_streams=True)
        rep = classification_report(r["y_true"], r["y_pred"], C)
        rep["stream_acc"] = {n: float((r["stream_probs"][:, s].argmax(1) == r["y_true"]).mean())
                             for s, n in enumerate(teacher.streams)}
        rep["alpha"] = teacher.alpha().detach().cpu().numpy()
        rep["y_pred"] = r["y_pred"]
        save_json(rep, f"{out}/test_metrics.json")
        print(f"test acc {rep['accuracy']:.4f}  macro-F1 {rep['macro_f1']:.4f}  streams {rep['stream_acc']}")


if __name__ == "__main__":
    main()
