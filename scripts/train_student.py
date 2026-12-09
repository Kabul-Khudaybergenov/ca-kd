"""Train the single-stream student, with or without distillation (Algorithm 1).

``kd.mode``: none | vanilla | dkd | avg | fitnet | cakd ::

    # 1) student without KD (also gives A^0_c for omega)
    python scripts/train_student.py -c configs/haruz_cc.yaml --set kd.mode=none out_dir=runs/nokd_cc
    # 2) omega from the validation accuracies of the teacher and the no-KD student
    python scripts/compute_omega.py -c configs/haruz_cc.yaml --teacher runs/teacher_cc/best.pt \
        --student runs/nokd_cc/best.pt --out runs/omega_cc.json
    # 3) CA-KD
    python scripts/train_student.py -c configs/haruz_cc.yaml --set kd.mode=cakd \
        teacher.ckpt=runs/teacher_cc/best.pt teacher.omega=runs/omega_cc.json out_dir=runs/cakd_cc

Few-shot fine-tuning (NTU->HARUZ): ``--set data.few_shot=10 train.init=runs/ntu_student/best.pt``.
"""
from __future__ import annotations

import json
from pathlib import Path

import _common
import torch

from cakd.engine import CSVLogger, evaluate, make_loaders, make_optimizer, train_student_epoch
from cakd.losses import DistillationLoss, KDConfig
from cakd.models import ProjectionHead
from cakd.utils import (build_student, get_device, load_model, load_selection, save_checkpoint, save_json,
                        set_seed)


def main():
    a = _common.base_parser(__doc__).parse_args()
    cfg = _common.config_from_args(a)
    set_seed(cfg["seed"])
    dev = get_device(cfg["device"])
    store, split = _common.load_store_and_split(cfg)
    loaders = make_loaders(cfg, store, split)
    C = len(store.classes)
    k = cfg["kd"]
    kd_cfg = KDConfig(k["mode"], k["tau"], k["gamma"], k["lambda1"], k["lambda2"], k["use_omega"],
                      k["dkd_alpha"], k["dkd_beta"])

    # ---- frozen teacher (its descriptor selection is reused by the student)
    teacher, selection = None, load_selection(cfg)
    if kd_cfg.mode != "none":
        if not cfg["teacher"]["ckpt"]:
            raise SystemExit("kd.mode != none requires teacher.ckpt")
        teacher, _ = load_model(cfg["teacher"]["ckpt"], dev)
        teacher.to(dev).eval().requires_grad_(False)
        selection = teacher.features.selection

    omega = None
    if kd_cfg.mode == "cakd" and kd_cfg.use_omega:
        if cfg["teacher"]["omega"]:
            omega = torch.tensor(json.loads(Path(cfg["teacher"]["omega"]).read_text())["omega"])
        else:
            print("warning: teacher.omega not set -> omega_c = 1 for all classes")
    loss_fn = DistillationLoss(kd_cfg, omega).to(dev)

    # ---- student (+ psi)
    student = build_student(cfg, C, selection, store.num_person).to(dev)
    if cfg["train"]["init"]:
        init, _ = load_model(cfg["train"]["init"])
        sd = {kk: v for kk, v in init.state_dict().items()
              if kk in student.state_dict() and v.shape == student.state_dict()[kk].shape}
        missing = student.load_state_dict(sd, strict=False)
        print(f"initialised from {cfg['train']['init']} (not loaded: {missing.missing_keys})")
    psi = None
    params = list(student.parameters())
    if loss_fn.uses_features:
        psi = ProjectionHead(student.embed_dim, teacher.embed_dim).to(dev)
        params += list(psi.parameters())
    opt, sched = make_optimizer(params, cfg, len(loaders["train"]))
    scaler = torch.amp.GradScaler(enabled=cfg["train"]["amp"] and dev.type == "cuda")

    out = cfg["out_dir"]
    log = CSVLogger(f"{out}/log.csv")
    best = -1.0
    for ep in range(cfg["train"]["epochs"]):
        loaders["train"].dataset.set_epoch(ep)
        tr = train_student_epoch(student, psi, teacher, loss_fn, loaders["train"], opt, sched, scaler, dev,
                                 cfg["train"]["amp"])
        row = {"epoch": ep + 1, "lr": opt.param_groups[0]["lr"], **tr}
        if "val" in loaders and (ep + 1) % cfg["train"]["eval_every"] == 0:
            rep = evaluate(student, loaders["val"], dev, C)
            row.update(val_acc=rep["accuracy"], val_f1=rep["macro_f1"])
            if rep["accuracy"] > best:
                best = rep["accuracy"]
                save_checkpoint(f"{out}/best.pt", student, cfg, "student", store.classes, store.num_person,
                                {"epoch": ep + 1, "val_acc": best})
        log.log(row)
        print(" ".join(f"{kk}={v:.4f}" if isinstance(v, float) else f"{kk}={v}" for kk, v in row.items()))
    # psi is discarded: only the student is saved
    save_checkpoint(f"{out}/last.pt", student, cfg, "student", store.classes, store.num_person)
    if "test" in loaders:
        if best >= 0:
            student.load_state_dict(torch.load(f"{out}/best.pt", map_location=dev, weights_only=False)["state_dict"])
        rep = evaluate(student, loaders["test"], dev, C)
        save_json(rep, f"{out}/test_metrics.json")
        print(f"test acc {rep['accuracy']:.4f}  macro-F1 {rep['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
