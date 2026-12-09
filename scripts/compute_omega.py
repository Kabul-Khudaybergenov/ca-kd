"""Class weights omega_c (Eq. 3) from per-class validation accuracies of the
teacher (A^T_c) and of the student trained without KD (A^0_c)::

    python scripts/compute_omega.py -c configs/haruz_cc.yaml \
        --teacher runs/teacher_cc/best.pt --student runs/nokd_cc/best.pt --out runs/omega_cc.json
"""
from __future__ import annotations

import _common
import numpy as np

from cakd.engine import evaluate, make_loaders
from cakd.losses import class_weights
from cakd.utils import get_device, load_model, save_json


def main():
    p = _common.base_parser(__doc__)
    p.add_argument("--teacher", required=True)
    p.add_argument("--student", required=True, help="student trained without KD")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = _common.config_from_args(a)
    dev = get_device(cfg["device"])
    store, split = _common.load_store_and_split(cfg)
    val = make_loaders(cfg, store, split)["val"]
    C = len(store.classes)
    accs = {}
    for name, path in (("teacher", a.teacher), ("student", a.student)):
        m, _ = load_model(path, dev)
        accs[name] = np.array(evaluate(m.to(dev), val, dev, C)["per_class_acc"])
    eta = cfg["kd"]["eta"]
    omega = class_weights(accs["teacher"], accs["student"], eta)
    save_json({"classes": store.classes, "eta": eta, "acc_teacher": accs["teacher"],
               "acc_student": accs["student"], "omega": omega}, a.out)
    for c, t, s, w in zip(store.classes, accs["teacher"], accs["student"], omega):
        print(f"{c:>12s}  A^T={t:.3f}  A^0={s:.3f}  omega={w:.3f}")


if __name__ == "__main__":
    main()
