"""Configuration, seeding and checkpoint helpers."""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import yaml

from .features import DescriptorSelection
from .models import LFHARTeacher, Student

DEFAULTS: Dict[str, Any] = {
    "seed": 0,
    "out_dir": "runs/exp",
    "device": "auto",
    "data": {
        "store": "data/haruz.npz",
        "protocol": "cc",
        "test_values": [],
        "split_file": None,
        "val_frac": 0.1,
        "T": 64,
        "descriptors": None,          # JSON from scripts/select_descriptors.py (None -> defaults)
        "scale_norm": True,
        "num_workers": 4,
        "few_shot": 0,                # k sequences per class (0 = full training set)
    },
    "model": {
        "skeleton": "coco17",
        "channels": [64, 128, 256],
        "strides": [1, 2, 2],
        "t_kernel": 9,
        "dropout": 0.0,
        "student_input": "fdlf",      # fdlf | jm | fdlf_m
    },
    "train": {
        "epochs": 120,
        "batch_size": 64,
        "lr": 0.1,
        "momentum": 0.9,
        "nesterov": True,
        "weight_decay": 1.0e-4,
        "warmup_epochs": 0,
        "amp": True,
        "init": None,                 # checkpoint to initialise from (fine-tuning)
        "eval_every": 1,
    },
    "augment": {
        "rotation_deg": 15.0,
        "scale": [0.9, 1.1],
        "jitter_var": 0.01,
        "crop_min_ratio": 0.8,
    },
    "kd": {
        "mode": "cakd",               # none | vanilla | dkd | avg | fitnet | cakd
        "tau": 4.0,
        "gamma": 1.0,
        "eta": 1.0,
        "lambda1": 1.0,
        "lambda2": 0.5,
        "use_omega": True,
        "dkd_alpha": 1.0,
        "dkd_beta": 8.0,
    },
    "teacher": {
        "ckpt": None,
        "omega": None,                # JSON from scripts/compute_omega.py
        "aux_stream_loss": 1.0,       # teacher training: weight of per-stream CE
    },
}


def deep_update(base: Dict, upd: Dict) -> Dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _parse_value(s: str):
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def load_config(path: Optional[str] = None, overrides: Sequence[str] = ()) -> Dict[str, Any]:
    """YAML config merged over :data:`DEFAULTS`; ``overrides`` like ``kd.tau=2``."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = deep_update(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for ov in overrides:
        key, val = ov.split("=", 1)
        d = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = _parse_value(val)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_selection(cfg: Dict) -> DescriptorSelection:
    p = cfg["data"].get("descriptors")
    if p and Path(p).exists():
        return DescriptorSelection.load(p)
    return DescriptorSelection.default(cfg["model"]["skeleton"])


# --------------------------------------------------------------------------
# model construction and checkpoints
# --------------------------------------------------------------------------
def _arch(cfg: Dict) -> Dict:
    m = cfg["model"]
    return dict(channels=tuple(m["channels"]), strides=tuple(m["strides"]), t_kernel=m["t_kernel"],
                dropout=m["dropout"])


def build_student(cfg: Dict, num_classes: int, selection: DescriptorSelection,
                  num_person: int = 1, input_type: Optional[str] = None) -> Student:
    return Student(num_classes, input_type or cfg["model"]["student_input"], selection,
                   cfg["model"]["skeleton"], num_person=num_person, **_arch(cfg))


def build_teacher(cfg: Dict, num_classes: int, selection: DescriptorSelection,
                  num_person: int = 1) -> LFHARTeacher:
    return LFHARTeacher(num_classes, selection, cfg["model"]["skeleton"], num_person=num_person,
                        **_arch(cfg))


def save_checkpoint(path: str | Path, model: torch.nn.Module, cfg: Dict, kind: str,
                    classes: Sequence[str], num_person: int, extra: Optional[Dict] = None) -> None:
    sel = model.features.selection
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "kind": kind,
        "state_dict": model.state_dict(),
        "cfg": cfg,
        "classes": list(classes),
        "num_person": num_person,
        "input_type": getattr(model, "input_type", None),
        "selection": {"skeleton": sel.skeleton, "pairs": sel.pairs, "angles": sel.angles},
        **(extra or {}),
    }, path)


def load_model(path: str | Path, map_location="cpu"):
    """Rebuild a teacher or student from a checkpoint written by :func:`save_checkpoint`."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    s = ck["selection"]
    sel = DescriptorSelection(s["skeleton"], [tuple(p) for p in s["pairs"]], [tuple(a) for a in s["angles"]])
    C = len(ck["classes"])
    if ck["kind"] == "teacher":
        model = build_teacher(ck["cfg"], C, sel, ck["num_person"])
    else:
        model = build_student(ck["cfg"], C, sel, ck["num_person"], ck["input_type"])
    model.load_state_dict(ck["state_dict"])
    return model, ck


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
