"""Shared CLI helpers for the scripts (adds the repository root to ``sys.path``)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cakd.data import SequenceStore, make_split  # noqa: E402
from cakd.utils import load_config  # noqa: E402


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", "-c", default=None, help="YAML config (merged over cakd.utils.DEFAULTS)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL",
                   help="config overrides, e.g. kd.tau=2 train.epochs=10")
    return p


def config_from_args(args) -> dict:
    return load_config(args.config, args.set)


def load_store_and_split(cfg: dict):
    d = cfg["data"]
    store = SequenceStore.load(d["store"])
    split = make_split(store, d["protocol"], d.get("test_values", []), d["val_frac"], cfg["seed"],
                       d.get("split_file"))
    return store, split
