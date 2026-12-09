"""Select the JDLF pairs (P) and LALF angle triplets (U) by their variation
score on the training split (once per dataset)::

    python scripts/select_descriptors.py -c configs/haruz_cc.yaml --out data/descriptors_haruz.json
"""
from __future__ import annotations

import _common
import numpy as np

from cakd.data import resample
from cakd.features import normalize_skeleton, select_descriptors
from cakd.graph import get_skeleton


def main():
    p = _common.base_parser(__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--P", type=int, default=32)
    p.add_argument("--U", type=int, default=14)
    p.add_argument("--max-seqs", type=int, default=5000)
    a = p.parse_args()
    cfg = _common.config_from_args(a)
    store, split = _common.load_store_and_split(cfg)
    skel = get_skeleton(store.skeleton)
    rng = np.random.default_rng(cfg["seed"])
    idx = split["train"]
    if len(idx) > a.max_seqs:
        idx = rng.choice(idx, a.max_seqs, replace=False)

    def seqs():
        for i in idx:
            s = resample(store.sequence(i), cfg["data"]["T"])              # T,M,V,3
            for m in range(s.shape[1]):
                if (s[:, m, :, 2] > 0).any():
                    yield normalize_skeleton(s[:, m], skel, cfg["data"]["scale_norm"])

    sel, scores = select_descriptors(seqs(), store.skeleton, a.P, a.U)
    sel.save(a.out)
    print(f"saved {len(sel.pairs)} pairs and {len(sel.angles)} angles -> {a.out}")
    names = skel.joint_names
    print("pairs :", ", ".join(f"{names[u]}-{names[v]}" for u, v in sel.pairs))
    print("angles:", ", ".join(f"{names[x]}/{names[b]}/{names[c]}" for x, b, c in sel.angles))


if __name__ == "__main__":
    main()
