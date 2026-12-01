"""
Clean timing of the frozen methods: one method at a time, nothing else running.
Sweep timings can overlap with other work on the machine, so they are not used
for the report.

Inference is timed on 2000 images (the size of a 2-class CIFAR-10 test set).
Those are CIFAR-10 *training-set* images outside the split's training images;
the real test set is never touched and no accuracy is computed on them.

    python timing.py                       # default device
    FT_DEVICE=cpu python timing.py         # CPU only
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import finetune_vit as ft
from final_eval import hardware
from sweep import FINAL_METHODS, LP, TESTBED

# The final methods plus the frozen-head controls, for the trade-off discussion.
TIMED = {**FINAL_METHODS,
         "lp-small": LP.with_(model=ft.SMALL, lp_C=0.1),
         "lp-tiny": LP,
         "testbed": TESTBED}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=list(TIMED))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    x, y = ft.load_cifar10(True)
    out = {"hardware": hardware(), "runs": []}
    for name in args.methods:
        cfg = TIMED[name]
        # Warm-up run: the first use of a device includes one-off start-up cost.
        _, xtr, ytr, xva, _ = ft.dev_split(999, x, y)
        ft.fit_predict(cfg.with_(epochs=min(cfg.epochs, 2), ensemble=1), xtr, ytr, xva[:100])
        for seed in args.seeds:
            classes, tr, _ = ft.split_indices(y, seed)
            _, xtr, ytr, _, _ = ft.dev_split(seed, x, y)
            pool = np.setdiff1d(np.flatnonzero(np.isin(y, classes)), tr)
            xinf = x[np.random.RandomState(seed).choice(pool, 2000, replace=False)]
            _, t_train, t_inf, infos = ft.fit_predict(cfg, xtr, ytr, xinf, seed)
            out["runs"].append(dict(method=name, seed=seed, train_s=t_train, infer_s_2000=t_inf,
                                    infer_ms_per_img=t_inf / 2, n_trainable=infos[0]["n_trainable"]))
            print(f"{name:<12} seed {seed}: train {t_train:6.1f}s | inference on 2000 images "
                  f"{t_inf:6.2f}s ({t_inf / 2:.2f} ms/img)", flush=True)
    path = args.out or os.path.join(ft.HERE, "results", f"timing_{ft.DEVICE.type}.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
