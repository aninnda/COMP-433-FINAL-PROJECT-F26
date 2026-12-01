"""
Clean (single-process) timing of the frozen methods.

Sweep timings are measured with 8 jobs sharing the CPU, so they are inflated.
This script trains each method alone on a few dev splits and times inference
on 2000 images (the size of a 2-class CIFAR-10 test set). Inference images are
CIFAR-10 *training-set* images outside the split's training images -- the
real test set is never touched.

    python timing.py --seeds 0 1 2 [--threads N]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fewshot_cnn as fc  # noqa: E402
from sweep import BEST, FAST  # noqa: E402


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "timing.json"))
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    x, y = fc.load_cifar10(True)
    out = {"cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
           "threads": torch.get_num_threads(), "runs": []}
    for seed in args.seeds:
        classes, tr, va = fc.split_indices(y, seed)
        _, xtr, ytr, _, _ = fc.dev_split(seed, x, y)
        pool = np.setdiff1d(np.flatnonzero(np.isin(y, classes)), tr)
        xinf = fc.to_tensor(x[np.random.RandomState(seed).choice(pool, 2000, replace=False)])
        for name, cfg in [("fast", FAST), ("best", BEST)]:
            models, t_train = fc.fit(cfg, xtr, ytr, seed)
            fc.predict_proba(models, xinf[:100], cfg.tta)          # warm-up
            t0 = time.perf_counter()
            fc.predict_proba(models, xinf, cfg.tta)
            t_inf = time.perf_counter() - t0
            r = dict(seed=seed, method=name, train_s=t_train, infer_s_2000=t_inf,
                     infer_ms_per_img=1000 * t_inf / 2000, params=fc.count_params(models[0]),
                     n_models=len(models))
            out["runs"].append(r)
            print(f"seed {seed} {name:<5}: train {t_train:6.1f}s | inference on 2000 imgs "
                  f"{t_inf:5.2f}s ({r['infer_ms_per_img']:.3f} ms/img)", flush=True)
    for name in ("fast", "best"):
        rs = [r for r in out["runs"] if r["method"] == name]
        print(f"{name:<5}: train {np.mean([r['train_s'] for r in rs]):.1f}s/split, "
              f"inference {np.mean([r['infer_ms_per_img'] for r in rs]):.3f} ms/img "
              f"(threads={out['threads']})")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
