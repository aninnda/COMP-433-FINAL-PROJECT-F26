"""
Final evaluation of the fine-tuned ViT on the provided split files.

For every split file: fine-tune on its 2 x 50 training images ONLY, predict
its test images, and report accuracy, training time and inference time for the
frozen methods (chosen on dev splits only; `FINAL_METHODS` in sweep.py).

    python final_eval.py splits/*.npz            # one or more files / folders
    python final_eval.py splits/ --methods best fast

Accepted split formats (auto-detected), same as Challenge 1:
  * .npz / .pt / .pth / .pkl with training/test images and labels under common
    names (x_train / y_train / x_test / y_test, train_images / train_labels,
    ...). Images NHWC or NCHW, 32x32x3; uint8, floats in [0, 1] or [0, 255], or
    already normalised with a known mean/std (undone automatically). Any other
    value range is an error rather than a silently wrong result.
  * the same dict holding *indices* (train_idx / test_idx, ...): taken into the
    CIFAR-10 training set for training and the CIFAR-10 test set for testing.
  * the official COMP 433 split-NN.json files (train_indices / test_indices),
    e.g. `python final_eval.py "<COMP433 splits folder>/splits"`.
Labels may be the original CIFAR-10 ids; they are mapped to {0, 1}. Test labels
may be absent: predictions are saved and accuracy is left blank.

Outputs: results/final_eval.json, results/final_eval.md (tables for the report)
and results/predictions/<split>_<method>.npz (`pred`, `prob`, `classes`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import platform
import subprocess
import sys

import numpy as np
import torch

import finetune_vit as ft
from sweep import FINAL_METHODS

HERE = ft.HERE
_TRAIN_X = ("x_train", "train_x", "xtr", "train_images", "train_imgs", "train_data", "images_train", "train")
_TRAIN_Y = ("y_train", "train_y", "ytr", "train_labels", "train_targets", "labels_train", "targets_train")
_TEST_X = ("x_test", "test_x", "xte", "test_images", "test_imgs", "test_data", "images_test",
           "x_val", "val_images", "test")
_TEST_Y = ("y_test", "test_y", "yte", "test_labels", "test_targets", "labels_test", "targets_test",
           "y_val", "val_labels")
_TRAIN_IDX = ("train_idx", "train_indices", "train_ids", "idx_train")
_TEST_IDX = ("test_idx", "test_indices", "test_ids", "idx_test", "val_idx", "val_indices")


def _read(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}
    if ext in (".pt", ".pth"):
        d = torch.load(path, map_location="cpu", weights_only=True)
        return {k: (v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)) for k, v in d.items()}
    if ext in (".pkl", ".pickle"):
        with open(path, "rb") as f:          # only open pickle files you trust
            return {k: np.asarray(v) for k, v in pickle.load(f).items()}
    if ext == ".json":                       # official splits: integer index lists only
        with open(path) as f:
            d = json.load(f)
        return {k: np.asarray(v, dtype=np.int64) for k, v in d.items()
                if isinstance(v, list) and v and all(isinstance(i, int) for i in v)}
    raise ValueError(f"unsupported split file: {path}")


def _pick(d, names):
    lower = {k.lower(): k for k in d}
    return next((d[lower[n]] for n in names if n in lower), None)


# Normalisations a split file may already have applied (per-channel mean, std).
_KNOWN_NORMS = (((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),      # the testbed's
                ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
                ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                ((0.4914, 0.4822, 0.4465), (0.229, 0.224, 0.225)),
                ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))


def undo_normalisation(x):
    """Pixels 0-255 if one known mean/std maps every value to an integer, else None."""
    for mean, std in _KNOWN_NORMS:
        p = (x.astype(np.float64) * np.array(std) + np.array(mean)) * 255.0
        q = np.round(p)
        if q.min() >= 0 and q.max() <= 255 and np.abs(p - q).max() < 0.05:
            return q
    return None


def as_uint8(x) -> np.ndarray:
    """Any accepted image array -> uint8 NHWC."""
    x = np.asarray(x)
    if x.ndim == 4 and x.shape[1] == 3 and x.shape[-1] != 3:
        x = x.transpose(0, 2, 3, 1)
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError(f"expected [N,32,32,3] or [N,3,32,32] images, got {x.shape}")
    if x.dtype == np.uint8:
        return x
    lo, hi = float(x.min()), float(x.max())
    if np.issubdtype(x.dtype, np.floating) and lo >= 0 and hi <= 1.0:
        x = x * 255.0
    elif lo < 0 and (u := undo_normalisation(x)) is not None:
        x = u
    elif not (lo >= 0 and 2 < hi <= 255):
        raise ValueError(f"cannot interpret image values in [{lo:.3f}, {hi:.3f}]: expected uint8, "
                         "[0, 1], [0, 255] or normalised with a known mean/std (see _KNOWN_NORMS).")
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def load_split(path):
    d = _read(path)
    xtr, ytr, xte, yte = (_pick(d, n) for n in (_TRAIN_X, _TRAIN_Y, _TEST_X, _TEST_Y))
    itr, ite = _pick(d, _TRAIN_IDX), _pick(d, _TEST_IDX)
    if xtr is not None and np.asarray(xtr).ndim == 1:
        itr, xtr = xtr, None
    if xte is not None and np.asarray(xte).ndim == 1:
        ite, xte = xte, None
    if xtr is None and itr is not None:
        cx, cy = ft.load_cifar10(True)
        itr = np.asarray(itr, dtype=np.int64)
        xtr, ytr = cx[itr], (cy[itr] if ytr is None else ytr)
    if xte is None and ite is not None:
        cx, cy = ft.load_cifar10(False)
        ite = np.asarray(ite, dtype=np.int64)
        xte, yte = cx[ite], (cy[ite] if yte is None else yte)
    missing = [n for n, v in [("train images", xtr), ("train labels", ytr), ("test images", xte)] if v is None]
    if missing:
        raise KeyError(f"{path}: could not find {missing}; keys are {sorted(d)}")
    if yte is None:
        print(f"WARNING {path}: no test labels; predictions will be saved without an accuracy", file=sys.stderr)
    return as_uint8(xtr), np.asarray(ytr).astype(np.int64), as_uint8(xte), \
        (None if yte is None else np.asarray(yte).astype(np.int64))


def run_split(xtr, ytr, xte, yte, cfg, seed=0):
    classes = np.unique(ytr)
    assert len(classes) == 2, f"expected 2 classes, got {classes}"
    remap = {int(c): i for i, c in enumerate(classes)}
    probs, t_train, t_inf, infos = ft.fit_predict(cfg, xtr, np.array([remap[int(v)] for v in ytr]), xte, seed)
    probs = probs.numpy()
    pred = probs.argmax(1)
    acc = (float("nan") if yte is None else
           100.0 * float((pred == np.array([remap[int(v)] for v in yte])).mean()))
    n = len(pred)
    return dict(classes=[int(c) for c in classes], n_train=len(ytr), n_test=n, acc=acc, train_s=t_train,
                infer_s=t_inf, infer_ms_per_img=1000 * t_inf / n, pred=classes[pred], prob=probs)


def hardware():
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True).stdout.strip() or cpu
    accel = {"cuda": lambda: torch.cuda.get_device_name(0), "mps": lambda: f"{cpu} GPU (MPS)",
             "cpu": lambda: "none (CPU only)"}[ft.DEVICE.type]()
    return dict(cpu=cpu, accelerator=accel, device=str(ft.DEVICE), torch=torch.__version__,
                os=platform.platform())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="split files or directories")
    ap.add_argument("--methods", nargs="+", default=list(FINAL_METHODS), choices=list(FINAL_METHODS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "final_eval.json"))
    ap.add_argument("--pred-dir", default=os.path.join(HERE, "results", "predictions"))
    args = ap.parse_args()
    files = []
    for p in args.paths:
        files += sorted(glob.glob(os.path.join(p, "*"))) if os.path.isdir(p) else [p]
    files = [f for f in files if os.path.splitext(f)[1].lower() in (".npz", ".pt", ".pth", ".pkl", ".pickle", ".json")]
    if not files:
        sys.exit("no split files found")

    # One unrecorded run, so the first split is not charged for GPU start-up.
    x, y = load_split(files[0])[:2]
    for m in args.methods:
        ft.fit_predict(FINAL_METHODS[m].with_(epochs=min(1, FINAL_METHODS[m].epochs), ensemble=1),
                       x, (y == y.max()).astype(np.int64), x, 0)

    runs = {m: [] for m in args.methods}
    os.makedirs(args.pred_dir, exist_ok=True)
    for f in files:
        xtr, ytr, xte, yte = load_split(f)
        for m in args.methods:
            r = run_split(xtr, ytr, xte, yte, FINAL_METHODS[m], args.seed)
            r["file"] = os.path.basename(f)
            stem = os.path.splitext(r["file"])[0]
            np.savez(os.path.join(args.pred_dir, f"{stem}_{m}.npz"), pred=r.pop("pred"),
                     prob=r.pop("prob"), classes=np.array(r["classes"]))
            runs[m].append(r)
            print(f"{r['file']:<30} {m:<8} acc {r['acc']:6.2f}%  train {r['train_s']:6.1f}s  "
                  f"infer {r['infer_s']:5.2f}s ({r['infer_ms_per_img']:.2f} ms/img)", flush=True)

    hw = hardware()
    lines = ["| split | method | classes | test images | accuracy | train s | inference s | ms / image |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for m, rs in runs.items():
        for r in rs:
            cls = " vs ".join(ft.CIFAR10_CLASSES[c] if 0 <= c < 10 else str(c) for c in r["classes"])
            acc = "—" if np.isnan(r["acc"]) else f"{r['acc']:.2f}"
            lines.append(f"| {r['file']} | {m} | {cls} | {r['n_test']} | {acc} | {r['train_s']:.1f} | "
                         f"{r['infer_s']:.2f} | {r['infer_ms_per_img']:.2f} |")
    lines += ["", "| method | labelled splits | accuracy (mean ± std across splits) | train s / split | ms / image |",
              "|---|---:|---:|---:|---:|"]
    for m, rs in runs.items():
        a = np.array([r["acc"] for r in rs], dtype=float)
        a = a[~np.isnan(a)]
        acc = f"{a.mean():.2f} ± {a.std():.2f}" if len(a) else "—"
        lines.append(f"| {m} | {len(a)} of {len(rs)} | {acc} | {np.mean([r['train_s'] for r in rs]):.1f} | "
                     f"{np.mean([r['infer_ms_per_img'] for r in rs]):.2f} |")
    lines += ["", f"Device: {hw['accelerator']}; CPU {hw['cpu']}; PyTorch {hw['torch']}; {hw['os']}. "
                  "Training time covers everything from raw images to the fitted model; the checkpoint is "
                  "already in memory. Inference time includes resizing to 224x224."]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    md = os.path.splitext(args.out)[0] + ".md"
    with open(md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(args.out, "w") as fh:
        json.dump({"configs": {m: FINAL_METHODS[m].to_dict() for m in args.methods}, "hardware": hw,
                   "runs": {m: [{**r, "acc": None if np.isnan(r["acc"]) else r["acc"]} for r in rs]
                            for m, rs in runs.items()}}, fh, indent=1)
    print("\n".join(lines[-(len(runs) + 5):]))
    print(f"saved {args.out}, {md} and predictions in {args.pred_dir}/")


if __name__ == "__main__":
    main()
