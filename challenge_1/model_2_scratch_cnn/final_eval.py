"""
Final evaluation of the scratch-CNN method on the provided split files.

For every split file: train on its 2 x 50 training images ONLY, predict its
test images, and report accuracy, training time and inference time -- for
both the final method (ensemble + flip-TTA) and the fast single-model
alternative. Hyper-parameters are frozen here (chosen on dev splits only).

    python final_eval.py splits/*.npz                 # one or more files
    python final_eval.py splits/ --out results/final.json

Accepted split formats (auto-detected):
  * .npz / .pt / .pth / .pkl containing a dict with training/test images and
    labels under common names, e.g. x_train / y_train / x_test / y_test,
    train_images / train_labels, X_train, train_data / train_targets ...
    Images: NHWC or NCHW, 32x32x3; uint8, floats in [0, 1] or [0, 255], or
    already normalised with a known mean/std (undone automatically). Any other
    value range is an error rather than a silently wrong result.
  * the same dict holding *indices* instead of images (train_idx / test_idx,
    or train_indices / test_indices): indices are taken into the CIFAR-10
    training set for training and into the CIFAR-10 test set for testing.
  * the official COMP 433 split-NN.json files (train_indices / test_indices),
    e.g. `python final_eval.py "<COMP433 splits folder>/splits"`.
Labels may be the original CIFAR-10 ids; they are mapped to {0, 1}.
Test labels may be absent: predictions are still saved, accuracy is left blank.
If your files look different, call `run_split(xtr, ytr, xte, yte, cfg)` directly.

Outputs: results/final_eval.json (all numbers + hardware), results/final_eval.md
(tables for the report) and results/predictions/<split>_<method>.npz
(predicted labels `pred`, probabilities `prob`, label ids `classes`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fewshot_cnn as fc  # noqa: E402

# ----------------------------------------------------------------------------
# Frozen methods (selected on the development splits only; see RESULTS.md)
#   fast: 4-stage VGG (32-64-128-256 filters, BN), flip/shift/colour +
#         mixup/CutMix, SGD 400 epochs -- one model.
#   best: same network trained 800 epochs, 3-model ensemble + flip TTA.
# ----------------------------------------------------------------------------
from sweep import BEST, FAST  # noqa: E402

METHODS = {"best": BEST, "fast": FAST}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
_TRAIN_X = ("x_train", "train_x", "xtr", "X_train", "train_images", "train_imgs",
            "train_data", "images_train", "train")
_TRAIN_Y = ("y_train", "train_y", "ytr", "Y_train", "train_labels", "train_targets",
            "labels_train", "targets_train")
_TEST_X = ("x_test", "test_x", "xte", "X_test", "test_images", "test_imgs",
           "test_data", "images_test", "x_val", "val_images", "test")
_TEST_Y = ("y_test", "test_y", "yte", "Y_test", "test_labels", "test_targets",
           "labels_test", "targets_test", "y_val", "val_labels")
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
        with open(path, "rb") as f:      # only open pickle files you trust
            d = pickle.load(f)
        return {k: np.asarray(v) for k, v in d.items()}
    if ext == ".json":                   # official splits: integer index lists only
        with open(path) as f:
            d = json.load(f)
        return {k: np.asarray(v, dtype=np.int64) for k, v in d.items()
                if isinstance(v, list) and v and all(isinstance(i, int) for i in v)}
    raise ValueError(f"unsupported split file: {path}")


def _pick(d, names):
    lower = {k.lower(): k for k in d}
    for n in names:
        if n.lower() in lower:
            return d[lower[n.lower()]]
    return None


def load_split(path):
    d = _read(path)
    xtr, ytr, xte, yte = _pick(d, _TRAIN_X), _pick(d, _TRAIN_Y), _pick(d, _TEST_X), _pick(d, _TEST_Y)
    itr, ite = _pick(d, _TRAIN_IDX), _pick(d, _TEST_IDX)
    if xtr is not None and np.asarray(xtr).ndim == 1:      # indices under an image key
        itr, xtr = xtr, None
    if xte is not None and np.asarray(xte).ndim == 1:
        ite, xte = xte, None
    if xtr is None and itr is not None:
        cx, cy = fc.load_cifar10(train=True)
        itr = np.asarray(itr, dtype=np.int64)
        xtr, ytr = cx[itr], (cy[itr] if ytr is None else ytr)
    if xte is None and ite is not None:
        cx, cy = fc.load_cifar10(train=False)
        ite = np.asarray(ite, dtype=np.int64)
        xte, yte = cx[ite], (cy[ite] if yte is None else yte)
    missing = [n for n, v in [("train images", xtr), ("train labels", ytr),
                              ("test images", xte)] if v is None]
    if missing:
        raise KeyError(f"{path}: could not find {missing}; keys are {sorted(d)}")
    if yte is None:
        print(f"WARNING {path}: no test labels found (keys: {sorted(d)}); "
              "predictions will be saved without an accuracy", file=sys.stderr)
    return np.asarray(xtr), np.asarray(ytr), np.asarray(xte), (None if yte is None else np.asarray(yte))


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------

def run_split(xtr, ytr, xte, yte, cfg: fc.Config, seed: int = 0) -> dict:
    """Train on (xtr, ytr) only and predict xte. `yte` may be None (unlabelled
    test data), in which case `acc` is NaN."""
    classes = np.unique(ytr)
    assert len(classes) == 2, f"expected 2 classes, got {classes}"
    remap = {int(c): i for i, c in enumerate(classes)}
    ytr01 = np.array([remap[int(v)] for v in ytr])
    probs, t_train, t_inf = fc.fit_predict(cfg, xtr, ytr01, xte, seed=seed)
    probs = probs.numpy()
    pred01 = probs.argmax(1)
    acc = float("nan")
    if yte is not None:
        yte01 = np.array([remap[int(v)] for v in yte])
        acc = 100.0 * float((pred01 == yte01).mean())
    n_test = len(pred01)
    # train_s covers the whole fit (there is no separate feature extraction);
    # infer_s covers predicting every test image (incl. ensemble + flip-TTA).
    return dict(classes=[int(c) for c in classes], n_train=len(ytr), n_test=n_test,
                acc=acc, train_s=t_train, infer_s=t_inf,
                infer_ms_per_img=1000 * t_inf / n_test,
                pred=classes[pred01],            # predicted labels, in the file's label ids
                prob=probs)                      # [N, 2] class probabilities (columns = classes)


def save_predictions(r, split_file, method, out_dir):
    """Write one split's predictions to <out_dir>/<split>_<method>.npz."""
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(split_file))[0]
    path = os.path.join(out_dir, f"{stem}_{method}.npz")
    np.savez(path, pred=r["pred"], prob=r["prob"], classes=np.array(r["classes"]))
    return path


def hardware():
    import platform
    import subprocess
    cpu = platform.processor() or platform.machine()
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True).stdout.strip() or cpu
    except OSError:
        pass
    machine = ""
    try:   # e.g. "MacBook Pro" on macOS
        info = subprocess.run(["system_profiler", "SPHardwareDataType"],
                              capture_output=True, text=True, timeout=20).stdout
        machine = next((l.split(":", 1)[1].strip() for l in info.splitlines()
                        if l.strip().startswith("Model Name:")), "")
    except (OSError, subprocess.SubprocessError):
        pass
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)"
    return dict(machine=machine, laptop="book" in machine.lower(), cpu=cpu, gpu=gpu,
                torch=torch.__version__, threads=torch.get_num_threads(), os=platform.platform())


def mean_std(rs):
    """Accuracy over the labelled splits: (mean, std, number of labelled splits)."""
    a = np.array([r["acc"] for r in rs], dtype=float)
    a = a[~np.isnan(a)]
    return (a.mean(), a.std(), len(a)) if len(a) else (float("nan"), float("nan"), 0)


def write_markdown(out, hw, path):
    lines = ["| split | method | classes | test images | accuracy | train s | inference s | ms / image |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for m, rs in out.items():
        for r in rs:
            cls = " vs ".join(fc.CIFAR10_CLASSES[c] if 0 <= c < 10 else str(c) for c in r["classes"])
            lines.append(f"| {r['file']} | {m} | {cls} | {r['n_test']} | {'—' if np.isnan(r['acc']) else format(r['acc'], '.2f')} | "
                         f"{r['train_s']:.1f} | {r['infer_s']:.2f} | {r['infer_ms_per_img']:.3f} |")
    lines += ["", "| method | splits | accuracy (mean ± std across splits) | train s / split | ms / image |",
              "|---|---:|---:|---:|---:|"]
    for m, rs in out.items():
        mu, sd, n_lab = mean_std(rs)
        acc_cell = "—" if n_lab == 0 else f"{mu:.2f} ± {sd:.2f}"
        if 0 < n_lab < len(rs):
            acc_cell += f" ({n_lab} labelled)"
        lines.append(f"| {m} | {len(rs)} | {acc_cell} | "
                     f"{np.mean([r['train_s'] for r in rs]):.1f} | "
                     f"{np.mean([r['infer_ms_per_img'] for r in rs]):.3f} |")
    where = (f"{hw['machine']} laptop CPU" if hw.get("laptop") else
             f"{hw['machine']} CPU" if hw.get("machine") else "CPU")
    lines += ["", f"Timings were measured on a {where} ({hw['cpu']}), GPU: {hw['gpu']}, PyTorch {hw['torch']}, "
                  f"{hw['threads']} threads, {hw['os']}."]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="split files or directories")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "final_eval.json"))
    ap.add_argument("--pred-dir", default=os.path.join(HERE, "results", "predictions"))
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    files = []
    for p in args.paths:
        files += sorted(glob.glob(os.path.join(p, "*"))) if os.path.isdir(p) else [p]
    files = [f for f in files if os.path.splitext(f)[1].lower() in (".npz", ".pt", ".pth", ".pkl", ".pickle", ".json")]

    out = {m: [] for m in args.methods}
    for f in files:
        xtr, ytr, xte, yte = load_split(f)
        for m in args.methods:
            r = run_split(xtr, ytr, xte, yte, METHODS[m], seed=args.seed)
            r["file"] = os.path.basename(f)
            r["pred_file"] = os.path.relpath(save_predictions(r, f, m, args.pred_dir), HERE)
            r.pop("pred"), r.pop("prob")
            out[m].append(r)
            print(f"{os.path.basename(f):<30} {m:<6} acc {r['acc']:6.2f}%  "
                  f"train {r['train_s']:6.1f}s  infer {r['infer_s']*1000:7.1f}ms "
                  f"({r['infer_ms_per_img']:.3f} ms/img)", flush=True)

    print()
    for m in args.methods:
        mu, sd, n_lab = mean_std(out[m])
        tt = np.array([r["train_s"] for r in out[m]])
        ti = np.array([r["infer_ms_per_img"] for r in out[m]])
        print(f"{m:<6}: {mu:.2f} +/- {sd:.2f}% over {n_lab} labelled of {len(out[m])} splits | "
              f"train {tt.mean():.1f}s/split | inference {ti.mean():.3f} ms/img")
    hw = hardware()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    runs = {m: [{**r, "acc": None if np.isnan(r["acc"]) else r["acc"]} for r in rs]
            for m, rs in out.items()}
    with open(args.out, "w") as fh:
        json.dump({"configs": {m: METHODS[m].to_dict() for m in args.methods},
                   "runs": runs, "hardware": hw}, fh, indent=1)
    md = os.path.splitext(args.out)[0] + ".md"
    write_markdown(out, hw, md)
    print(f"saved {args.out}, {md} and predictions in {args.pred_dir}/")


if __name__ == "__main__":
    main()
