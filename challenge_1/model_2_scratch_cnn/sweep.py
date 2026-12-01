"""
Hyper-parameter sweep for the scratch CNN on the *development* splits.

Every (config, seed) run trains on the testbed's 100 training images for that
seed and is scored on the 700 held-out dev images (never trained on).
Results are appended to results/dev_runs.jsonl; finished runs are skipped,
so the sweep can be stopped and resumed.

    python sweep.py --stage arch --seeds 0-9          # run a stage
    python sweep.py --summary                         # print all tables
    python sweep.py --summary --stage arch            # one stage

Comparisons inside a stage are *paired*: every config sees exactly the same
seeds (class pairs and training images), and the summary reports the mean
per-seed difference to the stage's reference config with its standard error.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "dev_runs.jsonl")
sys.path.insert(0, HERE)

import fewshot_cnn as fc  # noqa: E402

C = fc.Config

# ----------------------------------------------------------------------------
# Stages. Each is a list of (name, Config); the FIRST entry is the reference
# that the other configs in the stage are compared against.
# Stages build on each other (coordinate descent): the winner of one stage
# becomes the base of the next.
# ----------------------------------------------------------------------------
BASE = C()   # resnet w32 d1, BN, SGD lr .05 wd 5e-4, 200 ep, flip + shift 4

# The testbed's scratch ViT (run by vit_baseline.py), used as a reference.
VIT_CFG = {"model": "testbed-vit", "epochs": 100, "lr": 3e-4, "wd": 0.01, "batch_size": 32}


def stages() -> dict[str, list[tuple[str, fc.Config]]]:
    S = {}
    b = BASE
    # 1) Architecture family, filter counts and depth.
    S["arch"] = [
        ("resnet-w32-d1", b),
        ("resnet-w16-d1", b.with_(width=16)),
        ("resnet-w64-d1", b.with_(width=64)),
        ("resnet-w16-d3", b.with_(width=16, depth=3)),      # ResNet-20
        ("resnet-w32-d2", b.with_(depth=2)),
        ("vgg-w16-d2", b.with_(arch="vgg", width=16, depth=2)),
        ("vgg-w32-d1", b.with_(arch="vgg", width=32, depth=1)),
        ("vgg-w32-d2", b.with_(arch="vgg", width=32, depth=2)),
        ("vgg-w64-d2", b.with_(arch="vgg", width=64, depth=2)),
        ("dws-w32-d2", b.with_(arch="dws", width=32, depth=2)),
        ("dws-w64-d2", b.with_(arch="dws", width=64, depth=2)),
    ]

    # Winner of "arch": a 3-conv VGG (32-64-128 filters, max-pooling). It
    # matched the wider/deeper VGGs and trains ~8x faster. From here on,
    # stages are scored on 20 dev seeds (0-19).
    v = BASE.with_(arch="vgg", width=32, depth=1)

    # 2) Normalisation layer. Every option is run at both learning rates so that
    #    none of them is judged only at the rate that suits BatchNorm. (The
    #    "bn-lr.01" and "gn-lr.01" rows were added after FAST/BEST were frozen.)
    S["norm"] = [
        ("vgg32-bn", v),
        ("vgg32-bn-lr.01", v.with_(lr=0.01)),
        ("vgg32-gn", v.with_(norm="gn")),
        ("vgg32-gn-lr.01", v.with_(norm="gn", lr=0.01)),
        ("vgg32-none", v.with_(norm="none")),
        ("vgg32-none-lr.01", v.with_(norm="none", lr=0.01)),
    ]
    # 3) Filter counts / number of stages around the winner.
    S["shape"] = [
        ("vgg32-bn", v),
        ("vgg16-d1", v.with_(width=16)),
        ("vgg64-d1", v.with_(width=64)),
        ("vgg32-d1-4stages", v.with_(stages=4)),
        ("vgg16-d1-4stages", v.with_(width=16, stages=4)),
    ]
    # BN wins at either learning rate (GN -2.6 and none -1.5 at their better one);
    # width/stages are within noise, so
    # keep the cheap 3-stage vgg32 and revisit capacity with the final recipe.

    # 4) Augmentation (reference = flip + 4px shift with reflection padding).
    S["aug"] = [
        ("flip+shift4", v),
        ("no-aug", v.with_(flip=False, shift=0)),
        ("flip-only", v.with_(shift=0)),
        ("flip+shift2", v.with_(shift=2)),
        ("flip+shift4-zeropad", v.with_(pad_mode="zeros")),
        ("+scale.15-rot10", v.with_(scale=0.15, rotate=10)),
        ("+color.3", v.with_(color=0.3)),
        ("+cutout8", v.with_(cutout=8)),
        ("+cutout12", v.with_(cutout=12)),
        ("+mixup.4", v.with_(mixup=0.4)),
        ("+cutmix1", v.with_(cutmix=1.0)),
        ("+mixup.4+cutmix1", v.with_(mixup=0.4, cutmix=1.0)),
    ]
    # Colour jitter (+1.0) and mixup/CutMix (+1.1, 17/20 wins) help; cutout ~0;
    # zoom/rotation and zero padding hurt. Next: do the helpful ones stack?

    # 5) Combining augmentations (+ longer training for the stronger mix).
    m = v.with_(mixup=0.4, cutmix=1.0)
    S["aug2"] = [
        ("mix", m),
        ("mix+color.3", m.with_(color=0.3)),
        ("mix+color.5", m.with_(color=0.5)),
        ("mixup.4+color.3", v.with_(mixup=0.4, color=0.3)),
        ("mix(a=1)+color.3", m.with_(mixup=1.0, color=0.3)),
        ("mix+color.3-400ep", m.with_(color=0.3, epochs=400)),
    ]
    # Colour + mix stack (+0.95, 16/20) and the stronger recipe benefits from
    # longer training (400 ep: +1.7 vs "mix", 18/20).
    o = m.with_(color=0.3, epochs=400)

    # 6) Explicit regularisation on top of the augmentation recipe.
    S["reg"] = [
        ("recipe-400ep", o),
        ("wd5e-5", o.with_(wd=5e-5)),
        ("wd2e-3", o.with_(wd=2e-3)),
        ("wd5e-3", o.with_(wd=5e-3)),
        ("dropout.3", o.with_(drop=0.3)),
        ("label-smooth.1", o.with_(label_smoothing=0.1)),
        ("ema.995", o.with_(ema=0.995)),
    ]
    # 7) Optimisation: schedule length, learning rate, optimiser, batch size.
    S["opt"] = [
        ("recipe-400ep", o),
        ("800ep", o.with_(epochs=800)),
        ("lr.02", o.with_(lr=0.02)),
        ("lr.1", o.with_(lr=0.1)),
        ("adamw-2e-3-wd.05", o.with_(opt="adamw", lr=2e-3, wd=0.05)),
        ("bs10", o.with_(batch_size=10)),
        ("bs50", o.with_(batch_size=50)),
    ]
    # 8) Capacity re-check under the strong recipe.
    S["cap"] = [
        ("recipe-400ep", o),
        ("vgg64-d1", o.with_(width=64)),
        ("vgg32-d2", o.with_(depth=2)),
        ("vgg32-4stages", o.with_(stages=4)),
        ("resnet32-d1", o.with_(arch="resnet")),
    ]
    # Capacity/steps matter, explicit regularisation does not: 4 stages +1.1,
    # depth 2 +1.0 (19/20), 800 ep +0.8, batch 10 +0.5; wd/dropout/label
    # smoothing/EMA/AdamW ~0 or worse; ResNet -2.1 (1/20).

    # 9) Do the capacity / step gains stack? Reference = best single change.
    q = o.with_(stages=4)
    S["combo"] = [
        ("4st", q),
        ("4st-bs10", q.with_(batch_size=10)),
        ("4st-800ep", q.with_(epochs=800)),
        ("4st-bs10-800ep", q.with_(batch_size=10, epochs=800)),
        ("4st-d2-bs10", q.with_(depth=2, batch_size=10)),
        ("3st-d2-bs10", o.with_(depth=2, batch_size=10)),
    ]
    # Gains mostly don't stack: 800 ep adds +0.4 on top of 4 stages; depth 2
    # on top of 4 stages hurts. Single models plateau around 90%.

    # 10) Ensembles + flip TTA, at roughly equal compute (5x400 vs 3x800 ep).
    # Each run also logs the accuracy of its first k members (ens_curve).
    S["ens"] = [
        ("4st", q),
        ("4st-ens5-tta", q.with_(ensemble=5, tta=True)),
        ("4st-800ep-ens3-tta", q.with_(epochs=800, ensemble=3, tta=True)),
    ]
    # Ensembling adds little once models are trained long with strong
    # augmentation (5x400: +0.14; 3x800: +0.56, of which +0.41 is 800 ep).

    # 11) Final comparison. Run on the tuning seeds (0-19) AND on 20 fresh
    # seeds (100-119) that played no part in any choice above, to get an
    # unbiased dev estimate. Reference = the testbed ViT.
    S["final"] = [
        ("vit-testbed", VIT_CFG),
        ("start-cnn (resnet32, weak aug)", BASE),
        ("FAST: vgg-4st 400ep", FAST),
        ("BEST: vgg-4st 800ep ens3+tta", BEST),
    ]

    # 12) Control for the ViT comparison, run after FAST/BEST were frozen. The
    # testbed ViT has no augmentation and trains for 100 epochs, so FAST/BEST
    # differ from it in much more than the architecture. These CNNs also have
    # no augmentation; the first one is matched on epochs as well.
    na = v.with_(flip=False, shift=0)
    S["control"] = [
        ("vit-testbed", VIT_CFG),
        ("vgg32-noaug-100ep", na.with_(epochs=100)),
        ("vgg32-noaug-200ep", na),
    ]
    return S


# Frozen methods (also used by final_eval.py).
FAST = BASE.with_(arch="vgg", width=32, depth=1, stages=4, color=0.3,
                  mixup=0.4, cutmix=1.0, epochs=400)
BEST = FAST.with_(epochs=800, ensemble=3, tta=True)


STAGES = stages()


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------
_DATA = None


def _init_worker():
    import torch
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    global _DATA
    _DATA = fc.load_cifar10(train=True)


def _run(job):
    stage, name, cfg_dict, seed = job
    x, y = _DATA
    t0 = time.time()
    res = fc.evaluate_dev(fc.Config(**cfg_dict), seed, x, y)
    res.update(stage=stage, name=name, cfg=cfg_dict, wall=time.time() - t0)
    return res


def load_runs(path=RESULTS):
    runs = []
    if os.path.exists(path):
        with open(path) as f:
            runs = [json.loads(l) for l in f if l.strip()]
    return runs


def _key(cfg_dict, seed):
    return json.dumps(cfg_dict, sort_keys=True), seed


def _cd(cfg):
    """Config -> dict (entries may also be plain dicts, e.g. the ViT baseline)."""
    return cfg if isinstance(cfg, dict) else cfg.to_dict()


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def run_stage(stage, seeds, workers, only=None):
    """Run one stage, or several comma-separated stages in a single pool."""
    done = {_key(r["cfg"], r["seed"]) for r in load_runs()}
    jobs, queued = [], set()
    for st in stage.split(","):
        for name, cfg in STAGES[st]:
            if (only and name not in only) or isinstance(cfg, dict):
                continue
            for s in seeds:
                k = _key(cfg.to_dict(), s)
                if k not in done and k not in queued:
                    queued.add(k)
                    jobs.append((st, name, cfg.to_dict(), s))
    print(f"[{stage}] {len(jobs)} runs to do on {len(seeds)} seeds")
    if not jobs:
        return
    # Expensive configs first for better load balancing.
    cost = lambda j: (j[2]["width"] ** 2 * j[2]["depth"] * j[2]["epochs"] * j[2]["ensemble"]
                      * (1.4 if j[2]["stages"] > 3 else 1) * {"vgg": 1, "resnet": 4, "dws": 4}[j[2]["arch"]])
    jobs.sort(key=cost, reverse=True)
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker) as pool, open(RESULTS, "a") as f:
        for i, res in enumerate(pool.imap_unordered(_run, jobs), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            print(f"  [{i}/{len(jobs)} {time.time() - t0:5.0f}s] {res['name']:<28} seed {res['seed']:>2}: "
                  f"{res['acc']:.1f}%  ({res['train_s']:.0f}s train)", flush=True)


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------

def summarize(stage, seeds=None, metric="acc", file=None, markdown=False):
    """Paired comparison of every config in `stage` against its first entry,
    on the seeds that all configs have completed."""
    file = file or sys.stdout
    by = defaultdict(dict)
    for r in load_runs():
        by[_key(r["cfg"], 0)[0]][r["seed"]] = r
    entries = STAGES[stage]
    get = lambda cfg: by.get(json.dumps(_cd(cfg), sort_keys=True), {})
    ref_runs = get(entries[0][1])
    common = set(ref_runs)
    for _, cfg in entries:
        if get(cfg):
            common &= set(get(cfg))
    if seeds is not None:
        common &= set(seeds)
    common = sorted(common)
    val = lambda r: r.get(metric, r["acc"])
    if markdown:
        print(f"\n**Stage `{stage}`** -- {len(common)} paired dev seeds, reference `{entries[0][0]}`\n", file=file)
        print("| config | mean acc | std | Δ vs ref | s.e. | wins | train s* | params |", file=file)
        print("|---|---:|---:|---:|---:|---:|---:|---:|", file=file)
    else:
        print(f"\n=== stage '{stage}': metric={metric}, {len(common)} paired seeds "
              f"(reference: {entries[0][0]}) ===", file=file)
        print(f"{'config':<30}{'mean':>7}{'std':>6}{'d vs ref':>10}{'se':>6}{'wins':>7}"
              f"{'train s':>9}{'params':>9}", file=file)
    rows = []
    for name, cfg in entries:
        got = get(cfg)
        if not common or not all(s in got for s in common):
            print(f"{name:<30}  (incomplete: {len(got)} seeds)", file=file)
            continue
        a = np.array([val(got[s]) for s in common])
        d = a - np.array([val(ref_runs[s]) for s in common])
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        wins = f"{(d > 0).sum()}/{len(d)}"
        t = np.mean([got[s]["train_s"] for s in common])
        p = got[common[0]]["params"]
        rows.append(dict(name=name, mean=a.mean(), std=a.std(), d=d.mean(), se=se, train_s=t, params=p))
        if markdown:
            dd = "—" if name == entries[0][0] else f"{d.mean():+.2f}"
            ss = "—" if name == entries[0][0] else f"{se:.2f}"
            ww = "—" if name == entries[0][0] else wins
            print(f"| {name} | {a.mean():.2f} | {a.std():.2f} | {dd} | {ss} | {ww} | {t:.0f} | {p:,} |", file=file)
        else:
            print(f"{name:<30}{a.mean():7.2f}{a.std():6.2f}{d.mean():+10.2f}{se:6.2f}{wins:>7}"
                  f"{t:9.1f}{p:9d}", file=file)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=None)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--metric", default="acc")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    if args.summary:
        for st in ([args.stage] if args.stage else STAGES):
            summarize(st, seeds if args.seeds != "0-9" else None, args.metric, markdown=args.markdown)
        return
    run_stage(args.stage, seeds, args.workers, args.only)
    for st in args.stage.split(","):
        summarize(st, seeds)


if __name__ == "__main__":
    main()
