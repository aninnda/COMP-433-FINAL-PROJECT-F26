"""
Hyper-parameter sweep for the fine-tuned ViT on the *development* splits.

Every (config, seed) run trains on the testbed's 100 training images for that
seed and is scored on its 700 held-out dev images (never trained on). Results
are appended to results/dev_runs.jsonl; finished runs are skipped, so the
sweep can be stopped and resumed.

    python sweep.py --stage depth             # run a stage on the tuning seeds
    python sweep.py --stage final --seeds 0-19,100-139
    python sweep.py --summary                 # print all tables
    python sweep.py --summary --stage depth --markdown

Protocol (fixed after the testbed baseline had been run on seeds 0-9, and
before any tuning result was seen)
  TUNE  : seeds 0-9 plus ten confusable class pairs picked by class name only
          (HARD). Every decision uses these 20 problems, compared *paired*.
  FRESH : seeds 100-139. Random problems that play no part in any decision
          (their images come from the same CIFAR-10 pool, so some overlap with TUNE).
Hard pairs are over-represented in TUNE on purpose (most random pairs are at
~99% for every method, so they carry no signal); FRESH gives the honest
estimate for randomly drawn problems.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "dev_runs.jsonl")
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

import finetune_vit as ft  # noqa: E402

C = ft.Config

# cat/dog, bird/deer, auto/truck, cat/deer, bird/deer, dog/horse, cat/deer,
# bird/cat, deer/horse, bird/cat  (first occurrences among seeds 0-99)
HARD = [13, 27, 32, 40, 45, 48, 51, 65, 73, 78]
TUNE = list(range(10)) + HARD
FRESH = list(range(100, 140))
RANDOM20 = list(range(20))               # the seeds used in Challenge 1


# ----------------------------------------------------------------------------
# Stages. Each is a list of (name, Config[, extras]); the FIRST entry is the
# reference the others are compared with. Stages build on each other
# (coordinate descent).
# ----------------------------------------------------------------------------
# The testbed's recipe: frozen backbone, AdamW 1e-3, 10 epochs, batch 32.
TESTBED = C(mode="head", k=0, lr=0.0, head_lr=1e-3, epochs=10, batch_size=32,
            sched="const")
LP = C(mode="head", k=0, lr=0.0, head_init="lp", lp_C=0.01, epochs=0)
# Naive fine-tuning starting point: testbed-like head, one shared cosine schedule.
B0 = C(mode="last", k=1, lr=3e-5, head_lr=1e-3, epochs=20, sched="cosine")
# LP-FT winner at the end of the depth and LP-FT stages (all 12 blocks, 1e-5).
R0 = B0.with_(k=12, lr=1e-5, head_init="lp", head_lr=1e-4)
# Best augmentation at the end of the `aug` stage.
A1 = R0.with_(flip=True, rrc=0.4)

# Final methods, frozen from the tuning problems only (also used by
# final_eval.py and timing.py). best and fast are the ViT-Small recipe at 20 and
# 10 epochs; tiny is the same recipe on the testbed checkpoint.
FINAL_METHODS = {
    "best": A1.with_(model=ft.SMALL),
    "fast": A1.with_(model=ft.SMALL, epochs=10),
    "tiny": A1,
}


def stages():
    S = {}
    # 1) Frozen backbone controls: is the testbed head simply under-trained?
    S["head"] = [
        ("testbed-head", TESTBED),
        ("head-cosine-20ep", TESTBED.with_(epochs=20, sched="cosine", batch_size=25)),
        ("head-cosine-100ep", TESTBED.with_(epochs=100, sched="cosine", batch_size=25)),
    ] + [(f"LP-C{c:g}", LP.with_(lp_C=c)) for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)]

    # 2) How much of the network to unfreeze, each depth at several backbone
    #    learning rates so that no depth is judged at a rate that suits another.
    S["depth"] = [("testbed-head", TESTBED)]
    for k, m in [(1, "last"), (2, "last"), (4, "last"), (6, "last"), (12, "last"), (12, "full")]:
        for lr in (1e-5, 3e-5, 1e-4):
            nm = "full" if m == "full" else f"last{k}"
            S["depth"].append((f"{nm}-lr{lr:g}", B0.with_(mode=m, k=k, lr=lr)))
    # 1e-4 was the best rate for the shallow settings, i.e. the edge of the
    # grid, so the grid was extended upwards for them.
    for k in (1, 2, 4, 6):
        S["depth"].append((f"last{k}-lr0.0003", B0.with_(k=k, lr=3e-4)))

    # 3) LP-FT: start the head at the frozen-feature logistic regression and
    #    only then fine-tune (Kumar et al. 2022). The reference is that head
    #    without any fine-tuning. Depth and LR are re-crossed, because a good
    #    head changes which backbone settings are safe.
    S["lpft"] = [("LP (no fine-tuning)", LP)]
    for k in (2, 4, 6, 12):
        for lr in (1e-5, 3e-5, 1e-4) + ((3e-4,) if k <= 4 else ()):
            S["lpft"].append((f"lp-last{k}-lr{lr:g}",
                              B0.with_(k=k, lr=lr, head_init="lp", head_lr=1e-4)))
    # Head learning rate under LP init, at a mid setting.
    for hl in (0.0, 1e-5, 1e-3):
        S["lpft"].append((f"lp-last4-lr3e-05-head{hl:g}",
                          B0.with_(k=4, lr=3e-5, head_init="lp", head_lr=hl)))
    # 1e-5 won at 12 blocks and was the lowest rate there: extend downwards.
    S["lpft"].append(("lp-last12-lr3e-06", R0.with_(lr=3e-6)))
    S["lpft"].append(("lp-full-lr1e-05", R0.with_(mode="full")))

    # 4) Layer-wise learning-rate decay (lower layers learn more slowly), which
    #    should make a larger top learning rate safe for the whole network.
    S["llrd"] = [("no-decay lr1e-05", R0)] + [
        (f"decay{d:g}-lr{lr:g}", R0.with_(layer_decay=d, lr=lr))
        for d, lr in [(0.9, 1e-5), (0.9, 3e-5), (0.75, 3e-5), (0.65, 3e-5),
                      (0.75, 1e-4), (0.65, 1e-4), (0.5, 1e-4)]]

    # 5) Optimisation schedule, one change at a time from the same reference.
    S["sched"] = [
        ("cosine-20ep", R0),
        ("10ep", R0.with_(epochs=10)),
        ("40ep", R0.with_(epochs=40)),
        ("const-lr", R0.with_(sched="const")),
        ("linear", R0.with_(sched="linear")),
        ("warmup2", R0.with_(warmup=2)),
        ("gradual1", R0.with_(gradual=1)),
    ]
    # Layer-wise decay and every schedule tied with, or lost to, the plain
    # recipe; 10 epochs matched 20 at half the cost. 20 stays the reference.

    # 6) Augmentation, one ingredient at a time, then combinations. The strong
    #    ones are also given 40 epochs, since augmentation needs longer training.
    ba = R0.with_(flip=True, rrc=0.7, color=0.2)
    S["aug"] = [
        ("none", R0),
        ("flip", R0.with_(flip=True)),
        ("shift", R0.with_(shift=True)),
        ("flip+shift", R0.with_(flip=True, shift=True)),
        ("rrc0.7", R0.with_(rrc=0.7)),
        ("flip+rrc0.4", R0.with_(flip=True, rrc=0.4)),
        ("color0.3", R0.with_(color=0.3)),
        ("randaug5", R0.with_(randaug=5)),
        ("erase0.25", R0.with_(erase=0.25)),
        ("mixup0.2", R0.with_(mixup=0.2)),
        ("cutmix1", R0.with_(cutmix=1.0)),
        ("flip+rrc+color", ba),
        ("flip+rrc+color-40ep", ba.with_(epochs=40)),
        ("flip+rrc+color+mix-40ep", ba.with_(epochs=40, mixup=0.2, cutmix=1.0)),
    ]
    # Crops help most and the strongest one tried won; mixup/CutMix hurt.

    # 7) Extend the crop range downwards, and combine the winners.
    S["aug2"] = [
        ("flip+rrc0.4", A1),
        ("flip+rrc0.2", A1.with_(rrc=0.2)),
        ("flip+rrc0.1", A1.with_(rrc=0.1)),
        ("flip+rrc0.4+randaug5", A1.with_(randaug=5)),
        ("flip+rrc0.4+randaug9", A1.with_(randaug=9)),
        ("flip+rrc0.4+color0.3", A1.with_(color=0.3)),
        ("flip+rrc0.4-40ep", A1.with_(epochs=40)),
    ]
    # 8) Regularisation, batch size and optimiser on top of that augmentation.
    S["reg"] = [
        ("flip+rrc0.4", A1),
        ("wd0.05", A1.with_(wd=0.05)),
        ("wd0.3", A1.with_(wd=0.3)),
        ("wd0", A1.with_(wd=0.0)),
        ("droppath0.1", A1.with_(drop_path=0.1)),
        ("labelsmooth0.1", A1.with_(label_smoothing=0.1)),
        ("batch10", A1.with_(batch_size=10)),
        ("batch50", A1.with_(batch_size=50)),
        ("sgd-lr1e-3", A1.with_(opt="sgd", lr=1e-3, head_lr=1e-3)),
        ("sgd-lr3e-3", A1.with_(opt="sgd", lr=3e-3, head_lr=3e-3)),
    ]
    # Weight decay changes nothing at this learning rate (it is applied: an
    # absurd value visibly shrinks the weights), drop-path hurts, batch and
    # label smoothing are no help. SGD at 1e-3 ties AdamW; 3e-3 is far worse.

    # 9) Partial fine-tuning: which *part* of the network to train, on top of
    #    the best recipe so far. Contiguous depth is the natural baseline;
    #    "first", norm-only, bias-only and attention-only follow prior work.
    #    Each variant gets learning rates that could suit it.
    A = A1
    S["subset"] = [("A1 (all 12 blocks)", A)]
    S["subset"].append(("A1-repeat (same config, new run)", A, {"curve_every": 0}))
    for k, lr in [(1, 3e-5), (2, 3e-5), (4, 3e-5), (6, 3e-5)]:
        S["subset"].append((f"last{k}-lr{lr:g}", A.with_(mode="last", k=k, lr=lr)))
    for k, lr in [(2, 1e-5), (2, 3e-5), (4, 3e-5)]:
        S["subset"].append((f"first{k}-lr{lr:g}", A.with_(mode="first", k=k, lr=lr)))
    for m, lrs in [("norm", (1e-4, 1e-3)), ("bias", (1e-4, 1e-3)), ("attn", (1e-5, 3e-5))]:
        for lr in lrs:
            S["subset"].append((f"{m}-lr{lr:g}", A.with_(mode=m, lr=lr)))
    # Candidates for the fast model (half the epochs).
    S["subset"] += [("A1-10ep", A.with_(epochs=10)),
                    ("last4-lr3e-05-10ep", A.with_(mode="last", k=4, lr=3e-5, epochs=10)),
                    ("last6-lr3e-05-10ep", A.with_(mode="last", k=6, lr=3e-5, epochs=10))]

    # 10) WiSE-FT: interpolate between the LP head + pretrained weights (alpha
    #     0) and the fine-tuned weights (alpha 1). Logged by one extra pass.
    S["wise"] = [("A1-wise-curve", A, {"wise_grid": [0.0, 0.25, 0.5, 0.75, 1.0]})]

    # 11) First-k vs last-k at a *matched* learning-rate grid. Stage 9 hinted
    #     that the early blocks matter most (surgical fine-tuning), but its
    #     rates were too sparse to be fair to either side.
    S["surgical"] = [("A1 (all 12 blocks)", A)]
    for m in ("first", "last"):
        for k in (2, 4, 6):
            for lr in (1e-5, 3e-5, 1e-4):
                S["surgical"].append((f"{m}{k}-lr{lr:g}", A.with_(mode=m, k=k, lr=lr)))

    # 12) Bigger backbone, same recipe. The head strength and learning rate are
    #     re-tuned for it, since both can shift with width. First entry = the
    #     ViT-Tiny reference.
    S["small"] = [("tiny A1", A)]
    S["small"] += [(f"S LP-C{c:g}", LP.with_(model=ft.SMALL, lp_C=c)) for c in (1e-3, 1e-2, 1e-1)]
    S["small"] += [(f"S A1-lr{lr:g}", A.with_(model=ft.SMALL, lr=lr)) for lr in (3e-6, 1e-5, 3e-5)]
    S["small"] += [("S A1-lr1e-05-10ep", A.with_(model=ft.SMALL, lr=1e-5, epochs=10))]
    # C = 0.1 was the largest head strength tried and won: extend upwards, and
    # start fine-tuning from that head instead of the ViT-Tiny one.
    S["small"] += [("S LP-C1", LP.with_(model=ft.SMALL, lp_C=1.0)),
                   ("S A1-lr1e-05-C0.1", A.with_(model=ft.SMALL, lr=1e-5, lp_C=0.1))]

    # 13) Final comparison. Written before FRESH was touched; every entry was
    #     fixed from the 20 tuning problems alone.
    S["final"] = [
        ("testbed-head", TESTBED),
        ("LP-tiny (C=0.01)", LP),
        ("LP-small (C=0.1)", LP.with_(model=ft.SMALL, lp_C=0.1)),
        ("naive FT: 12 blocks, random head, lr3e-05", B0.with_(k=12, lr=3e-5)),
        ("tiny: LP-FT 12 blocks + aug", FINAL_METHODS["tiny"]),
        ("first4 blocks (surgical)", A.with_(mode="first", k=4, lr=1e-5)),
        ("bias only", A.with_(mode="bias", lr=1e-3)),
        ("fast: small, 10 epochs", FINAL_METHODS["fast"]),
        ("best: small, 20 epochs", FINAL_METHODS["best"]),
    ]
    return S


STAGES = stages()


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------
def unpack(entry):
    name, cfg, *rest = entry
    return name, cfg, (rest[0] if rest else {})


def load_runs(path=RESULTS):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


_DEFAULTS = C().to_dict()


def cfg_key(cfg_dict, extras=None):
    """Config identity. Fields missing from older logs take their defaults."""
    return json.dumps({**_DEFAULTS, **cfg_dict}, sort_keys=True) + json.dumps(extras or {}, sort_keys=True)


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def wait_for_power(minimum):
    """On a laptop: pause while unplugged below `minimum` % battery (macOS)."""
    import re
    import subprocess
    told = False
    while minimum and sys.platform == "darwin":
        t = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        m = re.search(r"(\d+)%", t)
        if "Battery Power" not in t or not m or int(m.group(1)) >= minimum:
            return
        if not told:
            print(f"  paused: unplugged at {m.group(1)}% battery", flush=True)
            told = True
        time.sleep(30)


def run_stage(stage, seeds, only=None, cooldown=0, min_battery=0):
    done = {(cfg_key(r["cfg"], r.get("extras")), r["seed"]) for r in load_runs()}
    jobs = []
    for st in stage.split(","):
        for entry in STAGES[st]:
            name, cfg, extras = unpack(entry)
            if only and name not in only:
                continue
            for s in seeds:
                k = (cfg_key(cfg.to_dict(), extras), s)
                if k not in done:
                    done.add(k)
                    jobs.append((st, name, cfg, extras, s))
    print(f"[{stage}] {len(jobs)} runs on {len(seeds)} seeds, device {ft.DEVICE}", flush=True)
    if not jobs:
        return
    x, y = ft.load_cifar10(True)
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    t0, acc = time.time(), []
    with open(RESULTS, "a") as f:
        for i, (st, name, cfg, extras, s) in enumerate(jobs, 1):
            wait_for_power(min_battery)
            r = ft.evaluate_dev(cfg, s, x, y, **extras)
            r.update(stage=st, name=name, cfg=cfg.to_dict(), extras=extras,
                     device=str(ft.DEVICE))
            f.write(json.dumps(r) + "\n")
            f.flush()
            acc.append(r["acc"])
            if i == len(jobs) or jobs[i][1] != name:
                el = time.time() - t0
                print(f"  [{i}/{len(jobs)} {el:6.0f}s, eta {el / i * (len(jobs) - i):6.0f}s] "
                      f"{name:<26} {np.mean(acc):.2f}% over {len(acc)} seeds", flush=True)
                acc = []
                if cooldown and i < len(jobs):
                    time.sleep(cooldown)      # let a laptop GPU cool between configs


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
def runs_by_config():
    by = defaultdict(dict)
    for r in load_runs():
        by[cfg_key(r["cfg"], r.get("extras"))][r["seed"]] = r
    return by


def table(stage, seeds=None, metric="acc"):
    """Rows of a paired comparison against the stage's first entry, on the
    seeds that every completed config in the stage shares."""
    by = runs_by_config()
    got = [(unpack(e)[0], unpack(e)[1], by.get(cfg_key(unpack(e)[1].to_dict(), unpack(e)[2]), {}))
           for e in STAGES[stage]]
    got = [g for g in got if g[2]]
    if not got:
        return [], []
    want = set(seeds if seeds is not None else TUNE)
    common = sorted(want.intersection(*[set(g[2]) for g in got]))
    rows, ref = [], None
    for name, cfg, rs in got:
        v = np.array([rs[s][metric] for s in common])
        ref = v if ref is None else ref
        d = v - ref
        rows.append(dict(
            name=name, cfg=cfg, n=len(common), mean=v.mean(), std=v.std(), delta=d.mean(),
            se=d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0,
            wins=int((d > 0).sum()), losses=int((d < 0).sum()),
            nll=np.mean([rs[s]["nll"] for s in common]),
            hard=np.mean([rs[s]["acc"] for s in common if s in HARD] or [np.nan]),
            easy=np.mean([rs[s]["acc"] for s in common if s not in HARD] or [np.nan]),
            train_s=np.mean([rs[s]["train_s"] for s in common]),
            n_trainable=rs[common[0]]["n_trainable"] if common else 0))
    return rows, common


def summarize(stage, seeds=None, markdown=False, file=None):
    file = file or sys.stdout
    rows, common = table(stage, seeds)
    if not rows:
        return
    head = ["config", "mean acc", "hard pairs", "seeds 0-9" if seeds is None else "other", "NLL",
            "Δ vs ref", "s.e.", "W/L", "train s", "trainable"]
    if markdown:
        print(f"\n**Stage `{stage}`**: {len(common)} paired dev problems, reference `{rows[0]['name']}`\n", file=file)
        print("| " + " | ".join(head) + " |", file=file)
        print("|---|" + "---:|" * (len(head) - 1), file=file)
    else:
        print(f"\n=== {stage}: {len(common)} paired problems (reference {rows[0]['name']}) ===", file=file)
        print("{:<28}{:>9}{:>11}{:>11}{:>8}{:>10}{:>7}{:>8}{:>9}{:>12}".format(*head), file=file)
    for i, r in enumerate(rows):
        cells = [r["name"], f"{r['mean']:.2f}", f"{r['hard']:.2f}", f"{r['easy']:.2f}", f"{r['nll']:.4f}",
                 "—" if i == 0 else f"{r['delta']:+.2f}", "—" if i == 0 else f"{r['se']:.2f}",
                 "—" if i == 0 else f"{r['wins']}/{r['losses']}", f"{r['train_s']:.1f}", f"{r['n_trainable']:,}"]
        if markdown:
            print("| " + " | ".join(cells) + " |", file=file)
        else:
            print("{:<28}{:>9}{:>11}{:>11}{:>8}{:>10}{:>7}{:>8}{:>9}{:>12}".format(*cells), file=file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=None, help="stage name(s), comma-separated")
    ap.add_argument("--seeds", default=None, help="e.g. 0-9,13 (default: the 20 tuning problems)")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--cooldown", type=float, default=0, help="seconds idle between configs")
    ap.add_argument("--min-battery", type=int, default=0, help="pause below this %% while unplugged")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds) if args.seeds else None
    if args.summary:
        for st in (args.stage.split(",") if args.stage else STAGES):
            summarize(st, seeds, args.markdown)
    else:
        run_stage(args.stage, seeds or TUNE, args.only, args.cooldown, args.min_battery)


if __name__ == "__main__":
    main()
