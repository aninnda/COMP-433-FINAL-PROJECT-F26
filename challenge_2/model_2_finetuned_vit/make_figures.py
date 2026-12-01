"""
Draw the report figures from the logged runs (results/dev_runs.jsonl and
results/timing_*.json). Nothing is trained here; it takes a few seconds:

    python make_figures.py

Each figure is written to figures/ as .png (slides / Markdown) and .pdf
(vector, for the report). Every number is read from the logs. TUNE = the 20
tuning problems, FRESH = the 40 problems (seeds 100-139) no decision ever used.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import finetune_vit as ft  # noqa: E402
import sweep  # noqa: E402

OUT = os.path.join(sweep.HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# Colours are fixed per entity in every figure (checked for colour-vision
# deficiency): fine-tuned = blue, frozen head = orange, baselines = grey.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
DEPTH = {1: "#84b9f3", 2: "#519ced", 4: "#2370cd", 6: "#0f4a96", 12: "#0a2a5e"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "legend.frameon": False,
    "legend.fontsize": 8.5, "pdf.fonttype": 42,
})

TUNE, FRESH = sweep.TUNE, sweep.FRESH
_by = sweep.runs_by_config()


def runs(cfg, extras=None):
    return _by[sweep.cfg_key(cfg.to_dict(), extras)]


def vec(cfg, seeds, extras=None, metric="acc"):
    r = runs(cfg, extras)
    return np.array([r[s][metric] for s in seeds])


def entry(stage, name):
    return next(sweep.unpack(e) for e in sweep.STAGES[stage] if sweep.unpack(e)[0] == name)


def se(d):
    return d.std(ddof=1) / np.sqrt(len(d))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Figure 1
def fig_final():
    rows = [("testbed-head", "Testbed frozen head", GREY),
            ("naive FT: 12 blocks, random head, lr3e-05", "Naive fine-tuning (Tiny)", GREY),
            ("LP-tiny (C=0.01)", "Frozen head, Tiny", ORANGE),
            ("first4 blocks (surgical)", "Tiny: first 4 blocks", BLUE),
            ("bias only", "Tiny: biases only (26k params)", BLUE),
            ("tiny: LP-FT 12 blocks + aug", "Tiny: fine-tuned, LP-FT + aug", BLUE),
            ("LP-small (C=0.1)", "Frozen head, Small", ORANGE),
            ("fast: small, 10 epochs", "Small: fine-tuned, 10 epochs (fast)", BLUE),
            ("best: small, 20 epochs", "Small: fine-tuned, 20 epochs (best)", BLUE)]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    rng = np.random.default_rng(0)
    for i, (n, lab, col) in enumerate(rows[::-1]):
        _, cfg, ex = entry("final", n)
        v = vec(cfg, FRESH, ex)
        ax.scatter(v, i + rng.uniform(-.16, .16, len(v)), s=11, color=col, alpha=.22, lw=0, zorder=2)
        ax.errorbar(v.mean(), i, xerr=se(v), color=INK2, lw=1.2, capsize=0, zorder=3)
        ax.scatter(v.mean(), i, s=70, color=col, edgecolor="white", lw=1.5, zorder=4)
        ax.text(100.35, i, f"{v.mean():.2f}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows[::-1]])
    ax.set_xlim(85.5, 100.15)
    ax.grid(axis="x")
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel("Accuracy on 700 held-out images of one problem (%)")
    ax.set_title("Final comparison: mean ± s.e. over 40 problems never used for tuning", loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, ms=8, label=l) for c, l in
                       [(BLUE, "fine-tuned"), (ORANGE, "frozen head"), (GREY, "baseline")]],
              loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=3, handletextpad=0.1)
    save(fig, "fig1_final")


# ---------------------------------------------------------------- Figure 2
def fig_depth_lr():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    lp = vec(sweep.LP, TUNE).mean()
    panels = [("Random head", "depth", lambda k, lr: f"last{k}-lr{lr:g}" if k != 12 else f"last12-lr{lr:g}"),
              ("Head fitted first (LP-FT)", "lpft", lambda k, lr: f"lp-last{k}-lr{lr:g}")]
    for ax, (title, st, nm) in zip(axes, panels):
        ks = (1, 2, 4, 6, 12) if st == "depth" else (2, 4, 6, 12)
        for k in ks:
            pts = []
            for lr in (3e-6, 1e-5, 3e-5, 1e-4, 3e-4):
                try:
                    _, c, ex = entry(st, nm(k, lr))
                except StopIteration:
                    continue
                if sweep.cfg_key(c.to_dict(), ex) in _by:
                    pts.append((lr, vec(c, TUNE, ex).mean()))
            pts.sort()
            x, y = zip(*pts)
            ax.plot(x, y, "-o", color=DEPTH[k], lw=2, ms=6, mec="white", mew=1.2,
                    solid_capstyle="round", label=f"{k} blocks" if k != 1 else "1 block")
        ax.axhline(lp, color=ORANGE, lw=2)
        below = st == "lpft"                      # keep clear of the points above
        ax.text(0.02, lp + (-.05 if below else .04), "tuned frozen head", transform=ax.get_yaxis_transform(),
                ha="left", va="top" if below else "bottom", fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Learning rate of the fine-tuned blocks")
        ax.grid(axis="y")
    axes[0].set_ylabel("Accuracy (%), 20 tuning problems")
    axes[0].set_ylim(94.9, 98.3)
    h = [Line2D([], [], color=DEPTH[k], marker="o", lw=2, ms=6, mec="white", label=f"{k} block{'s' if k > 1 else ''}")
         for k in DEPTH]
    fig.tight_layout()
    fig.legend(handles=h, title="last k blocks fine-tuned", loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5)
    save(fig, "fig2_depth_lr")


# ---------------------------------------------------------------- Figure 3
def fig_ablations():
    specs = [("Augmentation (vs no augmentation)", "aug", "none", [
                 ("flip", "flip"), ("shift", "shift"), ("flip+shift", "flip + shift"),
                 ("color0.3", "color 0.3"), ("erase0.25", "erasing 0.25"), ("rrc0.7", "crop 0.7"),
                 ("randaug5", "RandAugment 5"), ("flip+rrc0.4", "flip + crop 0.4 (kept)"),
                 ("flip+rrc+color", "flip+crop+color"),
                 ("mixup0.2", "mixup 0.2"), ("cutmix1", "CutMix 1")]),
             ("Regularization etc. (vs flip + crop 0.4)", "reg", "flip+rrc0.4", [
                 ("wd0.3", "weight decay 0.3"), ("labelsmooth0.1", "label smoothing 0.1"),
                 ("batch10", "batch 10"), ("batch50", "batch 50"), ("droppath0.1", "drop-path 0.1"),
                 ("sgd-lr1e-3", "SGD 1e-3")]),
             ("Layer-wise LR decay (vs none, lr 1e-5)", "llrd", "no-decay lr1e-05", [
                 ("decay0.9-lr1e-05", "0.9, lr 1e-5"), ("decay0.9-lr3e-05", "0.9, lr 3e-5"),
                 ("decay0.75-lr3e-05", "0.75, lr 3e-5"), ("decay0.75-lr0.0001", "0.75, lr 1e-4"),
                 ("decay0.65-lr0.0001", "0.65, lr 1e-4"), ("decay0.5-lr0.0001", "0.5, lr 1e-4")]),
             ("Schedule (vs cosine, 20 epochs)", "sched", "cosine-20ep", [
                 ("10ep", "10 epochs"), ("40ep", "40 epochs"), ("const-lr", "constant LR"),
                 ("linear", "linear"), ("warmup2", "warm-up 2 ep"), ("gradual1", "gradual unfreezing")])]
    n = [len(s[3]) for s in specs]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), gridspec_kw=dict(height_ratios=[max(n[0], n[1]), max(n[2], n[3])]))
    for ax, (title, st, ref, items) in zip(axes.flat, specs):
        rv = vec(entry(st, ref)[1], TUNE, entry(st, ref)[2])
        for i, (key, lab) in enumerate(items[::-1]):
            _, c, ex = entry(st, key)
            d = vec(c, TUNE, ex) - rv
            kept = "kept" in lab
            col = BLUE if kept else GREY
            ax.errorbar(d.mean(), i, xerr=se(d), color=INK2, lw=1.1, zorder=2)
            ax.scatter(d.mean(), i, s=42, color=col, edgecolor="white", lw=1.2, zorder=3)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(range(len(items)), [l for _, l in items[::-1]], fontsize=8)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.set_title(title, loc="left")
        ax.grid(axis="x")
        ax.set_xlim(-0.45, 0.40)
        ax.set_xlabel("Change in accuracy (points)")
    fig.tight_layout()
    save(fig, "fig3_ablations")


# ---------------------------------------------------------------- Figure 4
def fig_first_last():
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for m, col, lab in [("first", BLUE, "first k blocks"), ("last", GREY, "last k blocks (usual choice)")]:
        best = []
        for k in (2, 4, 6):
            pts = [(lr, vec(entry("surgical", f"{m}{k}-lr{lr:g}")[1], TUNE).mean()) for lr in (1e-5, 3e-5, 1e-4)]
            for lr, a in pts:
                ax.scatter(k + (-.12 if m == "first" else .12), a, s=14, color=col, alpha=.35, lw=0)
            best.append((k, max(a for _, a in pts)))
        x, y = zip(*best)
        ax.plot(np.array(x) + (-.12 if m == "first" else .12), y, "-o", color=col, lw=2, ms=8, mec="white",
                mew=1.4, label=lab)
    allb = vec(entry("surgical", "A1 (all 12 blocks)")[1], TUNE).mean()
    ax.axhline(allb, color=INK2, lw=1)
    ax.text(6.3, allb + .015, "all 12 blocks", fontsize=8, va="bottom", ha="right", color=INK)
    ax.set_xlim(1.6, 6.5)
    ax.set_ylim(96.85, 98.2)
    ax.set_xticks([2, 4, 6])
    ax.grid(axis="y")
    ax.set_xlabel("Number of blocks trained (k)")
    ax.set_ylabel("Accuracy (%), 20 tuning problems")
    ax.set_title("Early vs late blocks (large: best of three LRs, small: each LR)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig4_first_last")


# ---------------------------------------------------------------- Figure 5
def fig_progression():
    """Cumulative steps on the tuning problems, each paired with the one above."""
    S = sweep.ft.SMALL
    steps = [("Testbed frozen head", sweep.TESTBED),
             ("Tuned frozen head (LP)", sweep.LP),
             ("+ fine-tune all 12 blocks\nfrom that head (LP-FT)", sweep.R0),
             ("+ flip and random crops", sweep.A1),
             ("+ ViT-Small backbone", sweep.A1.with_(model=S))]
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    vals = [vec(c, TUNE) for _, c in steps]
    y = np.arange(len(steps))[::-1]
    for i, ((lab, _), v) in enumerate(zip(steps, vals)):
        ax.scatter(v.mean(), y[i], s=80, color=BLUE if i >= 2 else (ORANGE if i == 1 else GREY),
                   edgecolor="white", lw=1.6, zorder=3)
        t = f"{v.mean():.2f}%"
        if i:
            d = v - vals[i - 1]
            t += f"   (+{d.mean():.2f} ± {se(d):.2f}, {int((d > 0).sum())}/{len(d)} better)"
        ax.text(v.mean() + .08, y[i], t, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [s[0] for s in steps])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(95.5, 101.6)
    ax.set_xticks(range(96, 101))
    ax.grid(axis="x")
    ax.set_xlabel("Accuracy (%), mean over the 20 tuning problems (hard pairs over-represented)")
    ax.set_title("Where the accuracy came from (tuning problems, not the unbiased estimate)", loc="left")
    save(fig, "fig5_progression")


# ---------------------------------------------------------------- Figure 6
def fig_tradeoff():
    t = {}
    for r in json.load(open(os.path.join(sweep.HERE, "results", "timing_mps.json")))["runs"]:
        t.setdefault(r["method"], []).append(r)
    meth = [("lp-tiny", "LP-tiny (C=0.01)", "Frozen head, Tiny", ORANGE),
            ("tiny", "tiny: LP-FT 12 blocks + aug", "Tiny fine-tuned", BLUE),
            ("lp-small", "LP-small (C=0.1)", "Frozen head, Small", ORANGE),
            ("fast", "fast: small, 10 epochs", "Small, 10 epochs (fast)", BLUE),
            ("best", "best: small, 20 epochs", "Small, 20 epochs (best)", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    off = {"lp-tiny": (8, 0), "tiny": (8, 0), "lp-small": (8, 0), "fast": (-8, 8), "best": (8, 0)}
    for ax, xkey, xl, log in [(axes[0], "train_s", "Training time per problem (s, log scale)", True),
                              (axes[1], "infer_ms_per_img", "Inference per image (ms)", False)]:
        for k, n, lab, col in meth:
            v = vec(*entry("final", n)[1:2], FRESH) if False else vec(entry("final", n)[1], FRESH, entry("final", n)[2])
            xx = np.mean([r[xkey] for r in t[k]])
            ax.scatter(xx, v.mean(), s=75, color=col, edgecolor="white", lw=1.5, zorder=3)
            # At equal inference time fast and best share one label.
            if ax is axes[1] and k == "fast":
                continue
            lab = "Small, 10 and 20 epochs" if ax is axes[1] and k == "best" else lab
            dx, dy = (off[k] if ax is axes[0] else {"lp-tiny": (8, 0), "tiny": (8, 0), "lp-small": (-8, 0),
                                                   "best": (-8, 0)}[k])
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            ax.annotate(lab, (xx, v.mean()), (dx, dy), textcoords="offset points", fontsize=8, ha=ha,
                        va="center" if dy == 0 else ("bottom" if dy > 0 else "top"), color=INK)
        if log:
            ax.set_xscale("log")
            ax.set_xlim(0.35, 700)
        else:
            ax.set_xlim(0.9, 6.0)
        ax.set_xlabel(xl)
        ax.grid()
    axes[0].set_ylabel("Accuracy (%), 40 untouched problems")
    axes[0].set_ylim(97.2, 99.75)
    axes[0].set_title("Training time (Apple M2 Pro GPU)", loc="left")
    axes[1].set_title("Inference time", loc="left")
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color=c, ms=8, label=l) for c, l in
                            [(BLUE, "fine-tuned"), (ORANGE, "frozen head")]], loc="lower right")
    fig.tight_layout()
    save(fig, "fig6_speed_accuracy")


# ---------------------------------------------------------------- Figure 7
def fig_pairs():
    x, y = ft.load_cifar10(True)
    pair = {s: tuple(sorted(int(k) for k in ft.split_indices(y, s)[0])) for s in FRESH}
    lp, bs = entry("final", "LP-small (C=0.1)"), entry("final", "best: small, 20 epochs")
    a, b = runs(lp[1], lp[2]), runs(bs[1], bs[2])
    rows = []
    for p in sorted(set(pair.values())):
        ss = [s for s in FRESH if pair[s] == p]
        rows.append((p, np.mean([a[s]["acc"] for s in ss]), np.mean([b[s]["acc"] for s in ss]), len(ss)))
    rows.sort(key=lambda r: r[1])
    rows = rows[:12]
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    for i, (p, va, vb, n) in enumerate(rows[::-1]):
        ax.plot([va, vb], [i, i], color=AXIS, lw=2, zorder=1)
        ax.scatter(va, i, s=48, color=ORANGE, edgecolor="white", lw=1.2, zorder=3)
        ax.scatter(vb, i, s=48, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
    ax.set_yticks(range(len(rows)), [f"{ft.CIFAR10_CLASSES[p[0]]} / {ft.CIFAR10_CLASSES[p[1]]}"
                                      + (f" (n={n})" if n > 1 else "") for p, _, _, n in rows[::-1]])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="x")
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Hardest class pairs on the untouched problems (12 of 27 pairs)", loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, ms=8, label=l) for c, l in
                       [(ORANGE, "Small, frozen head"), (BLUE, "Small, fine-tuned (best)")]],
              loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=2)
    save(fig, "fig7_class_pairs")


if __name__ == "__main__":
    for f in (fig_final, fig_depth_lr, fig_ablations, fig_first_last, fig_progression, fig_tradeoff, fig_pairs):
        f()
