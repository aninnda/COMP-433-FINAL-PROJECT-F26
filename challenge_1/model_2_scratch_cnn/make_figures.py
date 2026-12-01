"""
Draw the report figures from the logged runs (results/dev_runs.jsonl and
results/timing.json). Nothing is trained here, so it takes a few seconds:

    python make_figures.py

Each figure is written to figures/ as .png (for RESULTS.md / slides) and .pdf
(vector, for the report). Every number is read from the logs.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import fewshot_cnn as fc  # noqa: E402
import sweep  # noqa: E402

OUT = os.path.join(HERE, "figures")

# Colours are fixed per entity across all figures (checked for colour-vision
# deficiency): ViT = orange, our CNNs = blue, context = grey.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 8.5, "pdf.fonttype": 42,
})

TUNE, FRESH = list(range(20)), list(range(100, 120))
ALL = TUNE + FRESH

_by: dict = {}
for _r in sweep.load_runs():
    _by.setdefault(json.dumps(_r["cfg"], sort_keys=True), {})[_r["seed"]] = _r


def runs(cfg):
    return _by[json.dumps(sweep._cd(cfg), sort_keys=True)]


def accs(cfg, seeds, key="acc"):
    g = runs(cfg)
    return np.array([g[s][key] for s in seeds])


def mean_se(d):
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


STAGE = {k: dict(v) for k, v in sweep.STAGES.items()}
VIT = STAGE["final"]["vit-testbed"]
START = STAGE["final"]["start-cnn (resnet32, weak aug)"]
NOAUG = STAGE["control"]["vgg32-noaug-100ep"]
FAST, BEST = sweep.FAST, sweep.BEST


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        # No timestamp in the PDF, so unchanged data gives unchanged files.
        meta = {"CreationDate": None} if ext == "pdf" else None
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight",
                    facecolor="white", metadata=meta)
    plt.close(fig)
    print("wrote", f"figures/{name}.png / .pdf")


def dot(**kw):
    """Round marker with a thin white ring so overlapping dots stay readable."""
    return dict(marker="o", ls="none", mec="white", mew=1.0, **kw)


# ----------------------------------------------------------------------------
# 1. Accuracy of every method on all 40 problems
# ----------------------------------------------------------------------------

def fig_methods():
    rows = [("Testbed ViT\n(no aug, 100 ep)", VIT, ORANGE),
            ("Matched CNN\n(no aug, 100 ep)", NOAUG, BLUE),
            ("Starting CNN, untuned\n(ResNet, flip+shift, 200 ep)", START, BLUE),
            ("FAST\n(1 VGG, 400 ep)", FAST, BLUE),
            ("BEST\n(3 VGGs, 800 ep, TTA)", BEST, BLUE)]
    rng = np.random.RandomState(0)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, (_, cfg, col) in enumerate(rows):
        y = len(rows) - 1 - i
        for seeds, face in ((TUNE, col), (FRESH, "white")):
            ax.plot(accs(cfg, seeds), y + rng.uniform(-0.2, 0.2, len(seeds)), "o", ms=5,
                    mfc=face, mec=col, mew=1.1, alpha=0.75, ls="none")
        m = accs(cfg, ALL).mean()
        ax.plot([m, m], [y - 0.34, y + 0.34], color=INK, lw=2, solid_capstyle="round")
        ax.text(101.5, y, f"{m:.1f}%", va="center", ha="left", fontsize=10, fontweight="bold")
    ax.text(101.5, len(rows) - 0.42, "mean", va="center", ha="left", color=INK2, fontsize=8.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlim(48, 100)
    ax.grid(axis="x")
    ax.axvline(50, color=AXIS, lw=0.8)
    ax.text(50.4, -0.55, "chance", color=INK2, fontsize=8, va="bottom")
    ax.set_xlabel("Accuracy on the 700 development images (%)")
    ax.spines["left"].set_visible(False)
    ax.set_title("Development accuracy on 40 sampled two-class problems", loc="left", pad=26)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="none", ms=5, mfc=INK2, mec=INK2, label="tuning seed (0–19)"),
        Line2D([], [], marker="o", ls="none", ms=5, mfc="white", mec=INK2, label="fresh seed (100–119)"),
        Line2D([], [], color=INK, lw=2, label="mean of all 40")],
        loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, handletextpad=0.5, columnspacing=1.6)
    save(fig, "fig1_methods")


# ----------------------------------------------------------------------------
# 2. Cumulative tuning progression
# ----------------------------------------------------------------------------

def fig_progression():
    steps = [("Before tuning: ResNet, flip+shift, 200 ep", START),
             ("VGG, 3 convs (32-64-128) + BatchNorm", STAGE["norm"]["vgg32-bn"]),
             ("+ colour jitter + mixup/CutMix", STAGE["aug2"]["mix+color.3"]),
             ("+ 400 epochs", STAGE["aug2"]["mix+color.3-400ep"]),
             ("+ 4th stage (256 filters)  =  FAST", FAST),
             ("+ 800 ep, 3 models, flip-TTA  =  BEST", BEST)]
    A = [accs(c, TUNE) for _, c in steps]
    m = [a.mean() for a in A]
    ys = np.arange(len(steps))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.plot(m, ys, color=BLUE, lw=2, solid_joinstyle="round", zorder=2)
    ax.plot(m, ys, color=BLUE, ms=9, zorder=3, **dot())
    for i, y in enumerate(ys):
        txt = f"{m[i]:.1f}%"
        if i:
            d, se = mean_se(A[i] - A[i - 1])
            txt += f"   ({d:+.2f} ± {se:.2f})"
        ax.text(m[i] + 0.16, y + 0.17, txt, va="bottom", fontsize=9)
    ax.set_yticks(ys, [s[0] for s in steps], color=INK)
    ax.set_xlim(82, 92.8)
    ax.set_ylim(-0.6, len(steps) - 0.15)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean development accuracy, tuning seeds 0–19 (%)  ·  axis starts at 82%")
    ax.set_title("What each tuning step added (gain over previous step, paired mean ± s.e.)", loc="left")
    save(fig, "fig2_progression")


# ----------------------------------------------------------------------------
# 4-5. Ablations: paired difference to the stage reference
# ----------------------------------------------------------------------------

def forest(ax, stage, title, names, kept, seeds, xlim):
    """One row per config: paired Δ accuracy vs the stage's reference ± 2 s.e."""
    entries = sweep.STAGES[stage]
    ref_name, ref = entries[0]
    n = len(entries)
    for i, (name, cfg) in enumerate(entries):
        y = n - 1 - i
        col = BLUE if name in kept else GREY
        if name == ref_name:
            ax.plot(0, y, "o", ms=7, mfc="white", mec=col, mew=1.8, zorder=3)
            continue
        d, se = mean_se(accs(cfg, seeds) - accs(ref, seeds))
        ax.plot([d - 2 * se, d + 2 * se], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(d, y, "o", color=col, ms=7, mew=0, zorder=3)
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    labels = [names.get(k, k) + (" (ref.)" if k == ref_name else "") for k, _ in entries]
    ax.set_yticks(range(n), labels[::-1], color=INK, fontsize=8)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(*xlim)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_title(f"{title}  ·  {len(seeds)} seeds", loc="left", fontsize=9.5)


def ablation_legend(fig, y):
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="none", ms=7, mfc=BLUE, mec="white", label="carried forward"),
        Line2D([], [], marker="o", ls="none", ms=7, mfc=GREY, mec="white", label="tested, not carried forward"),
        Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec=INK2, mew=1.8, label="stage reference (Δ = 0)"),
        Line2D([], [], color=INK2, lw=2, label="± 2 s.e. (≈ 95% CI)")],
        loc="lower left", bbox_to_anchor=(0.01, y), ncol=4, handletextpad=0.5, columnspacing=1.6)


def fig_ablation_arch():
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.0), gridspec_kw=dict(height_ratios=[11, 7]))
    xl = (-5, 5)
    forest(axes[0, 0], "arch", "a) Architecture family and filters", {
        "resnet-w32-d1": "ResNet w32 d1", "resnet-w16-d1": "ResNet w16 d1", "resnet-w64-d1": "ResNet w64 d1",
        "resnet-w16-d3": "ResNet w16 d3", "resnet-w32-d2": "ResNet w32 d2", "vgg-w16-d2": "VGG w16 d2",
        "vgg-w32-d1": "VGG w32 d1", "vgg-w32-d2": "VGG w32 d2", "vgg-w64-d2": "VGG w64 d2",
        "dws-w32-d2": "Depthwise-sep. w32 d2", "dws-w64-d2": "Depthwise-sep. w64 d2"},
        {"vgg-w32-d1"}, list(range(10)), xl)
    forest(axes[0, 1], "norm", "b) Normalization × learning rate", {
        "vgg32-bn": "BatchNorm, lr 0.05", "vgg32-bn-lr.01": "BatchNorm, lr 0.01",
        "vgg32-gn": "GroupNorm, lr 0.05", "vgg32-gn-lr.01": "GroupNorm, lr 0.01",
        "vgg32-none": "none, lr 0.05", "vgg32-none-lr.01": "none, lr 0.01"},
        {"vgg32-bn"}, TUNE, xl)
    forest(axes[1, 0], "shape", "c) Filters and stages, weak augmentation", {
        "vgg32-bn": "w32, 3 stages", "vgg16-d1": "w16, 3 stages", "vgg64-d1": "w64, 3 stages",
        "vgg32-d1-4stages": "w32, 4 stages", "vgg16-d1-4stages": "w16, 4 stages"},
        {"vgg32-bn"}, TUNE, xl)
    forest(axes[1, 1], "cap", "d) Capacity re-check, strong recipe", {
        "recipe-400ep": "VGG w32 d1, 3 stages", "vgg64-d1": "wider: w64", "vgg32-d2": "deeper: d2",
        "vgg32-4stages": "4 stages", "resnet32-d1": "ResNet w32 d1"},
        {"vgg32-4stages"}, TUNE, xl)
    for ax in axes[1]:
        ax.set_xlabel("Δ accuracy vs stage reference (points, paired)")
    fig.suptitle("Architecture ablations  (w = filters in first stage, d = convs or blocks per stage)",
                 x=0.012, y=0.985, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1.005), h_pad=1.6, w_pad=1.5)
    ablation_legend(fig, -0.01)
    save(fig, "fig4_ablation_architecture")


def fig_ablation_training():
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), gridspec_kw=dict(height_ratios=[12, 7.5]))
    xl = (-2.6, 2.6)
    forest(axes[0, 0], "aug", "a) Augmentation", {
        "flip+shift4": "flip + shift 4", "no-aug": "no augmentation", "flip-only": "flip only",
        "flip+shift2": "flip + shift 2", "flip+shift4-zeropad": "zero padding", "+scale.15-rot10": "+ zoom, rotation",
        "+color.3": "+ colour jitter 0.3", "+cutout8": "+ Cutout 8", "+cutout12": "+ Cutout 12",
        "+mixup.4": "+ mixup", "+cutmix1": "+ CutMix", "+mixup.4+cutmix1": "+ mixup/CutMix"},
        {"flip+shift4", "+color.3", "+mixup.4+cutmix1"}, TUNE, xl)
    forest(axes[0, 1], "aug2", "b) Combining augmentations", {
        "mix": "mixup/CutMix", "mix+color.3": "+ colour 0.3", "mix+color.5": "+ colour 0.5",
        "mixup.4+color.3": "mixup only + colour 0.3", "mix(a=1)+color.3": "mixup α=1 + colour 0.3",
        "mix+color.3-400ep": "+ colour 0.3, 400 ep"},
        {"mix+color.3", "mix+color.3-400ep"}, TUNE, xl)
    forest(axes[1, 0], "reg", "c) Explicit regularization", {
        "recipe-400ep": "recipe (wd 5e-4)", "wd5e-5": "weight decay 5e-5", "wd2e-3": "weight decay 2e-3",
        "wd5e-3": "weight decay 5e-3", "dropout.3": "dropout 0.3", "label-smooth.1": "label smoothing 0.1",
        "ema.995": "weight EMA 0.995"}, {"recipe-400ep"}, TUNE, xl)
    forest(axes[1, 1], "opt", "d) Optimization", {
        "recipe-400ep": "SGD, lr 0.05, bs 25, 400 ep", "800ep": "800 epochs", "lr.02": "lr 0.02", "lr.1": "lr 0.1",
        "adamw-2e-3-wd.05": "AdamW", "bs10": "batch 10", "bs50": "batch 50"},
        {"recipe-400ep", "800ep"}, TUNE, xl)
    for ax in axes[1]:
        ax.set_xlabel("Δ accuracy vs stage reference (points, paired)")
    fig.suptitle("Training-recipe ablations", x=0.012, y=0.985, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1.005), h_pad=1.6, w_pad=1.5)
    ablation_legend(fig, -0.01)
    save(fig, "fig5_ablation_training")


# ----------------------------------------------------------------------------
# 7. Accuracy per class pair
# ----------------------------------------------------------------------------

def fig_pairs():
    ANIMAL = {2, 3, 4, 5, 6, 7}
    V, B = runs(VIT), runs(BEST)
    groups = [("Animal vs animal", lambda k: k == 2), ("Vehicle vs vehicle", lambda k: k == 0),
              ("Animal vs vehicle", lambda k: k == 1)]
    fig, ax = plt.subplots(figsize=(7.2, 9.0))
    y, ticks, labels = 0, [], []
    for title, cond in groups:
        ss = sorted((s for s in ALL if cond(len(set(B[s]["classes"]) & ANIMAL))), key=lambda s: B[s]["acc"])
        ax.text(47.5, y, f"{title}", ha="left", va="center", fontweight="bold", fontsize=9,
                bbox=dict(fc="white", ec="none", pad=1))
        ax.text(101, y, f"{len(ss)} problems  ·  mean ViT {np.mean([V[s]['acc'] for s in ss]):.1f}%, "
                f"BEST {np.mean([B[s]['acc'] for s in ss]):.1f}%",
                ha="right", va="center", color=INK2, fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1))
        y -= 1
        for s in ss:
            a, b = V[s]["acc"], B[s]["acc"]
            ax.plot([a, b], [y, y], color=GRID, lw=2, zorder=1)
            ax.plot(a, y, color=ORANGE, ms=7, zorder=2, **dot())
            ax.plot(b, y, color=BLUE, ms=7, zorder=3, **dot())
            c = [fc.CIFAR10_CLASSES[k] for k in B[s]["classes"]]
            ticks.append(y)
            labels.append(f"{c[0]} / {c[1]}  ({s})")
            y -= 1
        y -= 0.6
    ax.set_yticks(ticks, labels, fontsize=7.5, color=INK)
    ax.set_xlim(47, 101)
    ax.set_ylim(y + 0.6, 1)
    ax.grid(axis="x")
    ax.axvline(50, color=AXIS, lw=0.8, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Accuracy on the 700 development images (%)  ·  50% = chance")
    ax.set_title("Accuracy depends on the class pair  (seed in brackets)", loc="left", pad=24)
    ax.legend(handles=[Line2D([], [], color=ORANGE, ms=7, label="testbed ViT", **dot()),
                       Line2D([], [], color=BLUE, ms=7, label="CNN, BEST", **dot())],
              loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, handletextpad=0.3)
    save(fig, "fig7_class_pairs")


# ----------------------------------------------------------------------------
# 6. Speed vs accuracy
# ----------------------------------------------------------------------------

def fig_speed():
    tm = json.load(open(os.path.join(HERE, "results", "timing.json")))["runs"]
    t = lambda m, k: np.mean([r[k] for r in tm if r["method"] == m])
    tf, tb = t("fast", "train_s"), t("best", "train_s")
    jf, jb = t("fast", "infer_ms_per_img"), t("best", "infer_ms_per_img")
    f, b = accs(FAST, ALL), runs(BEST)
    col = lambda get: np.array([get(b[s]) for s in ALL])
    # (label, accuracy per seed, train s, ms/img, times measured?)
    pts = [("FAST: 1 model, 400 ep", f, tf, jf, True),
           ("1 model, 800 ep", col(lambda r: r["acc_single"]), 2 * tf, jf, False),
           ("2 models, 800 ep, TTA", col(lambda r: r["ens_curve_tta"][1]), tb * 2 / 3, jb * 2 / 3, False),
           ("BEST: 3 models, 800 ep, TTA", col(lambda r: r["acc"]), tb, jb, True)]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharey=True)
    # Label position: (dx, dy in points, alignment, anchored at the top of the error bar?)
    off = [(8, -13, "left", False), (9, -3, "left", False), (0, 5, "center", True), (14, 5, "right", True)]
    for k, (ax, xl) in enumerate(zip(axes, ("Training time per split (s)", "Inference time per image (ms)"))):
        for i, (name, a, tr, inf, meas) in enumerate(pts):
            x = (tr, inf)[k]
            d, se = mean_se(a - f)
            if se > 0:
                ax.plot([x, x], [d - 2 * se, d + 2 * se], color=BLUE, lw=2, alpha=0.45, solid_capstyle="round")
            ax.plot(x, d, "o", ms=9, mfc=BLUE if meas else "white", mec=BLUE, mew=1.8, zorder=3)
            dx, dy, ha, top = off[i]
            ax.annotate(name, (x, d + 2 * se if top else d), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, fontsize=8, bbox=dict(fc="white", ec="none", pad=0.8), zorder=2)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.grid(axis="y")
        ax.set_xlabel(xl)
    axes[0].set_xlim(0, 260)
    axes[1].set_xlim(0, 1.25)
    axes[0].set_ylim(-0.25, 1.35)
    axes[0].set_ylabel("Accuracy gain over FAST\n(points, paired, 40 seeds)")
    fig.suptitle("Speed vs accuracy on a laptop CPU (Apple M2 Pro, no GPU)", x=0.012, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2)
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="none", ms=8, mfc=BLUE, mec=BLUE, label="time measured"),
        Line2D([], [], marker="o", ls="none", ms=8, mfc="white", mec=BLUE, mew=1.8,
               label="time scaled from FAST / BEST (accuracy measured)"),
        Line2D([], [], color=BLUE, lw=2, alpha=0.45, label="± 2 s.e. (≈ 95% CI)")],
        loc="lower left", bbox_to_anchor=(0.01, -0.02), ncol=3, handletextpad=0.5, columnspacing=1.6)
    save(fig, "fig6_speed_accuracy")


# ----------------------------------------------------------------------------
# 3. What the augmentation does
# ----------------------------------------------------------------------------

def fig_augmentation():
    x, y = fc.load_cifar10(True)
    _, xtr, ytr, _, _ = fc.dev_split(0, x, y)
    pick = [0, 1, 2, 3, 50, 51, 52, 53]                  # 4 training images per class
    imgs = fc.to_tensor(xtr[pick])
    y1h = torch_onehot(ytr[pick])
    fill = imgs.mean(dim=(0, 2, 3)).view(1, 3, 1, 1)
    off = dict(flip=False, shift=0, color=0.0, mixup=0.0, cutmix=0.0)
    geo = FAST.with_(**{**off, "flip": True, "shift": 4})
    rows = [("original", imgs)]
    fc.set_seed(3)
    rows.append(("flip + shift ±4 px", fc.augment(imgs, geo, fill)))
    rows.append(("colour jitter 0.3", fc.augment(imgs, FAST.with_(**{**off, "color": 0.3}), fill)))
    # Beta(0.4, 0.4) often draws a mix too weak to see; show the first draw with a visible λ.
    lam, k = 0.0, -1
    while not 0.55 < lam < 0.75:
        k += 1
        np.random.seed(k)
        np.random.rand()                                  # consumed by mix_batch (mix_prob)
        lam = np.random.beta(0.4, 0.4)
    np.random.seed(k)
    rows.append((f"mixup (here λ = {lam:.2f})", fc.mix_batch(imgs, y1h, FAST.with_(**{**off, "mixup": 0.4}))[0]))
    rows.append(("CutMix", fc.mix_batch(imgs, y1h, FAST.with_(**{**off, "cutmix": 1.0}))[0]))
    # Likewise, show a full-recipe draw that uses CutMix with a visible patch.
    lam, use_cutmix, k = 0.0, False, -1
    while not (use_cutmix and 0.6 < lam < 0.85):
        k += 1
        np.random.seed(k)
        np.random.rand()
        use_cutmix = np.random.rand() < 0.5
        lam = np.random.beta(FAST.cutmix, FAST.cutmix)
    fc.set_seed(k)
    rows.append(("full recipe (one draw)", fc.mix_batch(fc.augment(imgs, FAST, fill), y1h, FAST)[0]))
    fig, axes = plt.subplots(len(rows), len(pick), figsize=(7.2, 5.5),
                             gridspec_kw=dict(wspace=0.06, hspace=0.06))
    for i, (name, t) in enumerate(rows):
        for j in range(len(pick)):
            ax = axes[i, j]
            ax.imshow(t[j].permute(1, 2, 0).clamp(0, 1).numpy(), interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[i, 0].set_ylabel(name, rotation=0, ha="right", va="center", labelpad=8, color=INK)
    cls = [fc.CIFAR10_CLASSES[int(c)] for c in fc.split_indices(y, 0)[0]]
    axes[0, 0].set_title(f"class 0: {cls[0]}", loc="left", fontsize=9, color=INK2)
    axes[0, 4].set_title(f"class 1: {cls[1]}", loc="left", fontsize=9, color=INK2)
    fig.suptitle("Augmentations, shown on 8 training images of seed 0", x=0.0, y=0.955, ha="left", fontsize=11)
    save(fig, "fig3_augmentation")


def torch_onehot(labels):
    import torch
    return torch.eye(2)[torch.as_tensor(np.asarray(labels), dtype=torch.long)]


if __name__ == "__main__":
    fig_methods()
    fig_progression()
    fig_ablation_arch()
    fig_ablation_training()
    fig_pairs()
    fig_speed()
    fig_augmentation()
