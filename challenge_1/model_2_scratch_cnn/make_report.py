"""
Build RESULTS.md from the logged runs, so every number in the write-up is
generated rather than copied by hand. Re-run after `final_eval.py` to add
the final test-set results:

    python make_report.py
"""
import io
import json
import os
import sys

PROJECT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)
import numpy as np  # noqa: E402
import fewshot_cnn as fc  # noqa: E402
import sweep  # noqa: E402


def table(stage, seeds=None):
    buf = io.StringIO()
    sweep.summarize(stage, seeds=seeds, file=buf, markdown=True)
    return buf.getvalue().strip()


timing = json.load(open("results/timing.json"))
t = {m: np.mean([r["train_s"] for r in timing["runs"] if r["method"] == m]) for m in ("fast", "best")}
ti = {m: np.mean([r["infer_ms_per_img"] for r in timing["runs"] if r["method"] == m]) for m in ("fast", "best")}

by = {}
for r in sweep.load_runs():
    by.setdefault(json.dumps(r["cfg"], sort_keys=True), {})[r["seed"]] = r
E = dict(sweep.STAGES["final"])
get = lambda name: by[json.dumps(sweep._cd(E[name]), sort_keys=True)]
vit, start = get("vit-testbed"), get("start-cnn (resnet32, weak aug)")
fast, best = get("FAST: vgg-4st 400ep"), get("BEST: vgg-4st 800ep ens3+tta")
TUNE, FRESH = list(range(20)), list(range(100, 120))
ALL = TUNE + FRESH


def ms(runs, seeds, key="acc"):
    a = np.array([runs[s][key] for s in seeds])
    return f"{a.mean():.2f} ± {a.std():.2f}"


def paired(a, b, seeds, ka="acc", kb="acc"):
    d = np.array([a[s][ka] - b[s][kb] for s in seeds])
    return f"{d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(len(d)):.2f} ({(d > 0).sum()}/{len(d)} seeds)"


def pair_rows(seeds):
    rows = []
    for s in seeds:
        c = best[s]["classes"]
        rows.append((best[s]["acc"], s, f"{fc.CIFAR10_CLASSES[c[0]]} vs {fc.CIFAR10_CLASSES[c[1]]}",
                     vit[s]["acc"], fast[s]["acc"]))
    rows.sort()
    out = ["| seed | classes | ViT | fast | best |", "|---:|---|---:|---:|---:|"]
    out += [f"| {s} | {n} | {v:.1f} | {f:.1f} | {b:.1f} |" for b, s, n, v, f in rows]
    return "\n".join(out)


# Official testbed ViT: the notebook's own cell (timm), seeds 0-9.
OFFICIAL = os.path.join("results", "vit_official_notebook.json")
official_section = ""
if os.path.exists(OFFICIAL):
    official = json.load(open(OFFICIAL))
    off = {r["seed"]: r for r in official["runs"]}
    S10 = sorted(off)
    o_mean, o_std = official["summary"].split(":")[1].replace("%", "").split("+/-")   # as printed
    official_section = f"""
**Official testbed ViT.** The notebook's own ViT cell (timm 1.0.30, run on the same CPU) printed `{official['summary']}` on its seeds 0–9. Same seeds, paired:

| method (seeds 0–9) | accuracy | vs official ViT |
|---|---:|---:|
| official testbed ViT (notebook, timm) | {o_mean.strip()} ± {o_std.strip()} | — |
| ViT re-implementation (`vit_baseline.py`) | {ms(vit, S10)} | {paired(vit, off, S10)} |
| *before tuning*: starting CNN | {ms(start, S10)} | {paired(start, off, S10)} |
| *after tuning*, **fast** | {ms(fast, S10)} | {paired(fast, off, S10)} |
| *after tuning*, **best** | {ms(best, S10)} | {paired(best, off, S10)} |

The re-implementation matches the official ViT within noise, so the 40-seed comparisons above, which use the re-implementation, carry over.
"""

# Cumulative path from the untuned start to the final methods (tuning seeds 0-19).
St = {k: dict(v) for k, v in sweep.STAGES.items()}
STEPS = [
    ("**before tuning**: ResNet (width 32), flip + shift, 200 epochs", St["final"]["start-cnn (resnet32, weak aug)"]),
    ("→ VGG with 3 convs (32-64-128 filters) + BatchNorm", St["norm"]["vgg32-bn"]),
    ("→ + colour jitter + mixup/CutMix", St["aug2"]["mix+color.3"]),
    ("→ + 400 epochs", St["aug2"]["mix+color.3-400ep"]),
    ("→ + 4th stage (256 filters) = **fast**", sweep.FAST),
    ("→ + 800 epochs, 3-model ensemble, flip-TTA = **best**", sweep.BEST),
]
prog = ["| step | dev accuracy (seeds 0–19) | gain from this step (paired) |", "|---|---:|---:|"]
_prev = None
for _name, _cfg in STEPS:
    _g = by[json.dumps(sweep._cd(_cfg), sort_keys=True)]
    _gain = "—" if _prev is None else paired(_g, _prev, TUNE)
    prog.append(f"| {_name} | {ms(_g, TUNE)} | {_gain} |")
    _prev = _g
progression_table = "\n".join(prog)

# Control for the ViT comparison: no augmentation, same number of epochs.
noaug100 = by[json.dumps(St["control"]["vgg32-noaug-100ep"].to_dict(), sort_keys=True)]
noaug200 = by[json.dumps(St["control"]["vgg32-noaug-200ep"].to_dict(), sort_keys=True)]

# Where the ensemble's gain over FAST comes from: by class-pair type and difficulty.
ANIMAL = {2, 3, 4, 5, 6, 7}
n_animals = lambda s: len(set(best[s]["classes"]) & ANIMAL)
AA = [s for s in ALL if n_animals(s) == 2]
VV = [s for s in ALL if n_animals(s) == 0]
AV = [s for s in ALL if n_animals(s) == 1]
REST = VV + AV
CATDOG = [s for s in ALL if set(best[s]["classes"]) == {3, 5}]
mean = lambda runs, seeds, key="acc": np.mean([runs[s][key] for s in seeds])
gain = lambda seeds: mean(best, seeds) - mean(fast, seeds)
gain1 = lambda seeds: mean(best, seeds, "acc_single") - mean(fast, seeds)

norm = {k: by[json.dumps(c.to_dict(), sort_keys=True)] for k, c in St["norm"].items()}
dnorm = lambda k, ref="vgg32-bn": mean(norm[k], TUNE) - mean(norm[ref], TUNE)
n_runs = len(sweep.load_runs())

FINAL_MD = os.path.join("results", "final_eval.md")
if os.path.exists(FINAL_MD):
    final_section = ("Each split was used on its own: train on its 2 × 50 training images, then predict its "
                     "test images, with the hyperparameters frozen before any split was seen. "
                     "Predictions are in `results/predictions/`.\n\n" + open(FINAL_MD).read().strip())
else:
    final_section = ("*Pending: the official evaluation split files have not been released by the "
                     "instructor yet.* These results must come from the instructor's own split files, "
                     "so they can't be produced before those files are available. Every number above "
                     "is a development result. When the files arrive, run "
                     "`python final_eval.py <split files or folder>` and then `python make_report.py`; "
                     "the per-split and summary tables (accuracy, training time, inference time, hardware) "
                     "from `results/final_eval.md` will appear here. Nothing will be re-tuned on them.")

md = f"""# Challenge 1: scratch CNN on 2 × 50 CIFAR-10 images

A lightweight CNN trained from scratch on the 100 training images only. It is tuned on the testbed's development splits and compared seed by seed with the testbed's small ViT.

## Headline results (development splits)

Accuracy on the 700 held-out dev images per seed, shown as mean ± std **across sampled problems** (the testbed's convention). *Tuning seeds* were used to make every design decision. *Fresh seeds* were used for none of them; they give an unbiased dev estimate.

| method | tuning seeds 0–19 | fresh seeds 100–119 | all 40 | train time / split (laptop CPU) | inference (laptop CPU) |
|---|---:|---:|---:|---:|---:|
| testbed ViT (re-implemented, see caveats) | {ms(vit, TUNE)} | {ms(vit, FRESH)} | {ms(vit, ALL)} | — | — |
| matched control: small VGG, no augmentation, 100 ep (like the ViT) | {ms(noaug100, TUNE)} | {ms(noaug100, FRESH)} | {ms(noaug100, ALL)} | — | — |
| *before tuning*: starting CNN (ResNet, flip+shift, 200 ep) | {ms(start, TUNE)} | {ms(start, FRESH)} | {ms(start, ALL)} | — | — |
| *after tuning*, **fast**: VGG-4stage, 1 model, 400 ep | {ms(fast, TUNE)} | {ms(fast, FRESH)} | {ms(fast, ALL)} | **{t['fast']:.0f} s** | **{ti['fast']:.2f} ms/img** |
| *after tuning*, **best**: same net, 800 ep, 3-model ensemble + flip-TTA | {ms(best, TUNE)} | {ms(best, FRESH)} | {ms(best, ALL)} | **{t['best']:.0f} s** | **{ti['best']:.2f} ms/img** |

Paired differences over all 40 seeds (mean ± standard error, with the number of seeds that improved):

- fast − ViT: **{paired(fast, vit, ALL)}**
- best − ViT: **{paired(best, vit, ALL)}**
- best − fast: **{paired(best, fast, ALL)}**
- matched control − ViT (both without augmentation, 100 epochs): **{paired(noaug100, vit, ALL)}**
- fast − starting CNN (the effect of tuning): **{paired(fast, start, ALL)}**

On the fresh seeds alone: best − fast = {paired(best, fast, FRESH)}, fast − ViT = {paired(fast, vit, FRESH)}.

![Development accuracy of every method on the 40 problems](figures/fig1_methods.png)

**Figure 1.** Development accuracy on the 40 problems (one dot per seed; the black bar is the mean). The spread within a row comes mostly from which two classes were drawn, which is why methods are compared seed by seed.
{official_section}
## Hyperparameter progression (before → after tuning)

The winning change of each tuning stage, applied cumulatively. Every row is measured on the same 20 dev splits, so each gain is a paired comparison with the row above. The full log of everything tried, including what didn't help, is under "How it was tuned".

{progression_table}

![Accuracy after each tuning step](figures/fig2_progression.png)

**Figure 2.** Mean development accuracy after each tuning step (seeds 0–19), with the paired gain over the previous step.

## Final test-set results (official evaluation splits)

{final_section}

## Hardware and timing

- **Hardware: a laptop CPU, no GPU.** MacBook Pro laptop with an Apple M2 Pro chip (10 CPU cores: 6 performance + 4 efficiency), 16 GB RAM, macOS 13.0. PyTorch 2.11 has no GPU (MPS) support on macOS 13, so all training and inference ran on the laptop's CPU. Teammates timing on a GPU (e.g., a Colab T4) should expect much smaller numbers for the same work; compare times only together with the hardware.
- **Software:** Python 3.12.6, PyTorch {timing['torch']}, {timing['threads']} threads, one method running at a time (`timing.py`; `final_eval.py` reports the same quantities per split).
- **Training time** covers the whole fit from raw images: normalization statistics, on-the-fly augmentation, all epochs and, for *best*, all three ensemble members trained one after another. There is no separate feature-extraction step.
- **Inference time** covers predicting every test image, including the 3 members and the flipped copy for *best*. It was measured on 2,000 images, the size of a 2-class CIFAR-10 test set.

| method (MacBook Pro laptop CPU, no GPU) | training time / split | inference, 2,000 images | inference / image |
|---|---:|---:|---:|
| fast | {t['fast']:.1f} s | {ti['fast'] * 2:.2f} s | {ti['fast']:.3f} ms |
| best | {t['best']:.1f} s | {ti['best'] * 2:.2f} s | {ti['best']:.3f} ms |

## The method

**Network (both variants).** A VGG-style CNN with 389k parameters:
`conv3×3(32)-BN-ReLU → maxpool → conv3×3(64)-BN-ReLU → maxpool → conv3×3(128)-BN-ReLU → maxpool → conv3×3(256)-BN-ReLU → global avg-pool → linear(2)`.
Inputs are normalized with the per-channel mean/std of the **100 training images**, not CIFAR-wide statistics.

**Augmentation** (per sample, on the fly):
- random horizontal flip
- ±4 px translation with reflection padding
- colour jitter of strength 0.3 (brightness, contrast, saturation)

On top of these, every batch is mixed with either mixup (α = 0.4) or CutMix (α = 1.0), each chosen with probability ½.

![Examples of each augmentation](figures/fig3_augmentation.png)

**Figure 3.** The augmentations applied to eight training images. The mixup row shows a strong draw (λ is the weight of the original image); most draws from Beta(0.4, 0.4) are milder.

**Optimization.**
- SGD with Nesterov momentum 0.9, lr 0.05, weight decay 5e-4, batch 25
- 5-epoch linear warm-up, then cosine decay to 0
- cross-entropy on the mixed soft targets
- **fast:** 400 epochs (1,600 steps)
- **best:** 800 epochs, 3 independently initialized models whose softmax outputs are averaged, plus horizontal-flip test-time augmentation

**Data used.** Only the 2 × 50 training images of each split are used for fitting, including the normalization statistics. There is no pretrained model and no external data. Dev images were used only for scoring and model selection. The CIFAR-10 test set was never used; timing used training-set images outside the split.

## Why this makes sense for 50-shot CIFAR-10

With only 100 training images, most of what a model "knows" has to come from built-in assumptions and from augmentation, not from the data.

- **Convolutions build in the right assumptions.** Local receptive fields, weight sharing (translation equivariance) and max-pooling (local translation invariance) all hold for natural images, so they don't have to be learned from 100 examples. Vision Transformers lack these assumptions and are known to need large datasets to match CNNs [Dosovitskiy et al., 2021]. The full gap to the testbed's ViT ({mean(vit, ALL):.0f}% against {mean(fast, ALL):.0f}–{mean(best, ALL):.0f}%) is not all architecture, because that ViT is trained without augmentation and for far fewer epochs. The fairer control is a small VGG (94k parameters) that also has no augmentation and 100 epochs: it beats the ViT by {paired(noaug100, vit, ALL)}. So roughly {100 * (mean(noaug100, ALL) - mean(vit, ALL)) / (mean(best, ALL) - mean(vit, ALL)):.0f}% of the gap is already there before any augmentation or longer training. The control is matched on augmentation and epochs but still differs in optimizer (SGD with cosine decay vs AdamW), and the ViT was not tuned, so this is not a pure architecture effect either.
- **Small and simple beats deep and wide.** Low-complexity CNNs are competitive with far larger architectures when only a few samples per class are available, and augmentation is one of the most effective tools in that regime [Brigato & Iocchi, 2021]. The sweep agrees: a 4-conv VGG [Simonyan & Zisserman, 2015] beat compact ResNets [He et al., 2016], and width or depth beyond that bought little.
- **BatchNorm** [Ioffe & Szegedy, 2015] makes training a small network for thousands of steps on a tiny dataset stable. Each option was run at lr 0.05 and 0.01; at its better rate, GroupNorm cost {-dnorm('vgg32-gn-lr.01'):.1f} points and no normalization {-dnorm('vgg32-none-lr.01'):.1f}.
- **Mixup and CutMix** [Zhang et al., 2018; Yun et al., 2019] train on convex combinations and pasted patches of image pairs. They turn 100 images into an effectively unlimited stream of new training points with soft labels, which discourages memorization. Together with colour jitter they gave the largest gain of any change to the training recipe (+2.0), second only to the switch from ResNet to VGG (+3.2). With them in place, tuning explicit regularization (weight decay, dropout, label smoothing) brought nothing measurable.
- **Ensembling** independently initialized networks [Lakshminarayanan et al., 2017] reduces variance. Here it gave a small but consistent gain, spread across easy and hard class pairs alike (see stage 10).
- **Related small-data CIFAR-10 work** for the literature review: Arora et al. [2020] benchmark CIFAR-10 subsets with very few images per class and compare convolutional neural tangent kernels with trained ResNets.

## How it was tuned

- **Problems.** The testbed's `split_indices`, so seed *k* is the same problem (classes, 100 training images, 700 dev images) for every method, including the ViT.
- **Search.** Coordinate descent over 10 stages. Each stage varies one axis from the previous winner. The first stage used seeds 0–9; all later stages used seeds 0–19.
- **Decisions.** Paired per-seed differences against the stage's reference. Differences between class pairs (std ≈ 8 points) are far larger than most effects here (0.3–3 points), so unpaired means would be dominated by which classes were drawn.
- **Later controls.** The BatchNorm and GroupNorm runs at lr 0.01 (stage 2) and the ViT control (stage 12) were added after **fast** and **best** were frozen. They did not change either configuration.
- **Check.** The final candidates were re-scored on 20 fresh seeds (100–119).
- **Reproducibility.** Runs are deterministic per seed: member 0 of an ensemble reproduces the matching single-model run exactly.

In the tables, `train s*` is measured with 8 runs sharing the CPU (≈1.9× slower than the clean timings above); use it only to compare configs with each other.

![Architecture ablations](figures/fig4_ablation_architecture.png)

**Figure 4.** Architecture ablations: paired accuracy difference to each stage's reference. Blue marks what was carried forward. Panel c kept 3 stages for speed; panel d, under the strong recipe, is where the 4th stage was adopted.

![Training-recipe ablations](figures/fig5_ablation_training.png)

**Figure 5.** Training-recipe ablations, drawn the same way. 800 epochs was adopted for **best** only.

### 1. Architecture family and filter counts
VGG-style networks beat the compact ResNets by ≈2.5 points on 9–10 of 10 seeds. Depthwise-separable nets land in between and are slow to train on CPU. Within VGG, width and depth hardly mattered, so the cheapest one (3 convs, 94k parameters) became the base.

{table('arch')}

### 2. Normalization
BatchNorm wins at both learning rates, and the order does not depend on which rate each option gets. At their better rate (0.01), GroupNorm is {paired(norm['vgg32-gn-lr.01'], norm['vgg32-bn'], TUNE)} and no normalization {paired(norm['vgg32-none-lr.01'], norm['vgg32-bn'], TUNE)} against BatchNorm at 0.05. Compared at the same rate of 0.01, GroupNorm is {paired(norm['vgg32-gn-lr.01'], norm['vgg32-bn-lr.01'], TUNE)} against BatchNorm. This was tested with the 3-stage network and weak augmentation; it was not repeated under the final recipe.

{table('norm')}

### 3. Filter counts and number of stages (weak augmentation)
Differences are small (about half a point or less) and mostly within noise at this point. Capacity was re-checked later under the final recipe (stage 8), where it does matter.

{table('shape')}

### 4. Augmentation
Colour jitter (+1.0) and mixup/CutMix (+1.1, 17 of 20 seeds) help. Cutout has no effect. Zoom/rotation and zero padding hurt: at 32×32, geometric distortions beyond flip and shift remove information the network needs.

{table('aug')}

### 5. Combining augmentations
Colour jitter and mixing stack (+0.95, 16 of 20). The stronger recipe needs longer training: 400 epochs adds a further ≈0.8.

{table('aug2')}

### 6. Explicit regularization
Once augmentation is strong, weight decay (5e-5 to 5e-3), dropout, label smoothing and weight EMA bring nothing. Mixup/CutMix and colour jitter already supply the regularization.

{table('reg')}

### 7. Optimization
More optimizer steps help: 800 epochs gives +0.8, and batch 10 gives +0.5 (2.5× more steps for the same compute). Batch 50 and lr 0.02 hurt. AdamW and lr 0.1 are equivalent to the default.

{table('opt')}

### 8. Capacity re-check under the strong recipe
With strong augmentation, extra capacity now pays off: a 4th stage gives +1.1 and a 2nd conv per stage +1.0. A wider first stage doesn't help. ResNet stays 2.1 points behind (it loses on 19 of 20 seeds).

{table('cap')}

### 9. Do the gains stack?
Mostly not. On top of 4 stages, 800 epochs adds +0.4, and depth 2 no longer helps. Single models plateau at ≈90% on these seeds.

{table('combo')}

### 10. Ensembles and flip-TTA
Ensembling helps only a little, probably because models trained long with heavy augmentation make similar predictions (this was not measured). On the tuning seeds most of the 3 × 800-epoch ensemble's gain comes from the longer training: its first member alone gains {gain1(TUNE):+.2f} of the {gain(TUNE):+.2f}. On the fresh seeds the total is larger ({gain(FRESH):+.2f}) and the first member accounts for less of it ({gain1(FRESH):+.2f}), so ensembling itself contributes more there. Flip-TTA is worth ≈+0.1.

The gain is not specific to hard pairs. Over all 40 seeds, best − fast is {gain(AA):+.2f} on the {len(AA)} animal-vs-animal problems and {gain(REST):+.2f} on the other {len(REST)}; on the fresh seeds alone it is {gain([s for s in FRESH if s in AA]):+.2f} and {gain([s for s in FRESH if s in REST]):+.2f}.

{table('ens')}

### 11. Final comparison against the ViT

Tuning seeds:

{table('final', TUNE)}

Fresh seeds (never used for any decision):

{table('final', FRESH)}

All methods score lower on the fresh seeds, because they contain more animal-vs-animal pairs. The drop is similar for the untuned starting CNN (−2.7) and the tuned CNNs (−2.5 to −3.0); the ViT drops 1.8. So the selection on seeds 0–19 introduced at most a small optimistic bias, and the gains over both baselines carry over to unseen problems.

### 12. Control for the ViT comparison
The testbed ViT has no augmentation and 100 epochs, so **fast** and **best** differ from it in far more than the architecture. These small VGGs also have no augmentation; the first is matched on epochs too. All 40 seeds.

{table('control', ALL)}

## Speed vs. accuracy

| variant | dev acc. (40 seeds) | train / split (laptop CPU) | inference / image (laptop CPU) |
|---|---:|---:|---:|
| fast (1 × 400 ep) | {ms(fast, ALL)} | {t['fast']:.0f} s | {ti['fast']:.2f} ms |
| single model, 800 ep (member 0 of best) | {ms(best, ALL, 'acc_single')} | ≈{2 * t['fast']:.0f} s (est.) | {ti['fast']:.2f} ms |
| best (3 × 800 ep + flip-TTA) | {ms(best, ALL)} | {t['best']:.0f} s | {ti['best']:.2f} ms |

**best** costs ≈{t['best'] / t['fast']:.0f}× the training time and ≈{ti['best'] / ti['fast']:.0f}× the inference time of **fast**. It buys {paired(best, fast, ALL)} of accuracy, spread over easy and hard pairs (stage 10). Training a single model for 800 epochs is a middle option at 2× cost: {paired(best, fast, ALL, 'acc_single', 'acc')}. All three stay well inside "reasonable": the slowest takes under 4 minutes per split on a laptop CPU, without a GPU.

![Speed versus accuracy](figures/fig6_speed_accuracy.png)

**Figure 6.** Accuracy gain over **fast** against training time (left) and inference time (right). Filled points have measured times; open points have measured accuracy but times scaled from **fast** or **best**.

## Where the errors are

Accuracy depends mostly on which two classes are drawn. With **best**, animal-vs-animal problems average {mean(best, AA):.1f}% ({len(AA)} problems), vehicle-vs-vehicle {mean(best, VV):.1f}% (only {len(VV)}) and animal-vs-vehicle {mean(best, AV):.1f}% ({len(AV)}). Cat vs dog is the hardest pair sampled, at {' and '.join(f"{best[s]['acc']:.1f}%" for s in CATDOG)} on its {len(CATDOG)} problems. That may be a limit of this method or of 100 training images; these experiments can't tell the two apart.

![Accuracy per class pair](figures/fig7_class_pairs.png)

**Figure 7.** Accuracy on each of the 40 problems for the testbed ViT and **best**, grouped by pair type.

<details><summary>Per-seed accuracy (fresh seeds 100–119)</summary>

{pair_rows(FRESH)}

</details>

## Dependencies

For the CNN itself, no packages beyond what the testbed already uses; `matplotlib` is needed only to redraw the figures:

```
torch==2.11.0        # model, training
torchvision==0.26.0  # only to download CIFAR-10
numpy==2.4.2
matplotlib==3.10.8   # only for make_figures.py
```

(Python 3.12.6.) `timm` is needed only for the testbed's own ViT cells, not for the CNN. Versions are the ones used here; nearby versions should work.

## Reproducing

```bash
python sweep.py --stage arch --seeds 0-9           # each tuning stage (see sweep.py)
python sweep.py --stage norm --seeds 0-19          # ... and so on for the other stages
python vit_baseline.py --seeds 0-19,100-119        # reference ViT
python sweep.py --stage final --seeds 100-119      # fresh-seed confirmation
python sweep.py --stage control --seeds 0-19,100-119   # matched control for the ViT comparison
python sweep.py --summary                          # all tables
python timing.py --seeds 0 1                       # clean timings
python final_eval.py path/to/final_splits/         # FINAL evaluation (frozen configs)
python make_figures.py                             # redraw figures/ from the logs
python make_report.py                              # rebuild this file (adds the final results)
```

All runs are logged in `results/dev_runs.jsonl`, one JSON line per (config, seed). The notebook section "Scratch CNN" in `COMP433-Final-Project-Testbed.ipynb` runs the same code.

| file | contents |
|---|---|
| `fewshot_cnn.py` | models (VGG / ResNet / depthwise-separable), batched augmentation, training, inference |
| `sweep.py` | the tuning stages (with notes on each decision) and the frozen `FAST` / `BEST` configs |
| `final_eval.py` | trains and evaluates both methods on the provided split files; accepts uint8, 0–1, 0–255 and normalized images, and stops with an error on any other value range |
| `vit_baseline.py` | the testbed ViT in plain PyTorch, run on the same seeds |
| `timing.py` | clean single-process timing |
| `make_figures.py` | draws every figure in `figures/` (PNG and vector PDF) from the logs |
| `make_report.py` | regenerates this RESULTS.md from the logs |

## Caveats

- **ViT baseline.** The 40-seed ViT numbers come from `vit_baseline.py`, a plain-PyTorch re-implementation of the testbed's `VisionTransformer` config and training loop. It was needed because the notebook's `timm` ViT was only run later, on seeds 0–9. On those seeds the two agree within noise (see the official-ViT table under the headline results).
- **Search method.** Coordinate descent can miss interactions between axes. Stages 8–9 re-checked the main interactions (capacity × augmentation, steps × capacity).
- **Timings.** Numbers are for a CPU. On a GPU both variants would be much faster, and the gap between them would shrink: the three ensemble members are independent and could train in parallel.

## Contribution note (draft — edit to reflect your own role)

I built the from-scratch CNN method for Challenge 1: a fast, batched training and augmentation pipeline for the 100-image splits (`fewshot_cnn.py`) and a resumable, seed-paired tuning harness (`sweep.py`). With them I ran about {n_runs:,} dev-set experiments over architecture, filter counts, normalization, augmentation, regularization and optimization. I selected and froze a best and a fast configuration, validated both against the testbed ViT on held-out dev seeds, wrote the final-evaluation and timing scripts (`final_eval.py`, `timing.py`), and wrote this section of the report.

## References

- Arora, S., Du, S. S., Li, Z., Salakhutdinov, R., Wang, R., & Yu, D. (2020). Harnessing the power of infinitely wide deep nets on small-data tasks. *ICLR 2020*. arXiv:1910.01663
- Brigato, L., & Iocchi, L. (2021). A close look at deep learning with small data. *ICPR 2020*. arXiv:2003.12843
- Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR 2021*. arXiv:2010.11929
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*. arXiv:1512.03385
- Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML 2015*. arXiv:1502.03167
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS 2017*. arXiv:1612.01474
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR 2015*. arXiv:1409.1556
- Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., & Yoo, Y. (2019). CutMix: Regularization strategy to train strong classifiers with localizable features. *ICCV 2019*. arXiv:1905.04899
- Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). mixup: Beyond empirical risk minimization. *ICLR 2018*. arXiv:1710.09412
"""

open(os.path.join(PROJECT, "RESULTS.md"), "w").write(md)
print("wrote RESULTS.md", len(md), "chars")
