# Challenge 2, model 4: self-supervised DINO transfer

Fouad Elian, 40273045. Original DINO ViT-S/16 pretrained on ImageNet-1k, kept
frozen, with per-image L2 normalization and logistic regression (`C=10`).
The configuration was selected on development seeds 0–9 before receiving the
official splits. Every instance fits a fresh classifier on its own 100 images.
No CIFAR-pretrained checkpoint or adaptation across instances is used.

## Install

Python 3.12. Use a separate environment as in the other team folders.

```bash
python3.12 -m venv .venv
# CPU Linux/Windows: install the CPU wheels first to avoid CUDA downloads.
.venv/bin/pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

For CUDA or macOS, install an appropriate PyTorch/torchvision pair from the
official PyTorch instructions instead. The exact tested environment is in the
results metadata. CPU was tested here; CUDA and Apple MPS support are unverified.
On Colab, use its existing PyTorch/torchvision and install the other dependencies.

## Official final evaluation

```bash
.venv/bin/python final_eval.py /path/to/COMP433-Final-Project-Splits-2026/splits
```

This default measures uncached feature extraction, classifier fitting and
inference for every split. The same frozen encoder can be reused, while fitted
classifiers never are. Model download, construction and synthetic warmup are
recorded separately from per-instance adaptation.

For faster evaluation on CPU:

```bash
.venv/bin/python final_eval.py /path/to/COMP433-Final-Project-Splits-2026/splits --feature-cache data/official_dino_features.npz
```

This computes each image's deterministic frozen features once, without labels.
It saves exact accuracy for all supplied splits but deliberately leaves full
per-split times blank. The first split is also run with uncached extraction to
measure the complete pipeline; `--benchmark-instances N` increases that count.
Those separate benchmarks must be identified when quoting times. Cache-read
times are never reported as complete encoder inference times. Cache provenance
includes the checkpoint hash and preprocessing settings.

Outputs match the team layout: `results/final_eval.json`, `.md`, `.csv`, and
`results/predictions/<split>_best/`. Prediction NPZs contain original class labels
(`pred`), the official 0/1 labels (`pred01`), and the ordered `classes`.
Use the archive's `splits/` JSON files; its `final_splits.npz` contains indices,
not image arrays. Class order follows the instructor's mapping.

## Development

```bash
.venv/bin/python experiment.py dev --challenge 2 --data-root data --output results/rerun
```

Fifteen classifier settings are compared on the same ten development instances
as Fouad's Challenge 1 method. The original tuning records and ablation figures
are included. No classifier or regularization setting is chosen from final scores.
`REPORT.md` documents the method, accuracy, timing scope, references and course
connections. `experiment.py` is the same shared implementation in both of
Fouad's model folders, with lazy imports for optional model dependencies.
