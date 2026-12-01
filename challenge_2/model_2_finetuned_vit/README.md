# Challenge 2, model 2: partial / full fine-tuning of a pretrained ViT

A ViT pretrained on ImageNet-21k and fine-tuned on ImageNet-1k (never CIFAR-10). The 2-class head is first fitted by logistic regression on frozen features, then all blocks are fine-tuned on the 100 images of each problem with a low learning rate, flips and random crops.

Three frozen methods (`FINAL_METHODS` in `sweep.py`); training time per problem on an M2 Pro GPU / CPU:

- `best`: ViT-Small, 20 epochs (27 s / 82 s)
- `fast`: ViT-Small, 10 epochs (14 s / 42 s)
- `tiny`: ViT-Tiny, 20 epochs (11 s / 38 s)

## 1. Install

Python 3.12. From this folder:

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows use `.venv\Scripts\python` and `.venv\Scripts\pip`. The first run downloads CIFAR-10 (170 MB, to `./data`, unless the repository root has a `data/` folder) and the pretrained weights from Hugging Face (about 20 MB for ViT-Tiny, 90 MB for ViT-Small).

CUDA, Apple GPU (MPS) or CPU is picked automatically; `FT_DEVICE=cpu` forces the CPU. `torch` is pinned to 2.8.0 because newer versions dropped the Apple GPU on macOS 13. On Colab, `pip install timm==1.0.30` may be enough. CUDA and Colab have not been tested.

## 2. Final evaluation

With the instructor's files:

```
.venv/bin/python final_eval.py <split files or folder>
```

It trains on each file's 100 images only, then writes `results/final_eval.json`, `results/final_eval.md` (accuracy, training time, inference time, hardware) and `results/predictions/`. Use `--methods fast` to run one method. Accepted formats are listed at the top of `final_eval.py`.

To try it without the official files (about a minute on a GPU, development images only):

```
.venv/bin/python make_example_split.py
.venv/bin/python final_eval.py example_splits --methods fast --out results/example_eval.json --pred-dir results/example_predictions
```

## 3. Reproduce the experiments

Run logs are not in the repository; `sweep.py` writes them to `results/dev_runs.jsonl` and skips finished runs. The complete sweep takes about 9 hours on an M2 Pro GPU.

```
.venv/bin/python check_pipeline.py                   # sanity checks (~1 min on a GPU)
.venv/bin/python sweep.py --stage depth              # one stage (stage names are in sweep.py)
.venv/bin/python sweep.py --summary --stage depth    # its table
.venv/bin/python sweep.py --stage final --seeds 0-19,100-139   # final comparison
.venv/bin/python timing.py                           # clean timings; FT_DEVICE=cpu for the CPU
.venv/bin/python make_figures.py                     # figures; needs the logs of every stage and timing.py
.venv/bin/python official_baseline.py                # testbed baseline; needs the instructor's notebook in this folder
```

## Files

`finetune_vit.py` method · `final_eval.py` final evaluation · `sweep.py` experiments and frozen settings · `timing.py` · `make_figures.py` · `check_pipeline.py` · `official_baseline.py`
