# Challenge 1, model 2: CNN trained from scratch

A small VGG-style CNN trained only on the 100 images of each problem, with flips, shifts, color jitter, mixup and CutMix. No external data and no pretrained weights.

Two frozen methods (`FAST` and `BEST` in `sweep.py`):

- `best`: 800 epochs, 3-model ensemble, flip averaging (about 4 minutes of training per problem on an M2 Pro CPU)
- `fast`: one model, 400 epochs (about 40 seconds)

## 1. Install

Python 3.12. From this folder:

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows use `.venv\Scripts\python` and `.venv\Scripts\pip`. CIFAR-10 (170 MB) is downloaded to `./data` the first time it is needed. Everything runs on the CPU.

## 2. Final evaluation

With the instructor's files:

```
.venv/bin/python final_eval.py <split files or folder>
```

It trains on each file's 100 images only, then writes `results/final_eval.json`, `results/final_eval.md` (accuracy, training time, inference time, hardware) and `results/predictions/`. Use `--methods fast` or `--methods best` to run one method. Accepted formats are listed at the top of `final_eval.py`.

To try it without the official files (about a minute, development images only):

```
.venv/bin/python make_example_split.py
.venv/bin/python final_eval.py example_splits --methods fast --out results/example_eval.json --pred-dir results/example_predictions
```

## 3. Reproduce the experiments

Run logs are not in the repository; `sweep.py` writes them to `results/dev_runs.jsonl` and skips finished runs. The complete sweep takes many hours on a laptop CPU.

```
.venv/bin/python sweep.py --stage arch --seeds 0-9   # one stage (stage names are in sweep.py)
.venv/bin/python sweep.py --summary --stage arch     # its table
.venv/bin/python vit_baseline.py --help              # re-implemented testbed ViT
.venv/bin/python timing.py                           # clean timings
.venv/bin/python make_figures.py                     # figures; needs the logs of every stage
.venv/bin/python make_report.py                      # writes RESULTS.md; needs logs and figures
```

## Files

`fewshot_cnn.py` method · `final_eval.py` final evaluation · `sweep.py` experiments and frozen settings · `vit_baseline.py` re-implemented testbed ViT · `timing.py` · `make_figures.py` · `make_report.py`
