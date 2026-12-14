# Challenge 1, model 3: handcrafted features and SVM

Fouad Elian, 40273045. Fixed HOG and RGB histogram features, training-only
standardization, and an RBF SVM. No pretrained weights or external training data.
The frozen setting is `hog8_color8`, `C=10`, `kernel=rbf`, selected on development
seeds 0–9 before receiving the official splits.

## Install

Python 3.12, from this folder:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\python` and `.venv\Scripts\pip`.
This method does not require PyTorch. CIFAR-10 downloads on first use.

## Official final evaluation

Unzip the instructor's archive. Pass its **splits** subfolder:

```bash
.venv/bin/python final_eval.py /path/to/COMP433-Final-Project-Splits-2026/splits
```

Outputs match the team layout: `results/final_eval.json`, `.md`, `.csv`, and
`results/predictions/<split>_best/`. Each prediction NPZ contains original CIFAR
labels (`pred`), official 0/1 labels (`pred01`), and the ordered class IDs (`classes`).
SVM probabilities are not fabricated; this classifier returns class decisions.
Training uses only that file's 100 images. Test indices address the official
**test** partition, and `classes_original` controls the official label mapping.
The provided `final_splits.npz` is an index bundle, not an image-array NPZ; use
its companion JSON files. Image-array NPZ files also work (see `experiment.py`).

## Development and checks

```bash
.venv/bin/python experiment.py dev --challenge 1 --data-root data --output results/rerun
.venv/bin/python -m unittest -v test_protocol.py
```

The development run compares 70 settings on ten testbed splits: 50 training and
350 validation images per class. `results/development/` contains the original
measured tuning records and exact split indices. `figures/` contains ablations.
`REPORT.md` explains results, limitations, references and course connections.
No further search is run during final evaluation.

`experiment.py` is the same shared implementation in both of Fouad's folders;
imports for the other challenge are lazy. `final_eval.py` fixes this folder to
Challenge 1 and its supplied selected configuration.
