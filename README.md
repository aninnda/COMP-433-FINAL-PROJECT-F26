# COMP 433 Final Project (F26)

Classifying two CIFAR-10 classes from 50 training images each.

- **Challenge 1** (`challenge_1/`): no external data or pretrained models.
- **Challenge 2** (`challenge_2/`): external data and pretrained models allowed, nothing pretrained on CIFAR-10.

Each challenge has four models, one folder per model. A finished folder is self-contained: code for the experiments and the final evaluation, dependencies, and instructions.

```
challenge_1/
  model_1_todo/
  model_2_scratch_cnn/       VGG-style CNN from scratch
  model_3_classical_features/ HOG/color features + SVM
  model_4_metric_fewshot/    scratch prototypical/few-shot ViT
challenge_2/
  model_1_todo/
  model_2_finetuned_vit/     partial / full fine-tuning of a pretrained ViT
  model_3_convnext_tiny/     pretrained ConvNeXt-Tiny
  model_4_dino/              frozen DINO + logistic regression
```

## Run a model

Each model folder includes a README. Notebook-based methods run in Jupyter or Colab using their dependency cells. Script-based methods provide dependencies and evaluation commands in their README. For a script-based method:

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python final_eval.py <split files or folder>
```

Use one environment per model: the model folders use different dependency versions. Datasets are not in the repository and are downloaded on first use. The instructor's testbed notebook is not redistributed here.

## Team
Aninnda Kumar Datta 40298954


Junior Boni  40287501


Fouad Elian 40273045


Adam Fulleringer 40225794

Contributions of each member: `CONTRIBUTIONS.md`.
