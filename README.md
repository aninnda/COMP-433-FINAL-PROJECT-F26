# COMP 433 Final Project (F26)

Classifying two CIFAR-10 classes from 50 training images each.

- **Challenge 1** (`challenge_1/`): no external data or pretrained models.
- **Challenge 2** (`challenge_2/`): external data and pretrained models allowed, nothing pretrained on CIFAR-10.

Each challenge has four models, one folder per model. A finished folder is self-contained: code for the experiments and the final evaluation, dependencies, and instructions.

```
challenge_1/
  model_1_todo/
  model_2_scratch_cnn/       VGG-style CNN from scratch
  model_3_todo/
  model_4_metric_fewshot/    scratch prototypical/few-shot ViT
challenge_2/
  model_1_todo/
  model_2_finetuned_vit/     partial / full fine-tuning of a pretrained ViT
  model_3_convnext_tiny/     pretrained ConvNeXt-Tiny
  model_4_todo/
```

## Run a model

Every model folder has its own `README.md` (instructions), `requirements.txt` (exact versions) and `final_eval.py` (official split files). From a model folder:

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python final_eval.py <split files or folder>
```

Use one environment per model: the two finished models pin different PyTorch versions. Datasets are not in the repository and are downloaded on first use. The instructor's testbed notebook is not redistributed here.

## Team
Aninnda Kumar Datta 40298954

Contributions of each member: `CONTRIBUTIONS.md`.
