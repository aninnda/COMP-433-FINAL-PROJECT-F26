# Fouad Elian, 40273045: Challenge 2

## Method and development experiments

The original DINO ViT-S/16 encoder was pretrained by self-supervision on
ImageNet-1k [1,2]. Its released backbone checkpoint is loaded with a verified
SHA-256 hash and strict state-dictionary matching. All 21,665,664 encoder
parameters remain frozen. No DINO pretraining or CIFAR encoder fine-tuning is run.

Preprocessing uses bicubic resize of the short edge to 256, center crop 224,
and ImageNet normalization. Each image yields a 384-dimensional class-token
embedding. Per-image L2 normalization precedes the fitted classifier; it learns
no statistics from other images or test labels.

Development compares class prototypes, cosine k-NN with k in {1,3,5,9}, logistic
regression and linear SVM with C in {0.01,0.1,1,10,100}: 15 settings and 150 fits.
One configuration is selected by mean accuracy over seeds 0–9: logistic
regression with C=10. It scores 99.50% ± 0.47 pp on development data; prototypes
score 99.41%, and the best linear SVM 99.44%. These small differences are
descriptive validation results, not evidence of a universally better classifier.
`figures/challenge2_ablation.png` shows the head comparison.

Original DINO is used instead of the DINOv2 example in the team plan to retain
clear ImageNet-only checkpoint provenance. This provides a self-supervised representation, distinct from the supervised ViT method.

## Official final evaluation

The setting was frozen from the November 29 development runs, before receiving
the instructor's December 4 split archive. All **50 instances**, split-01 through
split-50, were evaluated without test-based tuning. Each instance fits on the
specified 100 training images and predicts all 2,000 official test images.
Labels follow `classes_original` and `label_mapping` in each JSON file.

**Final accuracy: 98.42% mean ± 1.93 percentage points population SD.**

Per-instance scores and prediction paths are in `results/final_eval.csv` and
`.json`; `results/final_eval.md` provides the complete table. These final scores
are separate from the development values above.

## Timing and tradeoffs

Frozen image features were cached for the 50-instance accuracy run. Every
instance still fits a new logistic classifier on only its own 100 training
embeddings. Test-image embeddings and features reused across instances do not
update the encoder, classifier parameters or normalization statistics.

The full uncached pipeline was measured separately on **split-01.json**:
adaptation **7.3588 s**, inference for its 2,000 images
**149.1240 s**, or **74.5620 ms/image**.
Cached and uncached predictions matched exactly for this benchmark. These are
one-instance timing measurements, **not mean timings over 50 instances**.
Per-split cached times are blank rather than misleadingly reported as full
encoder speed. Download, model construction and synthetic warmup are excluded
from per-instance adaptation, and recorded separately.

The comparison uses the same 50 official split files as Aninnda's best
fine-tuned ViT, whose repository record reports 99.36% ± 1.00 pp.
Those teammate experiments were not rerun here. The models differ in pretraining
procedure, adaptation strategy and architecture settings, so the comparison does
not isolate the causal effect of self-supervision. Speed numbers use different
hardware and must not be treated as a controlled cross-machine benchmark.
The handcrafted model is a lower-compute alternative on the exact same final
splits: Challenge 2 permits external data but does not require it, so that
training-only method is also admissible there. Its measured accuracy and timing
are reported separately under Challenge 1 rather than counted as another new
pretrained method.

## Relation to course material

Frozen-feature transfer follows Lecture 11, pp. 15, 18 and 20. Logistic regression and k-NN appear in Lab 2; visual transformers appear in Lecture 9, p. 39. The original DINO checkpoint follows the external references below; its pretraining is not reproduced here.

## Reproducibility and contribution

`README.md` gives installation, development and final-evaluation commands.
`requirements.txt` records the tested dependencies. The original raw development
records, summaries and exact split indices are included. A reproducibility check
reproduced all 850 original development accuracies across the two methods
(DINO head checks reused the previously verified frozen embedding caches).

This contribution includes the method implementation, tuning experiments,
figures, report section and official evaluation. OpenAI Codex supported
implementation, experiment execution, verification and drafting.

## Sources

[1] Caron et al. (2021), Emerging Properties in Self-Supervised Vision Transformers.
https://arxiv.org/abs/2104.14294

[2] Original DINO checkpoint and evaluation preprocessing.
https://github.com/facebookresearch/dino
https://github.com/facebookresearch/dino/blob/main/eval_knn.py

Instructor sources: original COMP433-Final-Project instructions and testbed;
COMP433-Final-Project-Splits-2026, README and manifest version 2026-12-04.
Course materials and teammate comparison sources are listed in `FOUAD_USAGE.md`.
