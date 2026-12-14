# Fouad Elian, 40273045: Challenge 1

## Method and development experiments

Fixed HOG descriptors summarize local edge orientations, while RGB histograms summarize
color [1]. Seven representations were explored: raw pixels, 8/16-bin RGB
histograms, HOG with 4/8-pixel cells, and the two HOG variants concatenated with
8-bin color histograms. HOG uses 9 orientations, 2x2-cell blocks, L2-Hys
normalization and `channel_axis=-1`. Per-channel histogram counts are normalized
by image pixel count. The selected representation has 324 HOG and 24 color values.

A StandardScaler and SVM form one pipeline [2]. The scaler is fitted only on
the instance's 100 training feature vectors. Linear/RBF kernels and
C in {0.01, 0.1, 1, 10, 100} yield 70 configurations, evaluated on the same ten
development instances. The selected setting is HOG with 8-pixel cells plus
8-bin color histograms, RBF kernel, C=10 and gamma="scale".

The untuned raw-pixel linear SVM with C=1 scores 75.77% mean development accuracy;
HOG alone reaches 86.41%; HOG plus color reaches 87.61% with a 5.41 percentage
point population SD. The selected HOG/color linear variant reaches 84.09%.
These are validation-selected development results, not final test scores.
`figures/challenge1_ablation.png` shows the feature comparison.

## Official final evaluation

The setting was frozen from the November 29 development runs, before receiving
the instructor's December 4 split archive. All **50 instances**, split-01 through
split-50, were evaluated without test-based tuning. Each instance fits on the
specified 100 training images and predicts all 2,000 official test images.
Labels follow `classes_original` and `label_mapping` in each JSON file.

**Final accuracy: 82.34% mean ± 8.37 percentage points population SD.**

Per-instance scores and prediction paths are in `results/final_eval.csv` and
`.json`; `results/final_eval.md` provides the complete table. These final scores
are separate from the development values above.

## Timing and tradeoffs

Full uncached feature extraction, scaler/classifier fitting and prediction were
measured across all 50 final instances: mean adaptation **0.0536 s** per
instance, mean amortized inference **0.5259 ms/image**. Hardware is recorded
in `results/final_eval.json`. First descriptor import/warmup and image loading
are outside these feature-plus-classifier measurements.

The final mean is lower than the selected ten-instance development mean, and
lower than Aninnda's best scratch CNN (88.11% ± 7.21 pp).
The fixed descriptor model is a lightweight classical alternative; it is not the
highest-accuracy Challenge 1 method in the implemented team comparison. The
official results did not trigger a new feature or hyperparameter search.

## Relation to course material

Training-only standardization, pipelines and validation-based model selection follow Lecture 6, p. 20, and Lab 2. HOG and SVM follow the external references below.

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

[1] Dalal and Triggs (2005), Histograms of Oriented Gradients for Human Detection.
https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf

[2] Cortes and Vapnik (1995), Support-vector networks.
https://doi.org/10.1007/BF00994018

Instructor sources: original COMP433-Final-Project instructions and testbed;
COMP433-Final-Project-Splits-2026, README and manifest version 2026-12-04.
Course materials and teammate comparison sources are listed in `FOUAD_USAGE.md`.
