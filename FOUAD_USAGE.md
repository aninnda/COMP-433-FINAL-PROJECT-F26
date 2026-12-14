# Classical features and self-supervised transfer
**Fouad Elian, 40273045**

The implementation contains two self-contained methods:

- `challenge_1/model_3_classical_features/`: HOG/color descriptors, training-only standardization and an RBF SVM with C=10.
- `challenge_2/model_4_dino/`: frozen ImageNet-1k DINO ViT-S/16 features, per-image L2 normalization and logistic regression with C=10.

Each includes evaluation code, dependencies, a report section, development
records, figures and final results. The evaluator accepts the official `splits/`
folder and fits each instance on its own 100 training images. Predictions retain
original class IDs and official 0/1 labels. DINO feature caching reuses frozen
representations without labels or classifier parameters; complete uncached
timing is measured separately on the first official instance.

## Relation to course material

| Concept | Course material |
|---|---|
| Training-only standardization | Lecture 6, p. 20; Lab 2, Feature scaling without data leakage |
| Logistic regression, nearest neighbors and pipelines | Lab 2 classification and model selection deck |
| Validation and regularization | Lab 2, Parameters and hyperparameters; Choosing a hyperparameter on validation data |
| Frozen-backbone transfer learning | Lecture 11, pp. 15, 18 and 20 |
| Linear probes and nearest-neighbor evaluation | Lecture 7 (2), p. 35 |
| Attention and visual transformers | Lecture 9 (3), pp. 29–30 and 39 |

These course concepts are combined with the HOG, SVM and DINO methods in the
cited papers. DINO's released ImageNet encoder is used as a fixed representation;
its self-supervised training algorithm is not reproduced. The task-specific
component is a logistic regression classifier.


## Comparison protocol

The comparison uses the same 50 official split IDs as Aninnda's scratch CNN and
fine-tuned ViT. Their values come from repository commit
`e80150145cc9c316c8e150a47199587aff7fc03e`. Development means over different
seed sets are not paired comparisons. Hardware also differs: these measurements
use an AMD EPYC CPU, while Aninnda's measurements use an Apple M2 Pro.
