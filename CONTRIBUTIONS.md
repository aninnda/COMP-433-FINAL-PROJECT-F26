# Contribution section

**Aninnda Kumar Datta, 40298954: Model 2 in both challenges**


**Challenge 1, CNN trained from scratch.** Aninnda was responsible for the from-scratch CNN: the training and augmentation pipeline for the 100-image problems, the tuning experiments (about 1,250 development runs over 61 configurations, covering architecture, normalization, augmentation, regularization and optimization), and the frozen *best* and *fast* configurations. This included the comparison with the testbed ViT on development problems not used for tuning, the timing measurements, the final-evaluation script, the evaluation on the 50 official splits and the corresponding report section.


**Challenge 2, partial and full fine-tuning of a pretrained ViT.** Aninnda was responsible for the fine-tuning method: unfreezing depth, head initialization, learning-rate schedules, layer-wise decay, augmentation and the choice of backbone, studied in about 3,000 development runs over 127 configurations. This included the validation protocol (20 tuning problems, 40 further problems used only after the methods were frozen), the *best* and *fast* configurations, GPU and CPU timing, the figures, the final-evaluation script, the evaluation on the 50 official splits and the corresponding report section.


**Shared work.** Aninnda set up the team's GitHub repository and folder structure, and prepared summary files with the accuracy and timing of both methods for the team's comparison charts.

**Fouad Elian, 40273045: Model 3 in Challenge 1 and Model 4 in Challenge 2**

My contribution covers the handcrafted HOG/color feature and SVM method and
the frozen self-supervised DINO method. It includes development experiments,
training-only preprocessing, checkpoint provenance, figures, report sections
and evaluation on all 50 official instances. The evaluation code preserves the
official label mapping and save predictions, accuracy and timing metadata.
Hyperparameters remain fixed from the development experiments.

**Use of AI tools.** OpenAI Codex supported code development, experiment
execution, verification and report drafting.
