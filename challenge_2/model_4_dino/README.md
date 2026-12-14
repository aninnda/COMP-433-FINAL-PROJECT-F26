# Challenge 2, model 4: Frozen self-supervised DINO transfer

**Fouad Elian, 40273045**

[dino_vit_small.ipynb](dino_vit_small.ipynb) contains the complete method, development experiments,
recorded official results and final evaluator. It runs in Jupyter or Colab.
The package cell installs dependencies, and CIFAR-10 downloads on first use.
The original ImageNet DINO checkpoint also downloads automatically.

No other project code files are required. Development uses seeds 0–9 by default.
The optional official evaluation requires the instructor's
`COMP433-Final-Project-Splits-2026.zip` or its extracted `splits/` directory and
`RUN_OFFICIAL_FINAL = True`. Data and model downloads are runtime inputs,
not repository files. New result files are generated locally by the notebook.
