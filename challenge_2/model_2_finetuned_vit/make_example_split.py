"""
Write an example split file in the format final_eval.py reads, so the final
evaluation can be tried before the official files are available.

The images come from the CIFAR-10 *training* set (a testbed development split),
never the test set, so the resulting accuracy is a development number.

    python make_example_split.py [seed]      ->  example_splits/seed_<seed>.npz
"""
import os
import sys

import numpy as np

import finetune_vit as m

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 100
x, y = m.load_cifar10(True)
classes, tr, va = m.split_indices(y, seed)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_splits")
os.makedirs(out, exist_ok=True)
path = os.path.join(out, f"seed_{seed}.npz")
np.savez(path, x_train=x[tr], y_train=y[tr], x_test=x[va], y_test=y[va])
print("wrote", path, "classes", [m.CIFAR10_CLASSES[int(c)] for c in classes])
