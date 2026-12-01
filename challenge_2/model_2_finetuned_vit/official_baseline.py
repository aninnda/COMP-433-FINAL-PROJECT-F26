"""
Run the testbed's own Challenge 2 cells, unmodified, as the reference baseline
(frozen ViT-Tiny, new head, AdamW 1e-3, 10 epochs). The code is executed
straight from the notebook; only the CIFAR-10 folder and the device are
substituted, and dev accuracy per seed is saved.

    python official_baseline.py      ->  results/official_baseline.json
"""
import json
import os
import time

import finetune_vit as ft

HERE = ft.HERE
nb = json.load(open(os.path.join(HERE, "COMP433-Final-Project-Testbed.ipynb")))
src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
need = [s for s in src if "def set_seed" in s or "def split_indices" in s
        or "def make_transfer_vit" in s or "transfer_accs" in s]
assert len(need) == 4
ns: dict = {}
t0 = time.time()
for s in need:
    s = s.replace('root="./data"', f"root={ft._data_root()!r}")
    s = s.replace('device = torch.device("cuda" if torch.cuda.is_available() else "cpu")',
                  f'device = torch.device("{ft.DEVICE}")')
    exec(s, ns)
accs = dict(zip(ns["SEEDS"], ns["transfer_accs"]))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump({"acc": accs, "seconds": time.time() - t0, "device": str(ft.DEVICE)},
          open(os.path.join(HERE, "results", "official_baseline.json"), "w"), indent=1)
