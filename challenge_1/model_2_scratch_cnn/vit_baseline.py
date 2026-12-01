"""
Reference baseline: the testbed's small ViT trained from scratch, re-implemented
in plain PyTorch (equivalent to timm's VisionTransformer with the testbed's
arguments: img 32, patch 4, dim 128, depth 3, 4 heads, mlp_ratio 2,
qkv_bias, proj/pos dropout 0.1, class-token pooling, LayerNorm eps 1e-6,
trunc-normal(.02) init). Training follows the testbed exactly: CIFAR mean/std
normalisation, no augmentation, AdamW lr 3e-4 wd 0.01, batch 32, 100 epochs.

    python vit_baseline.py --seeds 0-9

Results go to results/dev_runs.jsonl (stage "baseline", name "vit-testbed")
so they can be compared seed-by-seed with the CNN runs.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fewshot_cnn as fc  # noqa: E402
from sweep import RESULTS, VIT_CFG, load_runs, parse_seeds  # noqa: E402

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.247, 0.243, 0.261]).view(1, 3, 1, 1)


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, drop):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, int(dim * mlp_ratio))
        self.fc2 = nn.Linear(int(dim * mlp_ratio), dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        h = self.drop(F.gelu(self.fc1(self.norm2(x))))
        return x + self.drop(self.fc2(h))


class SmallViT(nn.Module):
    def __init__(self, num_classes=2, dim=128, depth=3, heads=4, mlp_ratio=2.0, drop=0.1):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, 4, 4)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 65, dim))
        self.pos_drop = nn.Dropout(drop)
        self.blocks = nn.Sequential(*[Block(dim, heads, mlp_ratio, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=1e-6)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1)
        x = self.blocks(self.pos_drop(x + self.pos))
        return self.head(self.norm(x)[:, 0])


def run_seed(seed):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    x, y = fc.load_cifar10(True)
    classes, xtr, ytr, xva, yva = fc.dev_split(seed, x, y)
    xtr = (fc.to_tensor(xtr) - CIFAR_MEAN) / CIFAR_STD
    xva = (fc.to_tensor(xva) - CIFAR_MEAN) / CIFAR_STD
    ytr, yva = torch.as_tensor(ytr), torch.as_tensor(yva)
    fc.set_seed(seed)
    model = SmallViT()
    opt = torch.optim.AdamW(model.parameters(), lr=VIT_CFG["lr"], weight_decay=VIT_CFG["wd"])
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    model.train()
    for _ in range(VIT_CFG["epochs"]):
        perm = torch.randperm(len(ytr), generator=gen)
        for i in range(0, len(ytr), VIT_CFG["batch_size"]):
            idx = perm[i:i + VIT_CFG["batch_size"]]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    t_train = time.perf_counter() - t0
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        pred = model(xva).argmax(1)
    t_inf = time.perf_counter() - t0
    acc = 100.0 * (pred == yva).float().mean().item()
    return dict(seed=seed, classes=[int(c) for c in classes], acc=acc, acc_single=acc,
                train_s=t_train, infer_s=t_inf, n_test=len(yva),
                params=sum(p.numel() for p in model.parameters()),
                stage="baseline", name="vit-testbed", cfg=VIT_CFG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    done = {r["seed"] for r in load_runs() if r["cfg"] == VIT_CFG}
    seeds = [s for s in parse_seeds(args.seeds) if s not in done]
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with mp.get_context("spawn").Pool(args.workers) as pool, open(RESULTS, "a") as f:
        for r in pool.imap_unordered(run_seed, seeds):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"vit-testbed seed {r['seed']:>2}: {r['acc']:.1f}%  ({r['train_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
