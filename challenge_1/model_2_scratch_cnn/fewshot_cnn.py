"""
Lightweight CNNs trained from scratch for few-shot CIFAR-10
(2 random classes x 50 training images each).

Everything -- data, augmentation, training, inference -- runs on in-memory
tensors (no DataLoader / PIL), so one model trains in a few seconds on a
laptop CPU.

Only the 100 training images are used to fit anything: model weights *and*
the input normalisation statistics are computed from the training split
alone (no CIFAR-wide mean/std, no external data, no pretrained weights).
"""
from __future__ import annotations

import copy
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck")


# ============================================================================
# Configuration
# ============================================================================

@dataclass(frozen=True)
class Config:
    # --- architecture -------------------------------------------------------
    arch: str = "resnet"      # resnet | vgg | dws (depthwise-separable)
    width: int = 32           # channels in the first stage (doubles per stage)
    depth: int = 1            # residual blocks / convs / DS blocks per stage
    stages: int = 3           # number of resolution stages (32 -> 16 -> 8 ...)
    norm: str = "bn"          # bn | gn | none
    drop: float = 0.0         # dropout before the linear classifier
    # --- optimisation -------------------------------------------------------
    opt: str = "sgd"          # sgd (Nesterov) | adamw
    lr: float = 0.05
    wd: float = 5e-4
    epochs: int = 200         # passes over the 100 training images
    batch_size: int = 25
    warmup: int = 5           # warm-up epochs (linear), then cosine decay to 0
    label_smoothing: float = 0.0
    ema: float = 0.0          # EMA decay for weights (0 = off)
    # --- augmentation (all applied on-the-fly, per sample) ------------------
    flip: bool = True         # random horizontal flip
    shift: int = 4            # random translation, +/- pixels (pad-and-crop)
    scale: float = 0.0        # random zoom, factor in [1-scale, 1+scale]
    rotate: float = 0.0       # random rotation, +/- degrees
    pad_mode: str = "reflection"  # border fill for shifts: reflection | zeros
    color: float = 0.0        # brightness/contrast/saturation jitter strength
    cutout: int = 0           # side of a random square erased (0 = off)
    mixup: float = 0.0        # Beta(a, a) for mixup (0 = off)
    cutmix: float = 0.0       # Beta(a, a) for CutMix (0 = off)
    mix_prob: float = 1.0     # probability a batch is mixed
    # --- inference ----------------------------------------------------------
    tta: bool = False         # average predictions with the h-flipped image
    ensemble: int = 1         # independently initialised models averaged

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================================
# Data
# ============================================================================

def load_cifar10(train: bool = True, root: str = DATA_ROOT):
    """Return (uint8 images [N,32,32,3], int64 labels [N]); cached as .npz."""
    name = "train" if train else "test"
    cache = os.path.join(root, f"cifar10_{name}.npz")
    if not os.path.exists(cache):
        from torchvision import datasets
        ds = datasets.CIFAR10(root=root, train=train, download=True)
        np.savez(cache, x=ds.data, y=np.asarray(ds.targets, dtype=np.int64))
    d = np.load(cache)
    return d["x"], d["y"]


def split_indices(targets, seed):
    """Identical to the testbed: 2 random classes, 50 train + 350 dev each."""
    rng = np.random.RandomState(seed)
    classes = rng.permutation(10)[:2]
    targets = np.asarray(targets)
    train_ids, val_ids = [], []
    for label in classes:
        ids = rng.permutation(np.flatnonzero(targets == label))
        train_ids.extend(ids[:50])
        val_ids.extend(ids[50:400])
    return classes, np.array(train_ids), np.array(val_ids)


def dev_split(seed, x_all, y_all):
    """Testbed split for `seed`, with labels remapped to {0, 1}."""
    classes, tr, va = split_indices(y_all, seed)
    assert not set(tr).intersection(va)
    remap = {int(c): i for i, c in enumerate(classes)}
    ytr = np.array([remap[int(v)] for v in y_all[tr]], dtype=np.int64)
    yva = np.array([remap[int(v)] for v in y_all[va]], dtype=np.int64)
    return classes, x_all[tr], ytr, x_all[va], yva


# Normalisations that a provided split may already have applied to its images
# (per-channel mean, std). Tried in order when an image array has negatives.
_KNOWN_NORMS = (
    ("testbed CIFAR-10", (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
    ("CIFAR-10", (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ("CIFAR-10 (alt. std)", (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ("CIFAR-10 (alt. std)", (0.4914, 0.4822, 0.4465), (0.229, 0.224, 0.225)),
    ("0.5/0.5", (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ("ImageNet", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
)


def _to_unit_range(t: torch.Tensor) -> torch.Tensor:
    """Float NCHW images in an unknown value range -> [0, 1].

    The augmentation clamps to [0, 1], so images in any other range would be
    silently destroyed. Values already in [0, 1] are returned unchanged;
    0-255 values are rescaled; normalised images are un-normalised when a known
    mean/std turns them back into 8-bit pixels. Anything else is an error.
    """
    lo, hi = float(t.min()), float(t.max())
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("images contain NaN or infinite values")
    if lo >= 0.0 and hi <= 1.0:
        return t
    if lo >= -1e-3 and hi <= 1.0 + 1e-3:            # rounding noise only
        return t.clamp(0, 1)
    if lo >= 0.0 and 2.0 < hi <= 255.0:
        return t / 255.0
    if lo < 0.0 and t.shape[1] == 3:
        for _, mean, std in _KNOWN_NORMS:
            p = (t * torch.tensor(std).view(1, 3, 1, 1)
                 + torch.tensor(mean).view(1, 3, 1, 1)) * 255.0
            q = p.round()
            # Only the right mean/std maps every pixel back onto an integer.
            if q.min() >= 0 and q.max() <= 255 and (p - q).abs().max() < 0.05:
                return q / 255.0
    raise ValueError(
        f"cannot interpret image values in the range [{lo:.3f}, {hi:.3f}]: expected uint8, "
        "floats in [0, 1], floats in [0, 255], or images normalised with a known mean/std "
        "(see _KNOWN_NORMS). Convert the images to uint8 or [0, 1] first.")


def to_tensor(x) -> torch.Tensor:
    """Image array (uint8, other integer or float; NHWC or NCHW) -> float32
    NCHW in [0, 1]. Raises ValueError if the value range is not recognised."""
    if isinstance(x, torch.Tensor):
        t = x.detach().cpu()
    else:
        t = torch.from_numpy(np.ascontiguousarray(x))
    is_int = not t.is_floating_point()
    if is_int and t.dtype != torch.uint8 and (t.min() < 0 or t.max() > 255):
        raise ValueError(f"integer image values outside 0-255: [{int(t.min())}, {int(t.max())}]")
    if t.ndim == 3:                       # single image
        t = t.unsqueeze(0)
    if t.shape[-1] == 3 and t.shape[1] != 3:
        t = t.permute(0, 3, 1, 2)
    t = t.contiguous().float()
    return t / 255.0 if is_int else _to_unit_range(t)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


# ============================================================================
# Augmentation (batched, on [0,1] NCHW tensors)
# ============================================================================

_GRAY = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


def color_jitter(x, s):
    n = x.shape[0]
    u = lambda: 1.0 + (torch.rand(n, 1, 1, 1) * 2 - 1) * s
    x = x * u()                                           # brightness
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * u() + m                                 # contrast
    g = (x * _GRAY).sum(1, keepdim=True)
    x = (x - g) * u() + g                                 # saturation
    return x.clamp_(0, 1)


def geometric(x, cfg: Config):
    """Flip + shift + zoom + rotation as a single affine warp."""
    n, _, h, w = x.shape
    ang = (torch.rand(n) * 2 - 1) * math.radians(cfg.rotate)
    sc = 1.0 + (torch.rand(n) * 2 - 1) * cfg.scale
    fl = torch.where(torch.rand(n) < 0.5, -1.0, 1.0) if cfg.flip else torch.ones(n)
    tx = torch.randint(-cfg.shift, cfg.shift + 1, (n,)).float() * 2 / w
    ty = torch.randint(-cfg.shift, cfg.shift + 1, (n,)).float() * 2 / h
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([
        torch.stack([cos * fl, -sin, tx], 1),
        torch.stack([sin * fl, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear",
                         padding_mode=cfg.pad_mode, align_corners=False)


def cutout(x, size, fill):
    n, _, h, w = x.shape
    cy = torch.randint(0, h, (n, 1, 1))
    cx = torch.randint(0, w, (n, 1, 1))
    ys = torch.arange(h).view(1, h, 1) - cy
    xs = torch.arange(w).view(1, 1, w) - cx
    lo, hi = -(size // 2), size - size // 2
    m = ((ys >= lo) & (ys < hi) & (xs >= lo) & (xs < hi)).unsqueeze(1)
    return torch.where(m, fill, x)


def augment(x, cfg: Config, fill):
    if cfg.color > 0:
        x = color_jitter(x, cfg.color)
    if cfg.flip or cfg.shift or cfg.scale or cfg.rotate:
        x = geometric(x, cfg)
    if cfg.cutout > 0:
        x = cutout(x, cfg.cutout, fill)
    return x


def mix_batch(x, y, cfg: Config):
    """Mixup / CutMix on a batch with soft (one-hot) targets."""
    if (cfg.mixup <= 0 and cfg.cutmix <= 0) or np.random.rand() > cfg.mix_prob:
        return x, y
    perm = torch.randperm(x.shape[0])
    use_cutmix = cfg.cutmix > 0 and (cfg.mixup <= 0 or np.random.rand() < 0.5)
    if use_cutmix:
        lam = np.random.beta(cfg.cutmix, cfg.cutmix)
        h, w = x.shape[2:]
        rh, rw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1 = max(cy - rh // 2, 0), min(cy + rh // 2, h)
        x0, x1 = max(cx - rw // 2, 0), min(cx + rw // 2, w)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)
    else:
        lam = np.random.beta(cfg.mixup, cfg.mixup)
        x = lam * x + (1 - lam) * x[perm]
    return x, lam * y + (1 - lam) * y[perm]


# ============================================================================
# Models
# ============================================================================

def norm2d(kind, c):
    if kind == "bn":
        return nn.BatchNorm2d(c)
    if kind == "gn":
        return nn.GroupNorm(min(8, c), c)
    if kind == "none":
        return nn.Identity()
    raise ValueError(kind)


def conv(cin, cout, k=3, stride=1, groups=1, norm="bn"):
    return nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups,
                     bias=(norm == "none"))


class ConvNormAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, stride=1, groups=1, norm="bn"):
        super().__init__(conv(cin, cout, k, stride, groups, norm),
                         norm2d(norm, cout), nn.ReLU(inplace=True))


class BasicBlock(nn.Module):
    """ResNet basic block; last norm (or conv, if norm='none') zero-initialised
    so every block starts as the identity."""

    def __init__(self, cin, cout, stride, norm):
        super().__init__()
        self.c1 = conv(cin, cout, 3, stride, norm=norm)
        self.n1 = norm2d(norm, cout)
        self.c2 = conv(cout, cout, 3, 1, norm=norm)
        self.n2 = norm2d(norm, cout)
        self.short = nn.Identity()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(conv(cin, cout, 1, stride, norm=norm),
                                       norm2d(norm, cout))
        last = self.n2 if norm != "none" else self.c2
        nn.init.zeros_(last.weight)

    def forward(self, x):
        out = F.relu(self.n1(self.c1(x)), inplace=True)
        return F.relu(self.n2(self.c2(out)) + self.short(x), inplace=True)


class DSBlock(nn.Module):
    """Depthwise 3x3 -> pointwise 1x1 (MobileNet-v1 style), with a residual
    connection whenever input and output shapes match."""

    def __init__(self, cin, cout, stride, norm):
        super().__init__()
        self.dw = ConvNormAct(cin, cin, 3, stride, groups=cin, norm=norm)
        self.pw = conv(cin, cout, 1, norm=norm)
        self.n = norm2d(norm, cout)
        self.res = stride == 1 and cin == cout
        if self.res:
            nn.init.zeros_((self.n if norm != "none" else self.pw).weight)

    def forward(self, x):
        y = self.n(self.pw(self.dw(x)))
        return F.relu(y + x if self.res else y, inplace=True)


class Net(nn.Module):
    def __init__(self, cfg: Config, num_classes=2, mean=None, std=None):
        super().__init__()
        mean = torch.zeros(3) if mean is None else torch.as_tensor(mean)
        std = torch.ones(3) if std is None else torch.as_tensor(std)
        self.register_buffer("mean", mean.float().view(1, 3, 1, 1))
        self.register_buffer("std", std.float().view(1, 3, 1, 1))

        w, nrm = cfg.width, cfg.norm
        widths = [w * 2 ** i for i in range(cfg.stages)]
        layers = []
        if cfg.arch == "resnet":
            layers.append(ConvNormAct(3, w, norm=nrm))
            c = w
            for i, cw in enumerate(widths):
                for j in range(cfg.depth):
                    layers.append(BasicBlock(c, cw, 2 if (i > 0 and j == 0) else 1, nrm))
                    c = cw
        elif cfg.arch == "vgg":
            c = 3
            for i, cw in enumerate(widths):
                for _ in range(cfg.depth):
                    layers.append(ConvNormAct(c, cw, norm=nrm))
                    c = cw
                if i < cfg.stages - 1:
                    layers.append(nn.MaxPool2d(2))
        elif cfg.arch == "dws":
            layers.append(ConvNormAct(3, w, norm=nrm))
            c = w
            for i, cw in enumerate(widths):
                for j in range(cfg.depth):
                    layers.append(DSBlock(c, cw, 2 if (i > 0 and j == 0) else 1, nrm))
                    c = cw
        else:
            raise ValueError(cfg.arch)
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(cfg.drop) if cfg.drop > 0 else nn.Identity()
        self.fc = nn.Linear(c, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.weight.abs().sum() > 0:
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):                      # x: [N,3,H,W] in [0,1]
        x = (x - self.mean) / self.std
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(self.drop(x))


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ============================================================================
# Training / inference
# ============================================================================

def train_model(cfg: Config, xtr: torch.Tensor, ytr: torch.Tensor,
                seed: int, num_classes: int = 2) -> nn.Module:
    """Train one network on [0,1] NCHW images `xtr` with integer labels."""
    set_seed(seed)
    mean = xtr.mean(dim=(0, 2, 3))
    std = xtr.std(dim=(0, 2, 3)).clamp_min(1e-3)
    model = Net(cfg, num_classes, mean, std)
    fill = mean.view(1, 3, 1, 1)

    if cfg.opt == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9,
                              nesterov=True, weight_decay=cfg.wd)
    elif cfg.opt == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    else:
        raise ValueError(cfg.opt)

    n = xtr.shape[0]
    bs = min(cfg.batch_size, n)
    spe = n // bs                                   # steps per epoch
    total = cfg.epochs * spe
    warm = min(cfg.warmup * spe, total // 2)

    def lr_at(step):
        if step < warm:
            return cfg.lr * (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * t))

    ema = None
    if cfg.ema > 0:
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)

    y1h = F.one_hot(ytr, num_classes).float()
    step = 0
    model.train()
    for _ in range(cfg.epochs):
        perm = torch.randperm(n)
        for b in range(spe):
            idx = perm[b * bs:(b + 1) * bs]
            xb = augment(xtr[idx], cfg, fill)
            xb, yb = mix_batch(xb, y1h[idx], cfg)
            if cfg.label_smoothing > 0:
                yb = yb * (1 - cfg.label_smoothing) + cfg.label_smoothing / num_classes
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            loss = -(yb * F.log_softmax(model(xb), 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if ema is not None:
                with torch.no_grad():
                    d = min(cfg.ema, (1 + step) / (10 + step))
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
    model.eval()
    return ema if ema is not None else model


@torch.no_grad()
def predict_proba(models, x: torch.Tensor, tta: bool = False, bs: int = 1000):
    """Average softmax over models (and the flipped view if `tta`)."""
    models = models if isinstance(models, (list, tuple)) else [models]
    out = []
    for i in range(0, x.shape[0], bs):
        xb = x[i:i + bs]
        p = 0
        for m in models:
            m.eval()
            p = p + F.softmax(m(xb), 1)
            if tta:
                p = p + F.softmax(m(xb.flip(3)), 1)
        out.append(p / (len(models) * (2 if tta else 1)))
    return torch.cat(out)


def fit(cfg: Config, xtr, ytr, seed: int = 0, num_classes: int = 2):
    """Train `cfg.ensemble` models. Returns (models, train_seconds)."""
    xtr, ytr = to_tensor(xtr), torch.as_tensor(np.asarray(ytr), dtype=torch.long)
    t0 = time.perf_counter()
    models = [train_model(cfg, xtr, ytr, seed * 1000 + k, num_classes)
              for k in range(cfg.ensemble)]
    return models, time.perf_counter() - t0


def fit_predict(cfg: Config, xtr, ytr, xte, seed: int = 0, num_classes: int = 2):
    """Full method: train on (xtr, ytr), predict xte.
    Returns (probabilities [N_test, C], train_seconds, inference_seconds)."""
    models, t_train = fit(cfg, xtr, ytr, seed, num_classes)
    xte = to_tensor(xte)
    t0 = time.perf_counter()
    probs = predict_proba(models, xte, cfg.tta)
    return probs, t_train, time.perf_counter() - t0


def evaluate_dev(cfg: Config, seed: int, x_all, y_all) -> dict:
    """Train on the testbed split for `seed`, score on its 700 dev images.
    Also reports the single-model and no-TTA accuracies so the effect of
    ensembling / flip-TTA can be read off the same runs."""
    classes, xtr, ytr, xva, yva = dev_split(seed, x_all, y_all)
    models, t_train = fit(cfg, xtr, ytr, seed)
    xva_t, yva_t = to_tensor(xva), torch.as_tensor(yva)
    acc = lambda p: 100.0 * (p.argmax(1) == yva_t).float().mean().item()

    t0 = time.perf_counter()
    p_main = predict_proba(models, xva_t, cfg.tta)
    t_inf = time.perf_counter() - t0
    res = dict(seed=seed, classes=[int(c) for c in classes], acc=acc(p_main),
               train_s=t_train, infer_s=t_inf, n_test=len(yva),
               params=count_params(models[0]))
    res["acc_single"] = acc(predict_proba(models[:1], xva_t, False))
    res["acc_single_tta"] = acc(predict_proba(models[:1], xva_t, True))
    if len(models) > 1:
        res["acc_ens"] = acc(predict_proba(models, xva_t, False))
        res["acc_ens_tta"] = acc(predict_proba(models, xva_t, True))
        # Accuracy of the first k members, k = 1..K (ensemble-size curve).
        res["ens_curve"] = [acc(predict_proba(models[:k], xva_t, False)) for k in range(1, len(models) + 1)]
        res["ens_curve_tta"] = [acc(predict_proba(models[:k], xva_t, True)) for k in range(1, len(models) + 1)]
    return res
