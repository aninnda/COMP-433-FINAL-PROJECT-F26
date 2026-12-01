"""
Partial / full fine-tuning of a pretrained ViT for few-shot CIFAR-10
(2 random classes x 50 training images each, external pretraining allowed).

The pretrained weights come from timm (ImageNet-21k -> ImageNet-1k, never
CIFAR-10). Only the 100 training images of a problem are ever used for
fitting: head initialisation, fine-tuning and augmentation all see nothing
else. Evaluation uses the checkpoint's own preprocessing (resize + centre crop
+ normalisation), exactly as in the testbed.

Runs on CUDA, Apple MPS or CPU (picked automatically; override with the
environment variable FT_DEVICE).
"""
from __future__ import annotations

import math
import os
import random
import time
import warnings
from dataclasses import asdict, dataclass, replace

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode

warnings.filterwarnings("ignore", message=".*MPS.*")

HERE = os.path.dirname(os.path.abspath(__file__))
CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck")

TINY = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"     # the testbed checkpoint
SMALL = "vit_small_patch16_224.augreg_in21k_ft_in1k"
BASE16 = "vit_base_patch16_224.augreg_in21k_ft_in1k"


def pick_device() -> torch.device:
    if os.environ.get("FT_DEVICE"):
        return torch.device(os.environ["FT_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()


def sync():
    """Wait for queued accelerator work, so wall-clock timings are honest."""
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


def now() -> float:
    sync()
    return time.perf_counter()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)            # also seeds CUDA and MPS


# ============================================================================
# Configuration
# ============================================================================

@dataclass(frozen=True)
class Config:
    model: str = TINY
    # --- which parameters are trained (the 2-class head always is) -----------
    #   head : nothing else                    last : last k blocks + final norm
    #   first: patch/pos embed + first k blocks full : every parameter
    #   norm : all LayerNorms                   bias : all biases (BitFit)
    #   attn : all attention layers
    mode: str = "last"
    k: int = 1
    # --- head ----------------------------------------------------------------
    head_init: str = "random"   # random (timm default) | lp (logistic regression)
    lp_C: float = 0.01          # inverse L2 strength of that logistic regression
    # --- optimisation --------------------------------------------------------
    opt: str = "adamw"          # adamw | sgd (Nesterov 0.9)
    lr: float = 3e-5            # learning rate of the top-most backbone layer
    head_lr: float = 1e-3       # learning rate of the head (differential LR)
    layer_decay: float = 1.0    # LR multiplier per layer going down (LLRD)
    wd: float = 0.01
    epochs: int = 20            # passes over the 100 training images
    batch_size: int = 25
    sched: str = "cosine"       # cosine | linear | const
    warmup: float = 0.0         # linear warm-up, in epochs
    gradual: int = 0            # gradual unfreezing: one more block every N epochs
    # --- augmentation (training images only) ---------------------------------
    flip: bool = False
    shift: bool = False         # random 224 crop of the 248 canvas
    rrc: float = 0.0            # RandomResizedCrop minimum area (0 = off)
    color: float = 0.0          # brightness/contrast/saturation jitter
    randaug: int = 0            # RandAugment(2, m) magnitude, at 32x32 (0 = off)
    erase: float = 0.0          # probability of random erasing
    mixup: float = 0.0          # Beta(a, a) for mixup (0 = off)
    cutmix: float = 0.0         # Beta(a, a) for CutMix (0 = off)
    # --- regularisation ------------------------------------------------------
    drop_path: float = 0.0
    label_smoothing: float = 0.0
    # --- inference -----------------------------------------------------------
    wise: float = 1.0           # WiSE-FT: weight on the fine-tuned parameters
    tta: bool = False           # average with the horizontally flipped image
    ensemble: int = 1           # independent fine-tuning runs, softmax-averaged

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def augmented(self) -> bool:
        return bool(self.flip or self.shift or self.rrc or self.color
                    or self.randaug or self.erase)


# ============================================================================
# Data
# ============================================================================

def _data_root() -> str:
    """./data, or a shared data/ folder at the repository root."""
    for root in (os.path.join(HERE, "data"),
                 os.path.join(os.path.dirname(os.path.dirname(HERE)), "data")):
        if (os.path.exists(os.path.join(root, "cifar10_train.npz"))
                or os.path.isdir(os.path.join(root, "cifar-10-batches-py"))):
            return root
    return os.path.join(HERE, "data")


def load_cifar10(train: bool = True):
    """(uint8 images [N,32,32,3], int64 labels [N])."""
    root = _data_root()
    cache = os.path.join(root, f"cifar10_{'train' if train else 'test'}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["x"], d["y"]
    from torchvision import datasets
    ds = datasets.CIFAR10(root=root, train=train, download=True)
    return ds.data, np.asarray(ds.targets, dtype=np.int64)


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


# ============================================================================
# Pretrained model and its preprocessing
# ============================================================================

_WEIGHTS: dict = {}
_SPEC: dict = {}


def _pretrained(name):
    """Checkpoint weights (without the ImageNet head) and preprocessing."""
    if name not in _WEIGHTS:
        m = timm.create_model(name, pretrained=True, num_classes=0)
        cfg = timm.data.resolve_model_data_config(m)
        size = cfg["input_size"][-1]
        assert cfg["interpolation"] == "bicubic" and cfg["crop_mode"] == "center"
        _SPEC[name] = dict(size=size, canvas=math.floor(size / cfg["crop_pct"]),
                           mean=torch.tensor(cfg["mean"]).view(1, 3, 1, 1),
                           std=torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        _WEIGHTS[name] = {k: v.clone() for k, v in m.state_dict().items()}
    return _WEIGHTS[name], _SPEC[name]


def make_model(cfg: Config):
    weights, _ = _pretrained(cfg.model)
    m = timm.create_model(cfg.model, pretrained=False, num_classes=2,
                          drop_path_rate=cfg.drop_path)
    missing, unexpected = m.load_state_dict(weights, strict=False)
    assert set(missing) == {"head.weight", "head.bias"} and not unexpected
    return m.to(DEVICE)


def to_canvas(x_u8, spec) -> torch.Tensor:
    """uint8 NHWC -> float NCHW in [0,1], resized to the pre-crop size. PIL is
    used because it is what the checkpoint's transform uses: tensor resizing
    differs by up to 9 grey levels (no rounding between its two passes)."""
    c = spec["canvas"]
    a = np.stack([np.asarray(Image.fromarray(im).resize((c, c), Image.BICUBIC)) for im in x_u8])
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().float() / 255.0


def center_crop(x, size):
    o = int(round((x.shape[-1] - size) / 2.0))
    return x[..., o:o + size, o:o + size]


def normalize(x, spec):
    return (x - spec["mean"]) / spec["std"]


# ============================================================================
# Augmentation (on CPU, on [0,1] canvases; mixup/CutMix on the device)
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
    return x.clamp(0, 1)


def geometric(x, cfg: Config, size):
    """Flip + (random-resized or shifted) crop as one affine warp of the canvas.
    With everything off this reproduces the deterministic centre crop."""
    n, _, c, _ = x.shape
    if cfg.rrc > 0:                                       # RandomResizedCrop
        area = cfg.rrc + torch.rand(n) * (1 - cfg.rrc)
        ratio = torch.exp(torch.empty(n).uniform_(math.log(3 / 4), math.log(4 / 3)))
        w = torch.sqrt(area * ratio).clamp(max=1.0)
        h = torch.sqrt(area / ratio).clamp(max=1.0)
        tx = (torch.rand(n) * 2 - 1) * (1 - w)
        ty = (torch.rand(n) * 2 - 1) * (1 - h)
    else:
        w = h = torch.full((n,), size / c)
        if cfg.shift:
            m = c - size
            tx = torch.randint(0, m + 1, (n,)).float() * 2 / c - m / c
            ty = torch.randint(0, m + 1, (n,)).float() * 2 / c - m / c
        else:
            tx = ty = torch.zeros(n)
    fl = torch.where(torch.rand(n) < 0.5, -1.0, 1.0) if cfg.flip else torch.ones(n)
    z = torch.zeros(n)
    theta = torch.stack([torch.stack([w * fl, z, tx], 1),
                         torch.stack([z, h, ty], 1)], 1)
    grid = F.affine_grid(theta, [n, 3, size, size], align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border",
                         align_corners=False)


def random_erase(x, p):
    """Erase one box (2-33% of the area) per selected image, with its mean."""
    n, _, h, w = x.shape
    for i in torch.nonzero(torch.rand(n) < p).flatten().tolist():
        a = random.uniform(0.02, 0.33) * h * w
        r = math.exp(random.uniform(math.log(0.3), math.log(3.3)))
        eh, ew = min(int(math.sqrt(a * r)), h), min(int(math.sqrt(a / r)), w)
        y0, x0 = random.randint(0, h - eh), random.randint(0, w - ew)
        x[i, :, y0:y0 + eh, x0:x0 + ew] = x[i].mean(dim=(1, 2), keepdim=True)
    return x


def train_views(xtr_u8, canvas, idx, cfg: Config, spec):
    """Augmented, normalised training batch (CPU tensor)."""
    if cfg.randaug:
        from torchvision.transforms import v2
        ra = v2.RandAugment(num_ops=2, magnitude=cfg.randaug,
                            interpolation=InterpolationMode.BILINEAR)
        small = torch.from_numpy(xtr_u8[idx.numpy()]).permute(0, 3, 1, 2)
        small = torch.stack([ra(im) for im in small]).permute(0, 2, 3, 1).numpy()
        x = to_canvas(small, spec)
    else:
        x = canvas[idx]
    if cfg.color > 0:
        x = color_jitter(x, cfg.color)
    x = geometric(x, cfg, spec["size"])
    if cfg.erase > 0:
        x = random_erase(x, cfg.erase)
    return normalize(x, spec)


def mix_batch(x, y, cfg: Config):
    """Mixup / CutMix on a batch with soft (one-hot) targets."""
    if cfg.mixup <= 0 and cfg.cutmix <= 0:
        return x, y
    perm = torch.randperm(x.shape[0]).to(x.device)
    if cfg.cutmix > 0 and (cfg.mixup <= 0 or np.random.rand() < 0.5):
        lam = np.random.beta(cfg.cutmix, cfg.cutmix)
        h, w = x.shape[2:]
        rh, rw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1 = max(cy - rh // 2, 0), min(cy + rh // 2, h)
        x0, x1 = max(cx - rw // 2, 0), min(cx + rw // 2, w)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)
    else:
        lam = float(np.random.beta(cfg.mixup, cfg.mixup))
        x = lam * x + (1 - lam) * x[perm]
    return x, lam * y + (1 - lam) * y[perm]


# ============================================================================
# Which parameters are trained, and at which learning rate
# ============================================================================

def layer_id(name, depth) -> int:
    """0 = embeddings, 1..depth = blocks, depth+1 = final norm and head."""
    if name.startswith(("cls_token", "pos_embed", "patch_embed", "norm_pre")):
        return 0
    if name.startswith("blocks."):
        return int(name.split(".")[1]) + 1
    return depth + 1


def is_trainable(name, cfg: Config, depth) -> bool:
    if name.startswith("head."):
        return True
    lid = layer_id(name, depth)
    if cfg.mode == "head":
        return False
    if cfg.mode == "full":
        return True
    if cfg.mode == "last":
        return lid > depth - cfg.k
    if cfg.mode == "first":
        return lid <= cfg.k
    if cfg.mode == "norm":
        return "norm" in name
    if cfg.mode == "bias":
        return name.endswith(".bias")
    if cfg.mode == "attn":
        return ".attn." in name
    raise ValueError(cfg.mode)


def param_groups(model, cfg: Config):
    """One AdamW group per (layer, decayed?) with its own base learning rate."""
    depth = len(model.blocks)
    groups: dict = {}
    for name, p in model.named_parameters():
        p.requires_grad_(is_trainable(name, cfg, depth))
        if not p.requires_grad:
            continue
        lid = layer_id(name, depth)
        head = name.startswith("head.")
        no_wd = p.ndim <= 1 or name in ("cls_token", "pos_embed")
        key = ("head" if head else lid, no_wd)
        if key not in groups:
            # The final norm shares the LR of the last block's level; each
            # layer below the last block is decayed once more.
            scale = cfg.layer_decay ** max(depth - lid, 0)
            lr = cfg.head_lr if head else cfg.lr * scale
            # Gradual unfreezing: the last block starts after N epochs, the one
            # below it after 2N epochs, ...
            start = 0
            if cfg.gradual and not head:
                start = cfg.gradual * (max(depth - lid, 0) + 1)
            groups[key] = dict(params=[], lr=lr, base_lr=lr, start_epoch=start,
                               weight_decay=0.0 if no_wd else cfg.wd)
        groups[key]["params"].append(p)
    return list(groups.values())


def lr_factor(step, total, warmup_steps, sched) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    t = (step - warmup_steps) / max(1, total - warmup_steps)
    if sched == "cosine":
        return 0.5 * (1 + math.cos(math.pi * t))
    if sched == "linear":
        return 1 - t
    return 1.0


# ============================================================================
# Training and inference
# ============================================================================

@torch.no_grad()
def features(model, x_dev, bs=100):
    """Penultimate (pre-head) features of already normalised device images."""
    model.eval()
    return torch.cat([model.forward_head(model.forward_features(b), pre_logits=True)
                      for b in x_dev.split(bs)])


def init_head_lp(model, x_dev, y, C):
    """Set the head to an L2-regularised logistic regression on the frozen
    features of the (un-augmented) training images."""
    from sklearn.linear_model import LogisticRegression
    f = features(model, x_dev).cpu().numpy().astype(np.float64)
    mu, sd = f.mean(0), f.std(0) + 1e-6
    lr = LogisticRegression(C=C, max_iter=2000).fit((f - mu) / sd, y)
    w = lr.coef_[0] / sd
    b = lr.intercept_[0] - float((w * mu).sum())
    with torch.no_grad():
        W = torch.tensor(np.stack([-w / 2, w / 2]), dtype=torch.float32)
        B = torch.tensor([-b / 2, b / 2], dtype=torch.float32)
        model.head.weight.copy_(W.to(DEVICE))
        model.head.bias.copy_(B.to(DEVICE))


def interpolate(model, theta0, alpha):
    """WiSE-FT: theta = (1 - alpha) * theta0 + alpha * theta_finetuned."""
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in theta0:
                p.copy_((1 - alpha) * theta0[n] + alpha * p)


def fit_one(cfg: Config, xtr, ytr, seed, on_epoch=None):
    """Fine-tune one model on the 100 raw uint8 images. Returns (model, info)."""
    set_seed(seed)
    model = make_model(cfg)
    _, spec = _pretrained(cfg.model)
    n = len(xtr)
    canvas = to_canvas(xtr, spec)
    x_clean = normalize(center_crop(canvas, spec["size"]), spec).to(DEVICE)
    y = torch.as_tensor(ytr)
    onehot = F.one_hot(y, 2).float().to(DEVICE)
    if cfg.head_init == "lp":
        init_head_lp(model, x_clean, ytr, cfg.lp_C)

    groups = param_groups(model, cfg)
    theta0 = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = (torch.optim.AdamW(groups) if cfg.opt == "adamw" else
           torch.optim.SGD(groups, lr=cfg.lr, momentum=0.9, nesterov=True))
    spe = math.ceil(n / cfg.batch_size)
    total, warm = cfg.epochs * spe, int(round(cfg.warmup * spe))
    step, loss_hist = 0, []

    # Frozen backbone and no augmentation: features are constant, cache them.
    cached = None
    if cfg.mode == "head" and not cfg.augmented and not (cfg.mixup or cfg.cutmix):
        cached = features(model, x_clean)

    for ep in range(cfg.epochs):
        for g in opt.param_groups:
            for p in g["params"]:
                p.requires_grad_(ep >= g["start_epoch"])
        model.eval() if cfg.mode == "head" else model.train()
        order, tot = torch.randperm(n), 0.0
        for idx in order.split(cfg.batch_size):
            f = lr_factor(step, total, warm, cfg.sched)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            t = onehot[idx.to(DEVICE)]
            if cached is not None:
                out = model.head(cached[idx.to(DEVICE)])
            else:
                x = (train_views(xtr, canvas, idx, cfg, spec).to(DEVICE)
                     if cfg.augmented else x_clean[idx.to(DEVICE)])
                x, t = mix_batch(x, t, cfg)
                out = model(x)
            loss = F.cross_entropy(out, t, label_smoothing=cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach() * len(idx)
            step += 1
        loss_hist.append(float(tot) / n)
        if on_epoch is not None:
            on_epoch(ep, model)
    if cfg.wise != 1.0:
        interpolate(model, theta0, cfg.wise)
    return model, dict(n_trainable=n_train, loss=loss_hist, theta0=theta0)


def fit(cfg: Config, xtr, ytr, seed):
    """All ensemble members. Returns (models, infos, seconds)."""
    _pretrained(cfg.model)                     # checkpoint in RAM before timing
    t0 = now()
    out = [fit_one(cfg, xtr, ytr, 1000 * m + seed) for m in range(cfg.ensemble)]
    return [o[0] for o in out], [o[1] for o in out], now() - t0


@torch.no_grad()
def predict_proba(models, x_u8, cfg: Config, bs=100) -> torch.Tensor:
    """Softmax probabilities [N, 2] from raw uint8 images (includes resizing)."""
    _, spec = _pretrained(cfg.model)
    for m in models:
        m.eval()
    out = []
    for i in range(0, len(x_u8), bs):
        x = normalize(center_crop(to_canvas(x_u8[i:i + bs], spec), spec["size"]), spec)
        x = x.to(DEVICE)
        p = 0.0
        for m in models:
            p = p + m(x).softmax(1)
            if cfg.tta:
                p = p + m(x.flip(-1)).softmax(1)
        out.append(p / (len(models) * (2 if cfg.tta else 1)))
    return torch.cat(out).cpu()


def fit_predict(cfg: Config, xtr, ytr, xte, seed=0):
    models, infos, t_train = fit(cfg, xtr, ytr, seed)
    t0 = now()
    probs = predict_proba(models, xte, cfg)
    return probs, t_train, now() - t0, infos


def _acc(probs, y):
    return 100.0 * float((probs.argmax(1).numpy() == y).mean())


def evaluate_dev(cfg: Config, seed, x_all, y_all, curve_every=0, wise_grid=()):
    """Train on the testbed split of `seed`, score on its 700 dev images.
    `curve_every` logs dev accuracy during training and `wise_grid` scores
    WiSE-FT interpolations; both are for analysis only and change nothing."""
    classes, xtr, ytr, xva, yva = dev_split(seed, x_all, y_all)
    curve = []
    if curve_every:
        assert cfg.ensemble == 1
        c1 = cfg.with_(tta=False)

        def hook(ep, model):
            if ep == 0 or (ep + 1) % curve_every == 0:
                curve.append([ep + 1, _acc(predict_proba([model], xva, c1), yva)])
        _pretrained(cfg.model)
        t0 = now()
        model, info = fit_one(cfg, xtr, ytr, seed, on_epoch=hook)
        models, infos, t_train = [model], [info], now() - t0
    else:
        models, infos, t_train = fit(cfg, xtr, ytr, seed)
    t0 = now()
    probs = predict_proba(models, xva, cfg)
    t_inf = now() - t0
    pred = probs.argmax(1).numpy()
    res = dict(seed=int(seed), classes=[int(c) for c in classes], acc=_acc(probs, yva),
               nll=float(F.nll_loss(probs.clamp_min(1e-7).log(), torch.as_tensor(yva))),
               acc_per_class=[100.0 * float((pred[yva == c] == c).mean()) for c in (0, 1)],
               train_s=t_train, infer_s=t_inf, n_test=len(yva),
               n_trainable=infos[0]["n_trainable"],
               params=sum(p.numel() for p in models[0].parameters()),
               loss_first=infos[0]["loss"][0] if infos[0]["loss"] else None,
               loss_last=infos[0]["loss"][-1] if infos[0]["loss"] else None)
    if curve:
        res["curve"], res["loss_curve"] = curve, infos[0]["loss"]
    if wise_grid:
        assert cfg.ensemble == 1 and cfg.wise == 1.0
        ft = {n: p.detach().clone() for n, p in models[0].named_parameters()
              if n in infos[0]["theta0"]}
        grid = []
        for a in wise_grid:
            with torch.no_grad():
                for n, p in models[0].named_parameters():
                    if n in ft:
                        p.copy_(ft[n])
            interpolate(models[0], infos[0]["theta0"], a)
            grid.append([a, _acc(predict_proba(models, xva, cfg), yva)])
        res["wise_curve"] = grid
    return res
