"""Sanity checks of finetune_vit.py against the testbed (run once; ~1 min).

1. preprocessing: our batched resize/crop/normalise equals timm's transform
2. augmentation: with every augmentation off, the warp equals the centre crop
3. freezing: exactly the intended parameters change during fine-tuning
4. learning rates: layer-wise decay assigns the intended rate to every layer
5. WiSE-FT end points: alpha=0 is the linear probe, alpha=1 the fine-tuned model
6. determinism: same seed -> same accuracy
"""
import numpy as np
import timm
import torch
from PIL import Image

import finetune_vit as ft

x, y = ft.load_cifar10(True)
classes, xtr, ytr, xva, yva = ft.dev_split(0, x, y)
C = ft.Config

# 1
_, spec = ft._pretrained(ft.TINY)
m = timm.create_model(ft.TINY, pretrained=False)
tf = timm.data.create_transform(**timm.data.resolve_model_data_config(m), is_training=False)
a = torch.stack([tf(Image.fromarray(im)) for im in xva[:64]])
b = ft.normalize(ft.center_crop(ft.to_canvas(xva[:64], spec), spec["size"]), spec)
d = (a - b).abs() * 127.5                       # in 8-bit grey levels
print(f"1. preprocessing vs timm: shape {tuple(b.shape)}, max diff {d.max():.2f} grey levels, "
      f"mean {d.mean():.4f}")
assert d.max() < 1e-2

# 2
can = ft.to_canvas(xtr, spec)
v = ft.train_views(xtr, can, torch.arange(8), C(), spec)
r = ft.normalize(ft.center_crop(can[:8], spec["size"]), spec)
print(f"2. warp with no augmentation vs centre crop: max diff {(v - r).abs().max():.1e}")
assert (v - r).abs().max() < 1e-3

# 3
for cfg, n_blocks in [(C(mode="head", epochs=1), 0), (C(mode="last", k=1, epochs=1), 1),
                      (C(mode="last", k=4, epochs=1), 4), (C(mode="first", k=2, epochs=1), 2),
                      (C(mode="full", epochs=1), 12), (C(mode="norm", epochs=1, lr=1e-3), 12),
                      (C(mode="bias", epochs=1, lr=1e-3), 12), (C(mode="attn", epochs=1), 12)]:
    model, info = ft.fit_one(cfg, xtr, ytr, 0)
    w0 = ft._WEIGHTS[ft.TINY]
    changed = {n for n, p in model.state_dict().items()
               if n in w0 and not torch.equal(p.cpu(), w0[n])}
    want = {n for n, _ in model.named_parameters() if ft.is_trainable(n, cfg, 12)
            and not n.startswith("head.")}
    blocks = {int(n.split(".")[1]) for n in changed if n.startswith("blocks.")}
    print(f"3. mode={cfg.mode:<5} k={cfg.k}: {info['n_trainable']:>9,} trainable, changed blocks "
          f"{sorted(blocks)}")
    # Some entries may legitimately receive zero gradient, but nothing frozen may move.
    assert changed <= want and len(blocks) == n_blocks, (changed - want)

# 4
cfg = C(mode="full", lr=1e-4, head_lr=1e-3, layer_decay=0.5)
model = ft.make_model(cfg)
gs = ft.param_groups(model, cfg)
name_of = {id(p): n for n, p in model.named_parameters()}
lrs = {}
for g in gs:
    for p in g["params"]:
        lrs[name_of[id(p)]] = g["base_lr"]
assert lrs["head.weight"] == 1e-3 and lrs["norm.weight"] == 1e-4
for i in range(12):
    assert np.isclose(lrs[f"blocks.{i}.attn.qkv.weight"], 1e-4 * 0.5 ** (11 - i))
assert np.isclose(lrs["patch_embed.proj.weight"], 1e-4 * 0.5 ** 12)
assert len(lrs) == len(list(model.named_parameters()))
print("4. layer-wise LR decay: head 1e-3, norm/block 11 1e-4, block 0 "
      f"{lrs['blocks.0.attn.qkv.weight']:.2e}, embeddings {lrs['patch_embed.proj.weight']:.2e}")

# 5
lp = ft.evaluate_dev(C(mode="head", head_init="lp", epochs=0), 0, x, y)
f1 = ft.evaluate_dev(C(mode="last", k=1, head_init="lp", epochs=3), 0, x, y, wise_grid=(0.0, 1.0))
print(f"5. WiSE end points: LP {lp['acc']:.2f} = {f1['wise_curve'][0][1]:.2f}; "
      f"FT {f1['acc']:.2f} = {f1['wise_curve'][1][1]:.2f}")
assert abs(lp["acc"] - f1["wise_curve"][0][1]) < 0.15 and abs(f1["acc"] - f1["wise_curve"][1][1]) < 0.15

# 6
c = C(mode="last", k=2, epochs=2, flip=True, rrc=0.5, color=0.2, mixup=0.4, drop_path=0.1)
r1, r2 = ft.evaluate_dev(c, 0, x, y), ft.evaluate_dev(c, 0, x, y)
print(f"6. determinism: {r1['acc']:.3f} / {r2['acc']:.3f}, loss {r1['loss_last']:.6f} / {r2['loss_last']:.6f}")
assert r1["acc"] == r2["acc"]
print("all checks passed on", ft.DEVICE)
