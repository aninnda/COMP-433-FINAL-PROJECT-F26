"""COMP 433: classical features, self-supervised transfer and final evaluation.

Development fits only the 100 designated training images in each instance.
Validation selects one global configuration; it is never used in fit().
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import random
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog',
           'frog', 'horse', 'ship', 'truck']
CIFAR_URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
CIFAR_MD5 = 'c58f30108f718f92721af3b95e74349a'
DINO_URL = ('https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/'
            'dino_deitsmall16_pretrain.pth')
DINO_SHA256 = '1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


@lru_cache(maxsize=4)
def load_cifar(root, train=True):
    """Read official CIFAR-10 train batches, or test_batch for final scoring.

    Only deserialize the official archive after checking its published checksum.
    Development uses train=True only. Official JSON test indices refer to the
    separate test_batch, matching the team's final-evaluation convention.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'cifar-10-python.tar.gz'
    if not archive.exists():
        print('Downloading official CIFAR-10 train/test archive...', flush=True)
        temporary = archive.with_suffix('.download')
        urllib.request.urlretrieve(CIFAR_URL, temporary)
        if hashlib.md5(temporary.read_bytes()).hexdigest() != CIFAR_MD5:
            raise ValueError('Downloaded CIFAR-10 checksum mismatch.')
        temporary.replace(archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != CIFAR_MD5:
        raise ValueError('CIFAR-10 checksum mismatch: remove the damaged archive.')
    images, labels = [], []
    with tarfile.open(archive, 'r:gz') as tar:
        names = [f'data_batch_{k}' for k in range(1, 6)] if train else ['test_batch']
        for name in names:
            member = tar.extractfile(f'cifar-10-batches-py/{name}')
            batch = pickle.load(member, encoding='bytes')
            images.append(batch[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
            labels.extend(batch[b'labels'])
    return np.concatenate(images), np.asarray(labels, dtype=np.int64)


def split_indices(targets, seed):
    """Exact split algorithm from the instructor's uploaded notebook."""
    rng = np.random.RandomState(seed)
    classes = rng.permutation(10)[:2]
    targets = np.asarray(targets)
    train_ids, val_ids = [], []
    for label in classes:
        ids = rng.permutation(np.flatnonzero(targets == label))
        train_ids.extend(ids[:50])
        val_ids.extend(ids[50:400])
    return classes, np.array(train_ids), np.array(val_ids)


def remap_labels(labels, classes):
    mapping = {int(label): i for i, label in enumerate(classes)}
    return np.asarray([mapping[int(y)] for y in labels], dtype=np.int64)


def validate_images(images):
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3) or images.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB image array of shape (N, 32, 32, 3).')
    return images


def handcrafted_features(images, kind):
    """Fixed descriptors: no learned filters, weights, statistics or vocabulary."""
    from skimage.feature import hog

    images = validate_images(images)
    if kind == 'pixels':
        return images.reshape(len(images), -1).astype(np.float32) / 255.0
    result = []
    for image in images:
        parts = []
        if kind.startswith('hog'):
            cell = int(kind.split('_')[0][3:])
            parts.append(hog(image.astype(np.float32) / 255.0, orientations=9,
                             pixels_per_cell=(cell, cell), cells_per_block=(2, 2),
                             block_norm='L2-Hys', channel_axis=-1))
        if 'color' in kind:
            bins = int(kind.split('color')[-1])
            # Independent RGB histograms, normalized by pixel count.
            parts.extend(np.histogram(image[:, :, ch], bins=bins, range=(0, 256))[0]
                         / float(image.shape[0] * image.shape[1]) for ch in range(3))
        if not parts:
            raise ValueError(f'Unknown descriptor: {kind}')
        result.append(np.concatenate(parts))
    return np.asarray(result, dtype=np.float32)


class PrototypeClassifier(ClassifierMixin, BaseEstimator):
    """Cosine nearest class mean; all prototypes are fitted on training data."""
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        X = Normalizer().transform(X)
        self.prototypes_ = np.stack([X[y == c].mean(axis=0) for c in self.classes_])
        self.prototypes_ = Normalizer().transform(self.prototypes_)
        return self

    def predict(self, X):
        return self.classes_[(Normalizer().transform(X) @ self.prototypes_.T).argmax(axis=1)]


def make_classifier(challenge, cfg):
    if challenge == 1:
        return make_pipeline(StandardScaler(), SVC(C=cfg['C'], kernel=cfg['kernel'],
                                                   gamma='scale', cache_size=256))
    name = cfg['classifier']
    if name == 'prototype':
        return PrototypeClassifier()
    if name == 'knn':
        return make_pipeline(Normalizer(), KNeighborsClassifier(
            n_neighbors=cfg['k'], metric='cosine', algorithm='brute'))
    if name == 'logreg':
        return make_pipeline(Normalizer(), LogisticRegression(C=cfg['C'], max_iter=3000))
    if name == 'linear_svm':
        return make_pipeline(Normalizer(), SVC(C=cfg['C'], kernel='linear'))
    raise ValueError(name)


def candidates(challenge):
    if challenge == 1:
        return [dict(features=f, kernel=k, C=c)
                for f in ['pixels', 'color8', 'color16', 'hog4', 'hog8',
                          'hog4_color8', 'hog8_color8']
                for k in ['linear', 'rbf'] for c in [0.01, 0.1, 1., 10., 100.]]
    return ([dict(classifier='prototype')]
            + [dict(classifier='knn', k=k) for k in [1, 3, 5, 9]]
            + [dict(classifier=k, C=c) for k in ['logreg', 'linear_svm']
               for c in [0.01, 0.1, 1., 10., 100.]])


def config_id(challenge, cfg):
    if challenge == 1:
        return f"{cfg['features']} | {cfg['kernel']} | C={cfg['C']:g}"
    if cfg['classifier'] == 'knn':
        return f"knn | k={cfg['k']}"
    if 'C' in cfg:
        return f"{cfg['classifier']} | C={cfg['C']:g}"
    return cfg['classifier']


def hardware_info(threads=4):
    cpu = platform.processor() or platform.machine()
    path = Path('/proc/cpuinfo')
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip()
                break
    versions = {}
    for name in ['numpy', 'scipy', 'pandas', 'scikit-learn', 'scikit-image',
                 'torch', 'torchvision', 'timm', 'pillow', 'threadpoolctl']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), threads=threads,
                python=platform.python_version(), platform=platform.platform(),
                versions=versions)


class DinoEncoder:
    """Original DINO ViT-S/16 backbone with official ImageNet weights.

    timm builds only the architecture. All keys must match the official weights.
    No ImageNet classification head and no CIFAR-10-pretrained weights are used.
    """
    def __init__(self, root, device='auto', threads=4, batch_size=32):
        import torch
        import timm
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode

        torch.set_num_threads(threads)
        self.torch = torch
        if device == 'auto':
            device = ('cuda' if torch.cuda.is_available() else
                      'mps' if torch.backends.mps.is_available() else 'cpu')
        self.device = torch.device(device)
        self.batch_size = batch_size
        start = time.perf_counter()
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        checkpoint = root / 'dino_deitsmall16_pretrain.pth'
        if not checkpoint.exists():
            print('Downloading original DINO ImageNet backbone...', flush=True)
            temporary = checkpoint.with_suffix('.download')
            urllib.request.urlretrieve(DINO_URL, temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != DINO_SHA256:
                raise ValueError('Downloaded DINO checkpoint checksum mismatch.')
            temporary.replace(checkpoint)
        self.download_and_load_start = start
        self.checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if self.checkpoint_sha256 != DINO_SHA256:
            raise ValueError('DINO checkpoint checksum mismatch.')
        self.model = timm.create_model('vit_small_patch16_224', pretrained=False,
                                        num_classes=0)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False).to(self.device)
        self.transform = transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.synchronize()
        self.setup_seconds = time.perf_counter() - start
        # Warm up outside measured feature extraction; synthetic pixels only.
        with torch.inference_mode():
            self.model(torch.zeros(1, 3, 224, 224, device=self.device))
        self.synchronize()

    def synchronize(self):
        if self.device.type == 'cuda':
            self.torch.cuda.synchronize()
        elif self.device.type == 'mps':
            self.torch.mps.synchronize()

    def extract(self, images):
        from PIL import Image
        images = validate_images(images)
        self.synchronize()
        start = time.perf_counter()
        result = []
        with self.torch.inference_mode():
            for i in range(0, len(images), self.batch_size):
                batch = self.torch.stack([self.transform(Image.fromarray(im))
                                          for im in images[i:i+self.batch_size]])
                result.append(self.model(batch.to(self.device)).cpu().numpy())
        self.synchronize()
        return np.concatenate(result), time.perf_counter() - start

    def metadata(self):
        return dict(model='original DINO ViT-S/16', architecture='vit_small_patch16_224',
                    pretraining='ImageNet-1k, self-supervised', checkpoint_url=DINO_URL,
                    checkpoint_sha256=self.checkpoint_sha256,
                    parameters=self.parameter_count, trainable_backbone_parameters=0,
                    embedding_dim=384, device=str(self.device), batch_size=self.batch_size,
                    resize=256, crop=224, interpolation='bicubic',
                    setup_including_possible_download_s=self.setup_seconds)

    def metadata_for_cache(self):
        """Only image-to-feature settings, never labels or fitted classifier state."""
        return dict(checkpoint_sha256=self.checkpoint_sha256,
                    architecture='vit_small_patch16_224', resize=256, crop=224,
                    interpolation='bicubic', mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                    torch=importlib.metadata.version('torch'),
                    timm=importlib.metadata.version('timm'),
                    pillow=importlib.metadata.version('pillow'))


def evaluate_head(challenge, cfg, Xtr, ytr, Xval, yval, train_feature_s, val_feature_s):
    model = make_classifier(challenge, cfg)
    start = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - start
    # Head-only latency is the median of 3 predictions, after a warm-up prediction.
    model.predict(Xval[:min(len(Xval), 8)])
    times = []
    for _ in range(3):
        start = time.perf_counter()
        pred = model.predict(Xval)
        times.append(time.perf_counter() - start)
    pred_s = float(np.median(times))
    return dict(accuracy_pct=100 * accuracy_score(yval, pred),
                train_feature_s=train_feature_s, head_fit_s=fit_s,
                train_total_s=train_feature_s+fit_s, eval_feature_s=val_feature_s,
                head_predict_s=pred_s, inference_total_s=val_feature_s+pred_s,
                inference_ms_per_image=1000*(val_feature_s+pred_s)/len(yval),
                feature_dim=Xtr.shape[1],
                confusion_matrix=json.dumps(confusion_matrix(yval, pred).tolist())), pred


def run_development(challenge, root, output, seeds, device='auto', threads=4, batch_size=32):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    images, labels = load_cifar(root)
    configs = candidates(challenge)
    enc = DinoEncoder(root, device, threads, batch_size) if challenge == 2 else None
    if challenge == 1:
        # Initialize descriptor imports on synthetic pixels before timing.
        for kind in dict.fromkeys(c['features'] for c in configs):
            handcrafted_features(np.zeros((1, 32, 32, 3), dtype=np.uint8), kind)
    write_json(output/'hardware.json', hardware_info(threads))
    if enc:
        write_json(output/'dino_provenance.json', enc.metadata())
    rows, manifest = [], []
    start_run = time.perf_counter()
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        classes, train_ids, val_ids = split_indices(labels, seed)
        assert len(train_ids) == 100 and len(val_ids) == 700
        assert len(set(train_ids)) == 100 and len(set(val_ids)) == 700
        assert not np.intersect1d(train_ids, val_ids).size
        ytr, yval = remap_labels(labels[train_ids], classes), remap_labels(labels[val_ids], classes)
        assert np.bincount(ytr).tolist() == [50, 50]
        manifest.append(dict(seed=seed, classes=classes.tolist(),
                             class_names=[CLASSES[c] for c in classes],
                             train_ids=train_ids.tolist(), validation_ids=val_ids.tolist()))
        print(f'Challenge {challenge}, seed {seed}: {[CLASSES[c] for c in classes]}', flush=True)
        kinds = list(dict.fromkeys(c['features'] for c in configs)) if challenge == 1 else ['dino']
        for kind in kinds:
            if enc:
                Xtr, tr_s = enc.extract(images[train_ids])
                Xval, val_s = enc.extract(images[val_ids])
                # Save ONLY this instance's embeddings; they are never used to fit other instances.
                np.savez_compressed(output/f'embeddings_seed_{seed}.npz',
                                    train_embeddings=Xtr, train_labels=ytr,
                                    validation_embeddings=Xval, validation_labels=yval,
                                    train_ids=train_ids, validation_ids=val_ids)
            else:
                start = time.perf_counter()
                Xtr = handcrafted_features(images[train_ids], kind)
                tr_s = time.perf_counter() - start
                start = time.perf_counter()
                Xval = handcrafted_features(images[val_ids], kind)
                val_s = time.perf_counter() - start
            for cfg in configs:
                if challenge == 1 and cfg['features'] != kind:
                    continue
                with threadpool_limits(limits=threads):
                    scores, _ = evaluate_head(challenge, cfg, Xtr, ytr, Xval, yval, tr_s, val_s)
                rows.append(dict(challenge=challenge, seed=seed, class_0=CLASSES[classes[0]],
                                 class_1=CLASSES[classes[1]], config_id=config_id(challenge, cfg),
                                 config_json=json.dumps(cfg, sort_keys=True), **scores))
            print(f'  {kind}: {Xtr.shape[1]} features; extraction '
                  f'{tr_s:.2f}s train / {val_s:.2f}s validation', flush=True)
        pd.DataFrame(rows).to_csv(output/'all_results.csv', index=False)
        write_json(output/'split_manifest.json', manifest)
    frame = pd.DataFrame(rows)
    summary = frame.groupby(['config_id', 'config_json'], as_index=False).agg(
        mean_accuracy_pct=('accuracy_pct', 'mean'), std_accuracy_pct=('accuracy_pct', lambda x: x.std(ddof=0)),
        mean_train_s=('train_total_s', 'mean'), mean_inference_s=('inference_total_s', 'mean'),
        mean_inference_ms_per_image=('inference_ms_per_image', 'mean'),
        instances=('seed', 'size'))
    # One global winner, never choose the best configuration independently per seed.
    summary = summary.sort_values(['mean_accuracy_pct', 'config_id'], ascending=[False, True])
    summary.to_csv(output/'summary.csv', index=False)
    winner = summary.iloc[0]
    write_json(output/'selected_config.json', dict(challenge=challenge,
               config=json.loads(winner.config_json), selection='highest mean development accuracy',
               seeds=list(seeds), development_accuracy_pct=float(winner.mean_accuracy_pct),
               development_std_pct=float(winner.std_accuracy_pct),
               evaluation_status='DEVELOPMENT ONLY; official final evaluation pending'))
    write_json(output/'run_metadata.json', dict(challenge=challenge, seeds=list(seeds),
               candidate_count=len(configs), fits=len(rows), wall_seconds=time.perf_counter()-start_run,
               timing='Extraction measured once per descriptor and instance; charged to every candidate. '
                      'Head prediction is median of 3 runs after warmup. Model/download setup separate.',
               metric='Population standard deviation across sampled instances, matching testbed.',
               data_policy='Each fit uses 100 train images only. No official CIFAR test batch read.'))
    print(summary.head(10).to_string(index=False), flush=True)
    return frame, summary



def as_uint8_images(value):
    x = np.asarray(value)
    if x.ndim == 4 and x.shape[1:] == (3, 32, 32):
        x = x.transpose(0, 2, 3, 1)
    if x.ndim != 4 or x.shape[1:] != (32, 32, 3) or not len(x):
        raise ValueError('Expected nonempty NHWC or NCHW 32x32 RGB images.')
    if x.dtype == np.uint8:
        return x
    if not np.issubdtype(x.dtype, np.number) or not np.isfinite(x).all():
        raise ValueError('Images must contain finite numeric pixels.')
    if np.issubdtype(x.dtype, np.floating) and x.min() >= 0 and x.max() <= 1:
        return np.rint(x * 255).astype(np.uint8)
    if x.min() < 0 or x.max() > 255:
        raise ValueError('Convert normalized images back to uint8 RGB before evaluation.')
    return np.rint(x).astype(np.uint8)


def _validated_indices(value, size, name):
    ids = np.asarray(value)
    if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu':
        raise ValueError(f'{name} must be a nonempty integer vector.')
    if ids.min() < 0 or ids.max() >= size or len(np.unique(ids)) != len(ids):
        raise ValueError(f'{name} contains out-of-range or duplicate indices.')
    return ids


def load_evaluation_split(path, root):
    path = Path(path)
    metadata = {}
    if path.suffix.lower() == '.json':
        metadata = json.loads(path.read_text())
        train_pool, train_targets = load_cifar(root, train=True)
        test_pool, test_targets = load_cifar(root, train=False)
        tr = _validated_indices(metadata['train_indices'], len(train_pool), 'train_indices')
        te = _validated_indices(metadata['test_indices'], len(test_pool), 'test_indices')
        # The pools differ: equal numeric indices do not indicate image overlap.
        xtr, ytr = train_pool[tr], train_targets[tr]
        xte, yte = test_pool[te], test_targets[te]
    elif path.suffix.lower() == '.npz':
        aliases = [('train_images', 'x_train', 'X_train', 'train_data'),
                   ('train_labels', 'y_train', 'Y_train', 'train_targets'),
                   ('test_images', 'x_test', 'X_test', 'test_data'),
                   ('test_labels', 'y_test', 'Y_test', 'test_targets')]
        with np.load(path, allow_pickle=False) as data:
            values = [next((data[k] for k in names if k in data), None) for names in aliases]
        xtr, ytr, xte, yte = values
        if any(v is None for v in [xtr, ytr, xte]):
            raise ValueError('NPZ requires training images/labels and test images. '
                             'For final_splits.npz use its companion splits/*.json files.')
    else:
        raise ValueError('Use an official split-NN.json file or an image-array NPZ.')
    xtr, xte = as_uint8_images(xtr), as_uint8_images(xte)
    ytr = np.asarray(ytr)
    if ytr.shape != (100,) or ytr.dtype.kind not in 'iu' or len(xtr) != 100:
        raise ValueError('Expected 100 training images and integer labels.')
    unique, counts = np.unique(ytr, return_counts=True)
    if len(unique) != 2 or counts.tolist() != [50, 50]:
        raise ValueError('Expected exactly two classes with 50 training images each.')
    classes = np.asarray(metadata.get('classes_original', unique))
    if classes.shape != (2,) or classes.dtype.kind not in 'iu' or set(classes) != set(unique):
        raise ValueError('classes_original disagrees with training labels.')
    expected_mapping = {str(int(c)): i for i, c in enumerate(classes)}
    if 'label_mapping' in metadata and metadata['label_mapping'] != expected_mapping:
        raise ValueError('Official label_mapping disagrees with classes_original.')
    if yte is not None:
        yte = np.asarray(yte)
        if yte.shape != (len(xte),) or yte.dtype.kind not in 'iu' or not np.isin(yte, classes).all():
            raise ValueError('Test labels must match the two training classes.')
    return xtr, ytr, xte, yte, classes, metadata


def fit_predict_split(xtr, ytr, xte, classes, challenge, cfg, root,
                      device='auto', threads=4, batch_size=32, encoder=None):
    """No test labels enter feature extraction, classifier fitting or prediction."""
    ytr01 = remap_labels(ytr, classes)
    if challenge == 1:
        # Initialize descriptor code outside the measured calls.
        handcrafted_features(np.zeros((1, 32, 32, 3), dtype=np.uint8), cfg['features'])
        start = time.perf_counter()
        Xtr = handcrafted_features(xtr, cfg['features'])
        tr_s = time.perf_counter() - start
        start = time.perf_counter()
        Xte = handcrafted_features(xte, cfg['features'])
        te_s = time.perf_counter() - start
        provenance = None
    elif challenge == 2:
        enc = encoder if encoder is not None else DinoEncoder(root, device, threads, batch_size)
        Xtr, tr_s = enc.extract(xtr)
        Xte, te_s = enc.extract(xte)
        provenance = enc.metadata()
    else:
        raise ValueError('challenge must be 1 or 2')
    with threadpool_limits(limits=threads):
        model = make_classifier(challenge, cfg)
        start = time.perf_counter()
        model.fit(Xtr, ytr01)
        fit_s = time.perf_counter() - start
        start = time.perf_counter()
        pred01 = model.predict(Xte)
        pred_s = time.perf_counter() - start
    return classes[pred01], dict(
        challenge=challenge, config=cfg, n_train=len(xtr), n_test=len(xte),
        train_feature_s=tr_s, head_fit_s=fit_s, train_total_s=tr_s + fit_s,
        eval_feature_s=te_s, head_predict_s=pred_s, inference_total_s=te_s + pred_s,
        inference_ms_per_image=1000 * (te_s + pred_s) / len(xte),
        training_labels=classes.tolist(), provenance=provenance,
        timing_protocol='Actual uncached feature extraction and one head prediction; '
                        'download, encoder setup and synthetic warmup excluded.')


def final_evaluation(split_file, config_file, root, output, device='auto', threads=4,
                     batch_size=32, encoder=None):
    xtr, ytr, xte, yte, classes, info = load_evaluation_split(split_file, root)
    selected = json.loads(Path(config_file).read_text())
    predictions, metrics = fit_predict_split(
        xtr, ytr, xte, classes, int(selected['challenge']), selected['config'], root,
        device, threads, batch_size, encoder)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'predictions.npy', predictions)
    pd.DataFrame({'prediction': predictions}).to_csv(output / 'predictions.csv', index=False)
    np.savez_compressed(output / 'predictions.npz', pred=predictions,
                        pred01=remap_labels(predictions, classes), classes=classes)
    metrics['hardware'] = hardware_info(threads)
    metrics['label_mapping'] = {str(int(c)): i for i, c in enumerate(classes)}
    metrics['split_metadata'] = {k: v for k, v in info.items()
                                  if k not in ['train_indices', 'test_indices']}
    if yte is not None:
        metrics['test_accuracy_pct'] = 100 * accuracy_score(yte, predictions)
    write_json(output / 'final_metrics.json', metrics)
    return predictions, metrics



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    dev = sub.add_parser('dev')
    dev.add_argument('--challenge', type=int, choices=[1, 2], required=True)
    dev.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    final = sub.add_parser('final')
    final.add_argument('--split', required=True)
    final.add_argument('--config', required=True)
    for p in [dev, final]:
        p.add_argument('--data-root', default='data')
        p.add_argument('--output', required=True)
        p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
        p.add_argument('--threads', type=int, default=4)
        p.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.command == 'dev':
        if len(set(args.seeds)) != len(args.seeds):
            parser.error('Seeds must be unique.')
        run_development(args.challenge, args.data_root, args.output, args.seeds,
                        args.device, args.threads, args.batch_size)
    else:
        final_evaluation(args.split, args.config, args.data_root, args.output,
                         args.device, args.threads, args.batch_size)


if __name__ == '__main__':
    main()
