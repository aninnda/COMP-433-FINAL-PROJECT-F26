"""Caching must reuse frozen features, never a fitted task classifier."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import batch_evaluation as batch
from experiment import write_json


class FakeFrozenEncoder:
    calls = 0

    def __init__(self, *args, **kwargs):
        pass

    def metadata(self):
        return {'model': 'synthetic test fixture, not a DINO benchmark'}

    def metadata_for_cache(self):
        return self.metadata()

    def extract(self, images):
        FakeFrozenEncoder.calls += 1
        x = images.mean(axis=(1, 2)).astype(np.float32) / 255.
        return x, 0.01


class CacheChecks(unittest.TestCase):
    def test_new_classifier_per_instance_and_honest_timing(self):
        a = np.tile(np.array([240, 10, 10], dtype=np.uint8), (50, 32, 32, 1))
        b = np.tile(np.array([10, 10, 240], dtype=np.uint8), (50, 32, 32, 1))
        x = np.concatenate([a, b])
        test = x[[0, 50, 1, 51]]
        labels = np.repeat([3, 8], 50)
        FakeFrozenEncoder.calls = 0
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / 'config.json', dict(challenge=2,
                config=dict(classifier='logreg', C=10.0)))
            for number, y in [(1, labels), (2, labels[::-1])]:
                np.savez(root / f'input{number}.npz', train_images=x, train_labels=y,
                         test_images=test, test_labels=y[[0, 50, 1, 51]])
            with patch.object(batch, 'DinoEncoder', FakeFrozenEncoder):
                result = batch.evaluate_files([root / 'input1.npz', root / 'input2.npz'],
                    root / 'config.json', root, root / 'final.json', root / 'predictions',
                    feature_cache=root / 'cache.npz', benchmark_instances=1)
            self.assertEqual(result['summary']['instances'], 2)
            self.assertEqual(result['summary']['accuracy_mean_pct'], 100.0)
            self.assertEqual(result['summary']['timing_instances'], 1)
            for row in result['runs']['best']:
                self.assertIsNone(row['train_s'])
                self.assertIsNone(row['infer_s'])
                self.assertIsNone(row['infer_ms_per_img'])
            self.assertGreater(result['uncached_benchmarks'][0]['train_total_s'], 0)
            # Only two unique images exist; they are extracted for the first
            # cached split and again for its uncached timing, never for split 2.
            self.assertEqual(FakeFrozenEncoder.calls, 3)
            with np.load(root / 'predictions/input1_best/predictions.npz') as p:
                first = p['pred']
            with np.load(root / 'predictions/input2_best/predictions.npz') as p:
                second = p['pred']
            np.testing.assert_array_equal(second, first[::-1])


if __name__ == '__main__':
    unittest.main()
