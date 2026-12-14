"""Checks for official split loading and the training-data boundary."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import experiment as method


class ProtocolChecks(unittest.TestCase):
    def test_official_partition_indices_and_label_order(self):
        train = np.full((100, 32, 32, 3), 19, dtype=np.uint8)
        test = np.full((4, 32, 32, 3), 241, dtype=np.uint8)
        ytr, yte = np.repeat([8, 3], 50), np.array([3, 8, 8, 3])
        def pool(root, train=True):
            return (globals_train, ytr) if train else (test, yte)
        globals_train = train
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'split-02.json'
            split = dict(train_indices=list(range(100)), test_indices=list(range(4)),
                         classes_original=[8, 3], label_mapping={'8': 0, '3': 1})
            path.write_text(json.dumps(split))
            with patch.object(method, 'load_cifar', side_effect=pool):
                a, b, c, d, classes, _ = method.load_evaluation_split(path, folder)
                np.testing.assert_array_equal(a, train)
                np.testing.assert_array_equal(c, test)
                np.testing.assert_array_equal(classes, [8, 3])
                np.testing.assert_array_equal(method.remap_labels(d, classes), [1, 0, 0, 1])
                split['test_indices'] = [-1, 1, 2, 3]
                path.write_text(json.dumps(split))
                with self.assertRaises(ValueError):
                    method.load_evaluation_split(path, folder)

    def test_fitting_ignores_test_labels_and_keeps_original_ids(self):
        rng = np.random.RandomState(17)
        xtr = rng.randint(0, 256, (100, 32, 32, 3), dtype=np.uint8)
        ytr = np.repeat([3, 8], 50)
        xte = rng.randint(0, 256, (5, 32, 32, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            method.write_json(root / 'config.json', dict(challenge=1,
                config=dict(features='color8', kernel='linear', C=1.0)))
            outputs = []
            for label in [3, 8]:
                np.savez(root / 'input.npz', x_train=xtr.transpose(0, 3, 1, 2),
                         y_train=ytr, x_test=xte / 255., y_test=np.full(5, label))
                pred, _ = method.final_evaluation(root / 'input.npz', root / 'config.json',
                                                  root, root / f'out{label}')
                outputs.append(pred)
                self.assertTrue(set(pred).issubset({3, 8}))
            np.testing.assert_array_equal(*outputs)

    def test_scaler_never_fits_on_evaluation_features(self):
        X = np.array([[0., 2.], [2., 4.], [10., 12.], [12., 14.]])
        model = method.make_classifier(1, dict(kernel='linear', C=1)).fit(X, [0, 0, 1, 1])
        model.predict(np.full((3, 2), 100000.))
        np.testing.assert_array_equal(model[0].mean_, X.mean(axis=0))


if __name__ == '__main__':
    unittest.main()
