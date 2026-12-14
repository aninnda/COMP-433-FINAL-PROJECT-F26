"""Batch evaluation of fixed configurations on official split files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiment import (DinoEncoder, as_uint8_images, final_evaluation, hardware_info,
                        load_evaluation_split, make_classifier, remap_labels, write_json)


def evaluate_files(paths, config_file, root, out, pred_dir, device='auto', threads=4,
                   batch_size=32, feature_cache=None, benchmark_instances=1):
    files = []
    for value in paths:
        path = Path(value)
        files.extend(sorted(path.glob('split-*.json')) if path.is_dir() else [path])
    if not files or len(set(p.resolve() for p in files)) != len(files):
        raise ValueError('Provide distinct split files or a folder containing split-*.json.')
    selected = json.loads(Path(config_file).read_text())
    challenge, cfg = int(selected['challenge']), selected['config']
    if feature_cache is not None and challenge != 2:
        raise ValueError('The optional feature cache is for the frozen DINO method only.')
    encoder = DinoEncoder(root, device, threads, batch_size) if challenge == 2 else None
    rows, benchmark_rows = [], []
    cache = {}
    cache_path = Path(feature_cache) if feature_cache else None
    if cache_path and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as saved:
            if str(saved['provenance']) != json.dumps(encoder.metadata_for_cache(), sort_keys=True):
                raise ValueError('Feature cache checkpoint or preprocessing differs.')
            cache = dict(zip(saved['keys'].tolist(), saved['embeddings']))

    def frozen_features(images):
        keys = [hashlib.sha256(image.tobytes()).hexdigest() for image in images]
        missing = dict((k, image) for k, image in zip(keys, images) if k not in cache)
        if missing:
            keys_missing = list(missing)
            print(f'  Extracting {len(missing)} uncached frozen image features', flush=True)
            features, _ = encoder.extract(np.stack(list(missing.values())))
            cache.update(zip(keys_missing, features))
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, keys=np.array(list(cache)),
                embeddings=np.stack(list(cache.values())),
                provenance=json.dumps(encoder.metadata_for_cache(), sort_keys=True))
        return np.stack([cache[k] for k in keys])

    for number, file in enumerate(files, 1):
        print(f'Challenge {challenge}: {file.name} ({number}/{len(files)})', flush=True)
        target = Path(pred_dir) / f'{file.stem}_best'
        if cache_path is None:
            predictions, metrics = final_evaluation(file, config_file, root, target,
                                                     device, threads, batch_size, encoder)
        else:
            xtr, ytr, xte, yte, classes, info = load_evaluation_split(file, root)
            Xtr, Xte = frozen_features(xtr), frozen_features(xte)
            with threadpool_limits(limits=threads):
                model = make_classifier(challenge, cfg)
                start = time.perf_counter()
                model.fit(Xtr, remap_labels(ytr, classes))
                fit_s = time.perf_counter() - start
                start = time.perf_counter()
                pred01 = model.predict(Xte)
                predict_s = time.perf_counter() - start
            predictions = classes[pred01]
            target.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target / 'predictions.npz', pred=predictions,
                                pred01=pred01, classes=classes)
            metrics = dict(n_train=len(ytr), n_test=len(xte), training_labels=classes.tolist(),
                train_total_s=None, inference_total_s=None, inference_ms_per_image=None,
                head_fit_s=fit_s, head_predict_s=predict_s,
                timing_protocol='Cached frozen features for accuracy only. '
                    'Full pipeline timing is reported separately under uncached_benchmarks.')
            if yte is not None:
                metrics['test_accuracy_pct'] = 100 * float(np.mean(predictions == yte))
            write_json(target / 'final_metrics.json', metrics)
            if number <= benchmark_instances:
                fresh, bench = final_evaluation(file, config_file, root,
                    target / 'uncached_benchmark', device, threads, batch_size, encoder)
                np.testing.assert_array_equal(fresh, predictions)
                benchmark_rows.append(dict(file=file.name, **bench))
        row = dict(file=file.name, classes=metrics['training_labels'], n_train=metrics['n_train'],
                   n_test=metrics['n_test'], acc=metrics.get('test_accuracy_pct'),
                   train_s=metrics['train_total_s'], infer_s=metrics['inference_total_s'],
                   infer_ms_per_img=metrics['inference_ms_per_image'],
                   pred_file=os.path.relpath(target / 'predictions.npz', Path(out).resolve().parent))
        rows.append(row)
        scores = [r['acc'] for r in rows if r['acc'] is not None]
        summary = dict(instances=len(rows), labelled_instances=len(scores),
                       accuracy_mean_pct=float(np.mean(scores)) if scores else None,
                       accuracy_std_pct=float(np.std(scores, ddof=0)) if scores else None,
                       timing_instances=len(benchmark_rows) if cache_path else len(rows))
        result = dict(configs={'best': cfg}, challenge=challenge, hardware=hardware_info(threads),
            provenance=encoder.metadata() if encoder else None, runs={'best': rows},
            summary=summary, uncached_benchmarks=benchmark_rows,
            status='COMPLETE' if number == len(files) else 'RUNNING',
            prediction_path_base='directory containing this JSON file',
            frozen_selection=selected, feature_cache_used=cache_path is not None,
            note='No test-time tuning. Fresh classifier/scaler for every split. '
                 'Cached features never carry classifier parameters or labels across instances.')
        write_json(out, result)
        pd.DataFrame(rows).to_csv(Path(out).with_suffix('.csv'), index=False)
        print(f"  Accuracy {row['acc']}; completed mean {summary['accuracy_mean_pct']:.3f}%"
              if scores else '  Predictions saved without labels', flush=True)
    lines = ['# Official final evaluation', '',
             '| Split | Accuracy (%) | Train (s) | Inference (s) |',
             '|---|---:|---:|---:|']
    for row in rows:
        show = lambda value: '—' if value is None else f'{value:.4f}'
        lines.append(f"| {row['file']} | {show(row['acc'])} | {show(row['train_s'])} | {show(row['infer_s'])} |")
    lines += ['', f"Mean accuracy: {summary['accuracy_mean_pct']}; population standard deviation: "
              f"{summary['accuracy_std_pct']}; {len(rows)} instances."]
    if cache_path:
        lines += ['', 'Frozen feature caching was used for accuracy. Dashes are not zero times.',
                  'Full uncached feature extraction, fitting and inference were measured separately:']
        for b in benchmark_rows:
            lines.append(f"- {b['file']}: train {b['train_total_s']:.4f} s; "
                         f"inference {b['inference_total_s']:.4f} s "
                         f"({b['inference_ms_per_image']:.4f} ms/image).")
    lines += ['', f"Hardware: `{json.dumps(result['hardware'], sort_keys=True)}`"]
    Path(out).with_suffix('.md').write_text('\n'.join(lines) + '\n')
    return result


def cli(challenge, here):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', help='Official split JSON files or their splits folder')
    parser.add_argument('--data-root', default=str(here / 'data'))
    parser.add_argument('--out', default=str(here / 'results' / 'final_eval.json'))
    parser.add_argument('--pred-dir', default=str(here / 'results' / 'predictions'))
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--feature-cache', help='DINO accuracy cache; full timings measured separately')
    parser.add_argument('--benchmark-instances', type=int, default=1)
    args = parser.parse_args()
    if args.benchmark_instances < 1:
        parser.error('At least one full uncached timing benchmark is required with caching.')
    config = here / 'selected_config.json'
    if int(json.loads(config.read_text())['challenge']) != challenge:
        parser.error('Configuration belongs to a different challenge.')
    evaluate_files(args.paths, config, args.data_root, args.out, args.pred_dir,
                   args.device, args.threads, args.batch_size,
                   args.feature_cache, args.benchmark_instances)
