#!/usr/bin/env python3
"""Standalone entry using the existing dataset grid and shared FNN spline runner."""
import argparse
from dataclasses import fields
from pathlib import Path
import json
import os
import sys

# Support both `python -m benchmark.fnn_spline.run` and direct script execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from upstream_cache_identity import apply_repro_env
apply_repro_env()
os.environ.setdefault('MPLBACKEND', 'Agg')

import pandas as pd
import torch
import run_experiments as batch
from benchmark.fnn_spline.config import FNNSplineConfig, fnn_spline_output_dir
from benchmark.fnn_spline.baseline import run_fnn_spline_baseline
from upstream_cache_identity import build_reproducibility_manifest


def summarize(root):
    root = Path(root) / 'benchmark' / 'fnn_spline'
    rows = []
    for path in sorted(root.rglob('metrics_fnn_spline.csv')):
        frame = pd.read_csv(path)
        frame['setting'] = path.parent.parent.name
        frame['data_group'] = path.parents[3].name
        frame['path'] = str(path)
        rows.append(frame)
    if not rows:
        raise ValueError(f'no fnn_spline results in {root}')
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(root / 'metrics_fnn_spline_all_seeds.csv', index=False)
    summary = frame.groupby(['data_group', 'dataset', 'setting'])[['mape', 'rmse', 'mae']].agg(['count', 'mean', 'std'])
    summary.to_csv(root / 'metrics_fnn_spline_mean_std.csv')
    print(summary.to_string())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'summarize', 'compare'])
    parser.add_argument('--datasets', default='yueyang', help='Existing grid names, comma-separated; all for all datasets')
    parser.add_argument('--seeds', default='1', help='Comma-separated; project seed set: 1,2,3,4,42')
    parser.add_argument('--run-dir', help='fnn_spline output for common-point comparison')
    parser.add_argument('--reference-csv', help='Existing TA/Selection test_load_curves CSV')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--save-dir', default='results')
    for f in fields(FNNSplineConfig):
        parser.add_argument('--'+f.name.replace('_','-'), type=type(f.default), default=f.default)
    args = parser.parse_args()
    if args.mode == 'compare':
        from benchmark.fnn_spline.baseline import compare_on_valid_points
        if not args.run_dir or not args.reference_csv:
            parser.error('compare requires --run-dir and --reference-csv')
        print(compare_on_valid_points(args.run_dir, args.reference_csv).to_string(index=False))
        return
    if args.mode == 'summarize':
        summarize(args.save_dir)
        return
    requested = {v.lower() for v in args.datasets.split(',')}
    datasets = batch.DATASETS if requested == {'all'} else [d for d in batch.DATASETS if d['name'].lower() in requested]
    unknown = requested - {d['name'].lower() for d in datasets} - {'all'}
    if unknown or not datasets:
        parser.error(f'unknown datasets: {unknown}; available: {[d["name"] for d in batch.DATASETS]}')
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    fixed = {**batch.FIXED_ARGS, '--save_dir': str(Path(args.save_dir).resolve()), '--device': str(device)}
    fixed.update({'--fnn_spline_'+f.name: getattr(args, f.name) for f in fields(FNNSplineConfig)})
    for dataset in datasets:
        run_args = batch.merge_run_args(fixed, dataset, {'--model':'fnn_spline'})
        ns = batch._args_namespace(run_args)
        for seed in map(int, args.seeds.split(',')):
            out = fnn_spline_output_dir(ns, seed)
            manifest = build_reproducibility_manifest(ns, seed)
            if batch.run_complete(out, 'fnn_spline', run_args, manifest):
                print(f'[skip] {out}')
                continue
            print(f'[run] {out}', flush=True)
            run_fnn_spline_baseline(ns, seed, device, out)
            (out/'reproducibility.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
