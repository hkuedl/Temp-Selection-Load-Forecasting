#!/usr/bin/env python3
"""Direct DflNet-T CLI: train, test-only, and across-seed aggregation."""
import argparse
from pathlib import Path
import os
import sys

# Support both `python -m benchmark.dflnet.run` and direct script execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

os.environ.setdefault('MPLBACKEND', 'Agg')
from upstream_cache_identity import apply_repro_env
apply_repro_env()

import pandas as pd
import torch
from benchmark.dflnet.config import add_dflnet_arguments, dflnet_output_dir, config_from_args
from benchmark.dflnet.baseline import run_dflnet_baseline, evaluate_saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'test', 'summarize'])
    parser.add_argument('--dataset', default='yueyang', help='Name from existing batch DATASETS')
    parser.add_argument('--random-seed', type=int, default=42, help='Existing seed set: 1,2,3,4,42')
    parser.add_argument('--device', default='auto', help='auto / cpu / cuda[:index]')
    parser.add_argument('--save-dir', default='results')
    parser.add_argument('--run-dir', help='Existing DflNet-T output directory for test-only')
    parser.add_argument('--data-dir')
    parser.add_argument('--sub-data-file')
    for key in ('start-date', 'end-date', 'test-start', 'test-end'):
        parser.add_argument('--' + key)
    parser.add_argument('--look-back-wins', type=int, default=7, help='Existing benchmark test warmup only')
    parser.add_argument('--step-hours', type=int, default=24, help='Existing benchmark test warmup only')
    add_dflnet_arguments(parser)
    # Friendly aliases in this standalone CLI; notebook keeps isolated prefix.
    for key in ('input_length', 'forecast_horizon', 'output_length', 'train_ratio', 'max_lag',
                'hidden_dim', 'batch_size', 'learning_rate', 'weight_decay', 'epochs', 'patience', 'test_policy'):
        from benchmark.dflnet.config import DflNetTConfig
        parser.add_argument('--' + key.replace('_', '-'), dest='dflnet_' + key,
                            type=type(getattr(DflNetTConfig(), key)), default=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mode == 'summarize':
        frames = []
        for path in (Path(args.save_dir) / 'benchmark' / 'dflnet').rglob('metrics_dflnet.csv'):
            row = pd.read_csv(path)
            row['dataset'] = path.parents[3].name
            row['setting'] = path.parents[2].name
            row['path'] = str(path)
            frames.append(row)
        if not frames:
            parser.error('no DflNet-T metrics found')
        all_rows = pd.concat(frames, ignore_index=True)
        root = Path(args.save_dir) / 'benchmark' / 'dflnet'
        all_rows.to_csv(root / 'metrics_dflnet_all_seeds.csv', index=False)
        summary = all_rows.groupby(['dataset', 'setting'])[['mape', 'mae', 'rmse']].agg(['count', 'mean', 'std'])
        summary.to_csv(root / 'metrics_dflnet_mean_std.csv')
        print(summary.to_string())
        return
    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('requested CUDA is unavailable; use --device cpu or auto')
    if args.mode == 'test':
        if not args.run_dir:
            parser.error('test requires --run-dir')
        from utils import set_seed
        set_seed(args.random_seed)
        evaluate_saved(args.run_dir, device=device)
        return
    import run_experiments as batch
    matches = [d for d in batch.DATASETS if d['name'].lower() == args.dataset.lower()]
    if not matches and not (args.data_dir and args.sub_data_file):
        parser.error('unknown dataset; specify --data-dir and --sub-data-file for custom data')
    for key in ('data_dir', 'sub_data_file', 'start_date', 'end_date', 'test_start', 'test_end'):
        if getattr(args, key) is None:
            if matches:
                setattr(args, key, matches[0]['--' + key])
            else:
                parser.error('custom dataset requires explicit date boundaries')
    config = config_from_args(args)
    args.forecast_horizon, args.pred_len = config.forecast_horizon, config.output_length
    out = dflnet_output_dir(args, args.random_seed)
    print(f'DflNet-T output: {out}', flush=True)
    run_dflnet_baseline(args, args.random_seed, device, out)


if __name__ == '__main__':
    main()
