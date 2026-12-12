"""DflNet-T training/evaluation adapter reusing Trainer's training/early stopping."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
import hashlib
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmark.dflnet.config import config_from_args, PROTOCOL, LEGACY_PROTOCOL
from benchmark.dflnet.data import prepare_dflnet_data
from benchmark.dflnet.model import DflNetT
from trainer import Trainer
from utils import compute_metrics, set_seed, reproducible_dataloader_kwargs, save_forecast_csv


class _FiniteMSE(nn.MSELoss):
    def forward(self, prediction, target):
        loss = super().forward(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError('DflNet-T encountered nonfinite MSE')
        return loss


class DflNetTTrainer(Trainer):
    """Only adapts batches/scheduler; original training and early stopping reused."""
    def __init__(self, config, model, out, device):
        args = SimpleNamespace(metrics_config={'train': [], 'val': []}, num_epochs=config.epochs,
                               patience=config.patience, lr=config.learning_rate,
                               weight_decay=config.weight_decay, warmup_epochs=1,
                               sample_weighted_loss=True)
        super().__init__(args, model, 'dflnet', device=device, results_root=str(out),
                         checkpoint_dir=str(out / 'checkpoints'))
        # Existing Trainer constructs a warmup scheduler; this method uses the
        # Table I cosine schedule without warmup, at the specified initial LR.
        for group in self.optimizer.param_groups:
            group['lr'] = config.learning_rate
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.epochs)
        self.criterion = _FiniteMSE()

    def prepare_batch(self, batch):
        x, y = (v.to(self.device) for v in batch)
        return {'history': x}, None, None, None, None, y, None


def make_loader(split, batch_size, seed, shuffle=False):
    dataset = TensorDataset(torch.from_numpy(split['history']), torch.from_numpy(split['load_target']))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False,
                      **reproducible_dataloader_kwargs(seed))


def predict(model, split, batch_size=96, device='cpu'):
    model = model.to(device).eval()
    outputs = []
    with torch.no_grad():
        for x, _ in make_loader(split, batch_size, seed=0):
            outputs.append(model(x.to(device)).cpu().numpy())
    result = np.concatenate(outputs)
    if not np.isfinite(result).all():
        raise FloatingPointError('nonfinite DflNet-T prediction')
    return result


def source_digest(args):
    path = Path(args.sub_data_file)
    if not path.is_absolute():
        path = Path(args.data_dir) / path
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_test_results(model, data, out, config, seed, device):
    test = data.splits['test']
    prediction = data.load_scaler.inverse_transform(predict(model, test, config.batch_size, device))
    actual = data.load_scaler.inverse_transform(test['load_target'])
    metrics = compute_metrics(prediction, actual, training_series=data.training_series[np.isfinite(data.training_series)])
    pd.DataFrame({'forecast_time': test['forecast_time'].ravel(), 'target_row': test['target_row'],
                  'actual_denorm': actual.ravel(), 'dflnet_prediction_denorm': prediction.ravel()}).to_csv(
                      out / 'test_load_curves_dflnet.csv', index=False)
    save_forecast_csv(str(out / 'test_forecast_dflnet.csv'), test['forecast_time'], prediction, actual)
    metrics_df = pd.DataFrame([{'split': 'test', 'model': 'dflnet', 'seed': int(seed), **metrics}])
    metrics_df.to_csv(out / 'metrics_dflnet.csv', index=False)
    print(metrics_df.to_string(index=False), flush=True)
    return metrics_df


class _Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, value):
        self.stream.write(value)
        self.log.write(value)
        self.log.flush()

    def flush(self):
        self.stream.flush()
        self.log.flush()


def run_dflnet_baseline(args, seed, device, out_subdir, data=None):
    config = config_from_args(args)
    out = Path(out_subdir)
    out.mkdir(parents=True, exist_ok=True)
    # Also protect callers supplying an explicit directory, beyond versioned paths.
    info_path, checkpoint_path = out / 'dflnet_baseline_info.json', out / 'checkpoints/best.pt'
    for path in (info_path, checkpoint_path):
        if path.is_file():
            existing = (json.loads(path.read_text()) if path == info_path
                        else torch.load(path, map_location='cpu', weights_only=False))
            # Trainer checkpoints acquire metadata only after training finishes;
            # permit retrying interrupted v2 runs, identified by both norm keys.
            incomplete_v2 = (path == checkpoint_path and existing.get('protocol') is None
                             and all(f'tcmix.{name}.norm.weight' in existing.get('model_state_dict', {})
                                     for name in ('temporal_norm', 'channel_norm')))
            if existing.get('protocol') != PROTOCOL and not incomplete_v2:
                raise ValueError(f'refusing to overwrite another DflNet-T protocol: {out}')
    started = time.perf_counter()
    set_seed(seed)
    data = prepare_dflnet_data(args) if data is None else data
    val_audit = data.audit.query("split == 'val' and included")
    if (not data.info.get('validation_origin_guard')
            or (val_audit.forecast_origin < pd.Timestamp(data.info['scaler_fit_end'])).any()):
        raise ValueError('v2 requires validation forecast origins at or after training fit end')
    (out / 'metrics_dflnet.csv').unlink(missing_ok=True)
    data.audit.to_csv(out / 'dflnet_sample_alignment.csv', index=False)
    model = DflNetT(config.input_length, config.max_lag, config.hidden_dim, config.output_length)
    trainer = DflNetTTrainer(config, model, out, device)
    with (out / 'training_dflnet.log').open('w', encoding='utf-8') as log, redirect_stdout(_Tee(sys.stdout, log)):
        print('[dflnet] ' + json.dumps(data.info, ensure_ascii=False), flush=True)
        trainer.train(make_loader(data.splits['train'], config.batch_size, seed, shuffle=True),
                      make_loader(data.splits['val'], config.batch_size, seed))
        history = pd.DataFrame(trainer.history)
        history.to_csv(out / 'training_history_dflnet.csv', index=False)
        checkpoint = torch.load(out / 'checkpoints/best.pt', map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])  # explicit disk roundtrip before test
        checkpoint.update({'config': asdict(config), 'seed': int(seed), 'protocol': PROTOCOL})
        torch.save(checkpoint, out / 'checkpoints/best.pt')
        data_args = {key: getattr(args, key) for key in ('data_dir', 'sub_data_file', 'start_date', 'end_date',
                                                       'test_start', 'test_end', 'look_back_wins', 'step_hours')}
        data_args.update({'dflnet_' + k: v for k, v in asdict(config).items()})
        # Only this benchmark's preprocessing; never refit scalers in test-only mode.
        joblib.dump({'load_scaler': data.load_scaler, 'temp_scaler': data.temp_scaler,
                     'args': data_args, 'source_sha256': source_digest(args), 'seed': int(seed)},
                    out / 'preprocessing_dflnet.joblib')
        info = {'protocol': PROTOCOL, 'seed': int(seed), 'config': asdict(config), **data.info,
                'paper_details_verified': True, 'paper_source': 'space-separated filename, Section II / Fig.3 / Table I',
                'adaptations': ['temperature-only input', 'hourly sampling; direct single-point head',
                                'load-channel centered trough mask per Fig.3',
                                'both LayerNorms over time independently per channel; paper does not fix axes',
                                'shared lag scorer; hidden_dim used by all two-layer networks'],
                'best_epoch': checkpoint['epoch'], 'best_val_mse': checkpoint['val_loss'],
                'epochs_completed': len(history), 'device': str(device),
                'parameters': sum(p.numel() for p in model.parameters()),
                'uses_forecast_temperature': False, 'selection_or_rulecosi': False,
                'source_sha256': source_digest(args), 'elapsed_seconds': time.perf_counter() - started}
        (out / 'dflnet_baseline_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        metrics = save_test_results(model, data, out, config, seed, device)
    return metrics


def evaluate_saved(run_dir, device='cpu'):
    """Test-only: load best checkpoint and fitted preprocessing; no optimization."""
    out = Path(run_dir)
    prep = joblib.load(out / 'preprocessing_dflnet.joblib')
    args = SimpleNamespace(**prep['args'])
    if source_digest(args) != prep['source_sha256']:
        raise ValueError('source data changed since training; refusing silent evaluation on a different dataset')
    config = config_from_args(args)
    checkpoint = torch.load(out / 'checkpoints/best.pt', map_location='cpu')
    protocol = checkpoint['protocol']
    if protocol not in (PROTOCOL, LEGACY_PROTOCOL) or checkpoint['config'] != asdict(config):
        raise ValueError('checkpoint/preprocessor protocol or config mismatch')
    legacy = protocol == LEGACY_PROTOCOL
    data = prepare_dflnet_data(args, scalers=(prep['load_scaler'], prep['temp_scaler']),
                                validation_origin_guard=not legacy)
    model = DflNetT(config.input_length, config.max_lag, config.hidden_dim, config.output_length,
                   normalization_axis='joint' if legacy else 'time')
    model.load_state_dict(checkpoint['model_state_dict'])
    return save_test_results(model, data, out, config, prep['seed'], device)
