"""Standalone TFT adapter reusing project Trainer, metrics and CSV conventions."""
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from trainer import Trainer, CosineWarmupScheduler
from utils import set_seed, reproducible_dataloader_kwargs, compute_metrics, save_forecast_csv
from benchmark.tft.model import TFTDirect24
from benchmark.tft.config import PROTOCOL, config_from_args, output_identity
from benchmark.tft.data import prepare_tft_data, source_digest


class TargetMSE(nn.MSELoss):
    def forward(self, prediction, target):
        if prediction.ndim != 2 or prediction.shape[1] != 1 or prediction.shape != target.shape:
            raise ValueError('TFT loss must supervise only one target per sample [B,1]')
        loss = super().forward(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite TFT MSE')
        return loss


class TFTDirect24Trainer(Trainer):
    def __init__(self, config, model, out, device):
        args = SimpleNamespace(metrics_config={'train': [], 'val': []}, num_epochs=config.epochs,
            patience=config.patience, lr=config.learning_rate, weight_decay=config.weight_decay,
            warmup_epochs=config.warmup_epochs, sample_weighted_loss=True)
        super().__init__(args, model, 'tft', device=device, results_root=str(out),
                         checkpoint_dir=str(out / 'checkpoints'))
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        # Same schedule/checkpoint/early-stop/gradient clipping as project Trainer.
        self.scheduler = CosineWarmupScheduler(self.optimizer, config.warmup_epochs, config.epochs)
        # The shared scheduler initializes LR to zero; first optimization epoch
        # starts at the explicitly requested .001, then follows its cosine curve.
        for group in self.optimizer.param_groups:
            group['lr'] = config.learning_rate
        self.criterion = TargetMSE()

    def prepare_batch(self, batch):
        enc, dec, mask, target = (v.to(self.device) for v in batch)
        return {'encoder': enc, 'decoder': dec, 'temperature_mask': mask}, None, None, None, None, target, None


def make_loader(split, batch_size=64, seed=0, shuffle=False):
    ds = TensorDataset(*(torch.from_numpy(split[k]) for k in ('encoder', 'decoder', 'temperature_mask', 'load_target')))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False,
                      **reproducible_dataloader_kwargs(seed))


def predict(model, split, device='cpu'):
    model = model.to(device).eval()
    predictions, weights = [], []
    with torch.no_grad():
        for enc, dec, mask, _ in make_loader(split):
            pred, detail = model({'encoder': enc.to(device), 'decoder': dec.to(device),
                                  'temperature_mask': mask.to(device)}, return_interpretation=True)
            predictions.append(pred.cpu().numpy())
            weights.append(detail['future_vsn'][:, -1, -1].cpu().numpy())
    prediction = np.concatenate(predictions)
    if not np.isfinite(prediction).all():
        raise FloatingPointError('nonfinite test prediction')
    return prediction, np.concatenate(weights)


def save_common_comparison(args, data, out, tft_metrics):
    """Read existing Selection curves on TFT's exact valid rows; never refit."""
    full = data.splits['test']['full_alignment']
    valid = full.valid_for_evaluation.to_numpy(dtype=bool)
    rows = [{'model': 'tft', 'n_test': int(valid.sum()), **tft_metrics, 'source': str(out)}]
    group, stem = Path(args.data_dir).name, Path(args.sub_data_file).stem
    seed = json.loads((out / 'identity_tft.json').read_text())['seed']
    pattern = f'*/{group}/{stem}/hisTemp_RFalse_UFalse/-modelTemp_synthetic_forecast-discTemp_synthetic_forecast-errorVar_1.0/**/-seed{seed}/**/test_load_curves_*.csv'
    root = Path(args.save_dir) / 'classifier'
    for path in sorted(root.glob(pattern)):
        disc = path.relative_to(root).parts[0]
        if disc not in ('xgboost', 'random_forest'):
            continue
        frame = pd.read_csv(path)
        pred_col = 'data_driven_gated_prediction_denorm'
        if not {'time', 'actual_denorm', pred_col}.issubset(frame.columns):
            continue
        if len(frame) != len(full) or not np.array_equal(pd.to_datetime(frame.time), pd.to_datetime(full.time)):
            continue
        if not np.allclose(frame.actual_denorm, full.actual_denorm, rtol=1e-6, atol=1e-3):
            continue
        pred = frame[pred_col].to_numpy()[valid, None]
        if not np.isfinite(pred).all():
            continue
        metrics = compute_metrics(pred, full.actual_denorm.to_numpy()[valid, None],
                                   training_series=data.training_series[np.isfinite(data.training_series)])
        rows.append({'model': f'Selection_{disc}_{path.stem.removeprefix("test_load_curves_")}',
                     'n_test': int(valid.sum()), **metrics, 'source': str(path)})
    pd.DataFrame(rows).to_csv(out / 'metrics_tft_common_selection.csv', index=False)


def save_test_results(model, data, out, seed, device, args):
    test = data.splits['test']
    normalized, weights = predict(model, test, device)
    prediction = data.load_scaler.inverse_transform(normalized)
    actual = test['actual']
    metrics = compute_metrics(prediction, actual, training_series=data.training_series[np.isfinite(data.training_series)])
    aligned = test['full_alignment'].copy()
    aligned['tft_prediction_denorm'] = np.nan
    aligned['future_vsn_temperature_weight'] = np.nan
    aligned.loc[aligned.valid_for_evaluation, 'tft_prediction_denorm'] = prediction.ravel()
    aligned.loc[aligned.valid_for_evaluation, 'future_vsn_temperature_weight'] = weights
    aligned.to_csv(out / 'test_load_curves_tft.csv', index=False)
    aligned.loc[~aligned.valid_for_evaluation].to_csv(out / 'test_missing_history_tft.csv', index=False)
    save_common_comparison(args, data, out, metrics)
    save_forecast_csv(str(out / 'test_forecast_tft.csv'), test['forecast_time'], prediction, actual)
    result = pd.DataFrame([{'split': 'test', 'model': 'tft', 'seed': seed,
                           'n_test': len(actual), 'n_test_reference': len(aligned), **metrics}])
    result.to_csv(out / 'metrics_tft.csv.tmp', index=False)
    (out / 'metrics_tft.csv.tmp').replace(out / 'metrics_tft.csv')
    print(result.to_string(index=False), flush=True)
    return result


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


def run_tft_baseline(args, seed, device, out_subdir, data=None):
    if str(device).startswith('cuda') and os.environ.get('NVIDIA_TF32_OVERRIDE') != '0':
        raise RuntimeError('GPU TFT requires project REPRO_ENV before importing torch; use main.ipynb or apply_repro_env in a fresh process')
    out = Path(out_subdir)
    out.mkdir(parents=True, exist_ok=True)
    identity = {'seed': int(seed), 'source_sha256': source_digest(args), **output_identity(args)}
    identity_path = out / 'identity_tft.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('refusing to overwrite a different TFT input/configuration in this directory')
    identity_path.write_text(json.dumps(identity, ensure_ascii=False, indent=2))
    (out / 'metrics_tft.csv').unlink(missing_ok=True)
    set_seed(seed)
    start = time.perf_counter()
    c = config_from_args(args)
    data = prepare_tft_data(args, seed, cache_dir=out) if data is None else data
    data.audit.to_csv(out / 'tft_sample_alignment.csv', index=False)
    model = TFTDirect24(c.hidden_size, c.attention_heads, c.dropout)
    trainer = TFTDirect24Trainer(c, model, out, device)
    with (out / 'training_tft.log').open('w') as log, redirect_stdout(_Tee(sys.stdout, log)):
        print(json.dumps(data.info, ensure_ascii=False, indent=2), flush=True)
        trainer.train(make_loader(data.splits['train'], c.batch_size, seed, shuffle=True),
                      make_loader(data.splits['val'], c.batch_size, seed))
        history = pd.DataFrame(trainer.history)
        history.to_csv(out / 'training_history_tft.csv', index=False)
        checkpoint = torch.load(out / 'checkpoints/best.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        checkpoint.update({'config': asdict(c), 'seed': seed, 'protocol': PROTOCOL, 'identity': identity})
        torch.save(checkpoint, out / 'checkpoints/best.pt')
        joblib.dump({'load_scaler': data.load_scaler, 'temp_scaler': data.temp_scaler,
                     'args': vars(args), 'identity': identity}, out / 'preprocessing_tft.joblib')
        info = {**data.info, 'protocol': PROTOCOL, 'config': asdict(c), 'seed': seed,
                'best_epoch': checkpoint['epoch'], 'best_val_mse': checkpoint['val_loss'],
                'epochs_completed': len(history), 'device': str(device),
                'parameters': sum(p.numel() for p in model.parameters()),
                'elapsed_seconds': time.perf_counter()-start,
                'static_context': 'zero selection/enrichment context; zero encoder h/c; no static features',
                'interpretation_warning': 'VSN weight is not a causal contribution to prediction accuracy'}
        (out / 'tft_baseline_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
        return save_test_results(model, data, out, seed, device, args)


def evaluate_saved(run_dir, device='cpu'):
    if str(device).startswith('cuda') and os.environ.get('NVIDIA_TF32_OVERRIDE') != '0':
        raise RuntimeError('GPU reload requires apply_repro_env() before importing numpy/torch in a fresh process')
    out = Path(run_dir)
    prep = joblib.load(out / 'preprocessing_tft.joblib')
    args = SimpleNamespace(**prep['args'])
    if source_digest(args) != prep['identity']['source_sha256']:
        raise ValueError('source data changed since training')
    ckpt = torch.load(out / 'checkpoints/best.pt', map_location='cpu', weights_only=False)
    if ckpt['identity'] != prep['identity'] or ckpt['protocol'] != PROTOCOL:
        raise ValueError('checkpoint/preprocessing identity mismatch')
    # Test-only callers may start in a fresh process with TF32/determinism
    # defaults; use the identical numerical runtime as benchmark training.
    set_seed(ckpt['seed'])
    data = prepare_tft_data(args, ckpt['seed'], out, scalers=(prep['load_scaler'], prep['temp_scaler']))
    c = config_from_args(args)
    model = TFTDirect24(c.hidden_size, c.attention_heads, c.dropout)
    model.load_state_dict(ckpt['model_state_dict'])
    return save_test_results(model, data, out, ckpt['seed'], device, args)
