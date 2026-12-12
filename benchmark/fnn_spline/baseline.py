"""FNN3 optimizer adapter: full-batch LBFGS closure or mini-batch Adam.

Data, random seeds, metrics and CSV conventions reuse the project. Only this
model's optimizer loop differs from Trainer (which assumes ordinary step()).
"""
from dataclasses import asdict
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from benchmark.fnn_spline.config import config_from_args, output_identity, PROTOCOL
from benchmark.fnn_spline.data import prepare_fnn_spline_data
from benchmark.fnn_spline.model import FNNSpline
from utils import set_seed, compute_metrics, save_forecast_csv, reproducible_dataloader_kwargs


def load_fnn_spline_checkpoint(run_dir, device='cpu'):
    """Restore best weights plus train-fitted scalers, with no refitting."""
    out = Path(run_dir)
    ckpt = torch.load(out / 'checkpoints/best.pt', map_location=device, weights_only=False)
    if ckpt['protocol'] != PROTOCOL:
        raise ValueError('incompatible FNN spline checkpoint')
    model = FNNSpline(ckpt['input_dim'], ckpt['hidden_dim']).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    prep = joblib.load(out / 'preprocessing_fnn_spline.joblib')
    return model, prep, ckpt


def predict_raw(model, raw_features, preprocessing, device='cpu', batch_size=4096):
    x = preprocessing['feature_scaler'].transform(raw_features).astype(np.float32)
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            predictions.append(model(torch.from_numpy(x[start:start+batch_size]).to(device)).cpu().numpy())
    return preprocessing['target_scaler'].inverse_transform(np.concatenate(predictions))


def run_fnn_spline_baseline(args, seed, device, out_subdir, data=None):
    c = config_from_args(args)
    set_seed(seed)
    out = Path(out_subdir)
    out.mkdir(parents=True, exist_ok=True)
    identity = output_identity(args)
    identity_path = out / 'fnn_spline_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('refusing to overwrite a different fnn_spline configuration')
    identity_path.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding='utf-8')
    metric_path = out / 'metrics_fnn_spline.csv'
    metric_path.unlink(missing_ok=True)  # completion marker is written last
    started = time.perf_counter()
    data = prepare_fnn_spline_data(args, seed) if data is None else data
    data.audit.to_csv(out / 'fnn_spline_sample_alignment.csv', index=False)
    model = FNNSpline(data.splits['train']['features'].shape[1], c.hidden_dim).to(device)
    tensors = {k: tuple(torch.from_numpy(v[key]).to(device) for key in ('features', 'load_target'))
               for k,v in data.splits.items() if k != 'test'}
    x, y = tensors['train']; vx, vy = tensors['val']
    criterion = nn.MSELoss()
    if c.optimizer == 'lbfgs':
        optimizer = torch.optim.LBFGS(model.parameters(), lr=c.learning_rate,
                    max_iter=c.lbfgs_max_iter, line_search_fn='strong_wolfe')
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=c.learning_rate)
    loader = DataLoader(TensorDataset(x, y), batch_size=c.batch_size, shuffle=True,
                        **reproducible_dataloader_kwargs(seed)) if c.optimizer == 'adam' else None
    best, wait, history = float('inf'), 0, []
    (out / 'checkpoints').mkdir(exist_ok=True)
    with (out / 'training_fnn_spline.log').open('w', encoding='utf-8') as log:
        def report(message):
            print(message, flush=True)
            log.write(message+'\n'); log.flush()
        report('[fnn_spline] ' + json.dumps({**asdict(c), **data.info}, ensure_ascii=False))
        for epoch in range(1, c.epochs+1):
            model.train()
            closure_calls = 0
            if c.optimizer == 'lbfgs':
                def closure():
                    nonlocal closure_calls
                    closure_calls += 1
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(x), y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite FNN spline loss')
                    loss.backward()
                    return loss
                optimizer.step(closure)
            else:
                for bx, by in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(bx), by)
                    loss.backward()
                    optimizer.step()
            model.eval()
            with torch.no_grad():
                train_loss = float(criterion(model(x), y))
                val_loss = float(criterion(model(vx), vy))
            if not np.isfinite([train_loss, val_loss]).all():
                raise FloatingPointError('nonfinite FNN spline train/validation MSE')
            history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                                closure_calls=closure_calls))
            report(f'[fnn_spline] epoch={epoch}/{c.epochs} train_mse={train_loss:.8g} val_mse={val_loss:.8g}')
            if val_loss < best:
                best, wait = val_loss, 0
                torch.save({'protocol': PROTOCOL, 'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(), 'epoch': epoch,
                            'val_loss': val_loss, 'input_dim': model.input_dim, 'hidden_dim': model.hidden_dim,
                            'config': asdict(c), 'seed': int(seed)}, out / 'checkpoints/best.pt')
            else:
                wait += 1
            if wait >= c.patience:
                report(f'[fnn_spline] early stopping: {wait} epochs without validation improvement')
                break
        pd.DataFrame(history).to_csv(out / 'training_history_fnn_spline.csv', index=False)
        prep = {'feature_scaler': data.feature_scaler, 'target_scaler': data.target_scaler,
                'identity': identity, 'feature_names': data.info['feature_names']}
        joblib.dump(prep, out / 'preprocessing_fnn_spline.joblib')
        model, prep, ckpt = load_fnn_spline_checkpoint(out, device)
        test = data.splits['test']
        prediction = predict_raw(model, test['raw_features'], prep, device)
        actual = test['actual']
        metrics = compute_metrics(prediction, actual, training_series=data.training_series)
        dataset = Path(args.sub_data_file).stem
        row = {'split': 'test', 'model': 'fnn_spline', 'dataset': dataset, 'seed': int(seed),
               **asdict(c), 'hidden_dim': model.hidden_dim, 'validation_loss': best,
               **{key: data.info[key] for key in ('n_test_total', 'n_test_valid', 'n_test_missing')}, **metrics}
        frame = pd.DataFrame([row])
        aligned = test['full_alignment'].copy()
        aligned['fnn_spline_prediction_denorm'] = np.nan
        aligned.loc[aligned.valid_for_evaluation, 'fnn_spline_prediction_denorm'] = prediction.ravel()
        aligned.to_csv(out / 'test_load_curves_fnn_spline.csv', index=False)
        aligned.to_csv(out / 'test_alignment_fnn_spline.csv', index=False)
        aligned.loc[~aligned.valid_for_evaluation].to_csv(out / 'test_missing_load_lags_fnn_spline.csv', index=False)
        save_forecast_csv(str(out / 'test_forecast_fnn_spline.csv'), test['forecast_time'], prediction, actual)
        info = {'protocol': PROTOCOL, 'dataset': dataset, 'method': 'fnn_spline', 'seed': int(seed),
                'config': asdict(c), **data.info, 'hidden_dim': model.hidden_dim,
                'optimizer': c.optimizer, 'validation_loss': best, 'best_epoch': ckpt['epoch'],
                'epochs_completed': len(history), 'device': str(device),
                'test_metrics': metrics, 'elapsed_seconds': time.perf_counter()-started,
                'adaptations': ['one daily load lag -> seven same-hour lags at 24..168h',
                    'fixed 60F knot -> configurable Celsius threshold',
                    'daily average load -> hourly 24-hour-ahead single point',
                    'BFGS -> PyTorch L-BFGS (not equivalent), or optional Adam',
                    'project calendar encoding, simulated day-ahead temperature and chronological splits',
                    'train-only feature StandardScaler and target MinMaxScaler; sigmoid output retained'],
                'test_targets_outside_train_range': int(((test['load_target']<0)|(test['load_target']>1)).sum())}
        (out / 'fnn_spline_baseline_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
        report(frame.to_string(index=False))
        frame.to_csv(str(metric_path)+'.tmp', index=False)
        Path(str(metric_path)+'.tmp').replace(metric_path)
    return frame


def compare_on_valid_points(run_dir, reference_csv):
    """Recompute existing baseline metrics on the exact FNN valid test subset.

    Both CSVs must have identical full target rows (including duplicate labels)
    and actuals. Never join only on timestamps: PJM labels can be duplicated.
    """
    out = Path(run_dir)
    aligned = pd.read_csv(out / 'test_load_curves_fnn_spline.csv')
    reference = pd.read_csv(reference_csv)
    if len(aligned) != len(reference) or not np.array_equal(
            pd.to_datetime(aligned.forecast_time).to_numpy(),
            pd.to_datetime(reference.forecast_time).to_numpy()):
        raise ValueError('reference must have exactly the same full ordered test timestamps')
    np.testing.assert_allclose(aligned.actual_denorm, reference.actual_denorm, rtol=1e-6, atol=1e-4)
    valid = aligned.valid_for_evaluation.to_numpy(dtype=bool)
    prediction_columns = [c for c in reference if c.endswith('_prediction_denorm')]
    if not prediction_columns:
        raise ValueError('no *_prediction_denorm columns in reference CSV')
    actual = aligned.loc[valid, 'actual_denorm'].to_numpy()[:, None]
    rows = []
    series = {'fnn_spline': aligned.loc[valid, 'fnn_spline_prediction_denorm'].to_numpy()}
    series.update({c.removesuffix('_prediction_denorm'):reference.loc[valid,c].to_numpy() for c in prediction_columns})
    for method, prediction in series.items():
        if not np.isfinite(prediction).all():
            raise ValueError(f'reference {method} has missing predictions on the FNN valid subset')
        metrics = compute_metrics(prediction[:,None], actual)
        rows.append({'split':'test_common', 'model':method, 'n_points':int(valid.sum()),
                     **{k:metrics[k] for k in ('mape','rmse','mae')}})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'metrics_fnn_spline_common.csv', index=False)
    return frame
