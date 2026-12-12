"""Prepare Recency-L48 inputs using causal temperature forecasts and exact load lags.

Temperature history follows source row order; load lags use exact timestamps.
Test temperatures always use synthetic forecasts."""

import numpy as np
import pandas as pd

from temperature_inputs import build_synthetic_forecast_temperature


def validate_l48_horizon(forecast_horizon, pred_len):
    if forecast_horizon != 24 or pred_len != 1:
        raise ValueError('Recency-L48 requires 24-hour-ahead single-point forecasting: '
                         'forecast_horizon=24, pred_len=1')


def lookup_load_lag_48(times, loads, target_times, origin_times):
    """Look up exact 48-hour load lags; keep the last duplicate and leave missing values as NaN."""
    dates = pd.DatetimeIndex(np.asarray(times).reshape(-1))
    targets = pd.DatetimeIndex(np.asarray(target_times).reshape(-1))
    origins = pd.DatetimeIndex(np.asarray(origin_times).reshape(-1))
    values = np.asarray(loads).reshape(-1)
    if len(dates) != len(values) or len(targets) != len(origins):
        raise ValueError('Load timestamps and values, and target timestamps and origins must have matching lengths')
    if dates.hasnans or targets.hasnans or origins.hasnans:
        raise ValueError('L48 timestamps must not contain NaT')
    source_times = targets - pd.Timedelta(hours=48)
    if np.any(source_times > origins):
        raise ValueError('load_lag_48 must be observed by the forecast origin')
    observed = pd.Series(values, index=dates)
    observed = observed[~observed.index.duplicated(keep='last')]
    return observed.reindex(source_times).to_numpy(dtype=np.float64)


def recency_values(history):
    """Summarize T[t-1] through T[t-48] as two daily means and four hourly lags."""
    history = np.asarray(history)
    if history.ndim != 2 or history.shape[1] != 48:
        raise ValueError('Recency-L48 history must contain the preceding 48 hours')
    return np.column_stack([history[:, :24].mean(axis=1),
                            history[:, 24:].mean(axis=1), history[:, :4]])


def build_recency_history(observed, targets, origins, *, mode, forecast_values=None):
    """Use observations through the forecast origin and forecasts for later hours."""
    observed = np.asarray(observed).reshape(-1)
    targets, origins = np.asarray(targets), np.asarray(origins)
    if targets.ndim != 1 or origins.shape != targets.shape:
        raise ValueError('targets and origins must be matching one-dimensional arrays')
    indices = targets[:, None] - np.arange(1, 49)
    if np.any(indices < 0) or np.any(targets >= len(observed)) or np.any(origins < 0):
        raise ValueError('Recency-L48 requires 48 hours of history and valid forecast origins')
    unknown = indices > origins[:, None]
    if mode == 'true':
        return recency_values(observed[indices])
    if mode not in ('forecast', 'synthetic_forecast'):
        raise ValueError(f'Unknown temperature mode: {mode}')
    history = np.empty(indices.shape, dtype=np.float64)
    history[~unknown] = observed[indices[~unknown]]
    if unknown.any():
        forecast_values = np.asarray(forecast_values, dtype=np.float64)
        if forecast_values.shape != indices.shape or not np.isfinite(forecast_values[unknown]).all():
            raise ValueError('Unobserved hours require finite temperature forecasts')
        history[unknown] = forecast_values[unknown]
    return recency_values(history)


def _table_forecasts(dm, raw, targets, origins, offsets):
    """Read the latest forecast issued by each sample origin."""
    inits = pd.DatetimeIndex(raw['forecast_inits_sorted']).sort_values().asi8
    wall = np.asarray(raw['wall_time_ns'])
    result = np.empty((len(targets), len(offsets)), dtype=np.float64)
    mu, sig = float(dm.temp_scaler.mean_[0]), float(dm.temp_scaler.scale_[0])
    for row, (target, origin) in enumerate(zip(targets, origins)):
        pos = np.searchsorted(inits, wall[origin], side='right') - 1
        for col, offset in enumerate(offsets):
            idx = target + offset
            if idx <= origin:
                result[row, col] = (float(raw['real_temp'][idx]) - mu) / sig
                continue
            value = None if pos < 0 else raw['forecast_lookup'].get((int(inits[pos]), int(wall[idx])))
            if value is None:
                raise ValueError(
                    'Recency-L48 is missing a temperature forecast available at the origin: '
                    f'origin={pd.Timestamp(wall[origin])}, target={pd.Timestamp(wall[idx])}; '
                    'Complete the forecast table or use --model_temperature_mode synthetic_forecast'
                )
            result[row, col] = (value - mu) / sig
    return result


def prepare_recency_inputs(dm, fit_seq, fit_temperature, test_seq, test_temperature,
                           *, temperature_mode, seed, error_variance, use_load_lag_48=True):
    """Prepare fit/test inputs and preserve test-row indices when filtering missing load lags."""
    if error_variance < 0 or not np.isfinite(error_variance):
        raise ValueError('error_variance must be finite and nonnegative')
    if use_load_lag_48:
        validate_l48_horizon(dm.forecast_horizon, dm.pred_len)
    packs = [dm.data_train.pack, dm.data_val.pack, dm.data_test.pack]
    observed = np.concatenate([p['real_temp'].numpy() for p in packs])
    times = np.concatenate([p['datetime'] for p in packs])
    n_train, n_fit = len(packs[0]['datetime']), len(fit_seq['forecast_time'])
    warmup = max(48, dm.forecast_horizon)
    targets_fit = np.arange(warmup, n_fit)
    if not len(targets_fit):
        raise ValueError('The train+val segment is too short for Recency-L48 features')
    origins_fit = targets_fit - dm.forecast_horizon
    test_shape = np.asarray(test_seq['forecast_time']).shape
    first_target = dm.step_hours * (dm.look_back_wins - 1) + dm.forecast_horizon
    starts = n_fit + first_target + np.arange(test_shape[0])
    targets_test = (starts[:, None] + np.arange(test_shape[1])).ravel()
    origins_test = np.repeat(starts - dm.forecast_horizon, test_shape[1])
    if not np.array_equal(times[targets_test], np.asarray(test_seq['forecast_time']).ravel()):
        raise ValueError('Recency-L48 test rows do not align with DataModule windows')
    raw = dm._load_raw_data()[1] if temperature_mode == 'forecast' else None

    def history(targets, origins, mode, rng_seed):
        indices = targets[:, None] - np.arange(1, 49)
        if mode == 'synthetic_forecast':
            forecasts, _ = build_synthetic_forecast_temperature(
                dm, observed[indices], np.random.default_rng(rng_seed), error_variance=error_variance)
        elif mode == 'forecast':
            forecasts = _table_forecasts(dm, raw, targets, origins, -np.arange(1, 49))
        else:
            forecasts = None
        return build_recency_history(observed, targets, origins, mode=mode, forecast_values=forecasts)

    fit_recent = np.empty((len(targets_fit), 6))
    
    for mask, rng_seed in ((targets_fit < n_train, seed + 20), (targets_fit >= n_train, seed + 30)):
        if mask.any():
            fit_recent[mask] = history(targets_fit[mask], origins_fit[mask], temperature_mode, rng_seed)
    fitted_seq = {k: np.asarray(v)[warmup:] for k, v in fit_seq.items()}
    fitted_seq['recency_temperature'] = fit_recent[:, None, :]
    fitted_temp = np.asarray(fit_temperature)[warmup:]
    if temperature_mode == 'forecast':
        fitted_temp = _table_forecasts(dm, raw, targets_fit, origins_fit, [0])
    test_recent = history(targets_test, origins_test, 'synthetic_forecast', seed + 11)
    flat_test = {'forecast_time': np.asarray(test_seq['forecast_time']).reshape(-1, 1),
                 'recency_temperature': test_recent[:, None, :]}
    flat_test_temp = np.asarray(test_temperature).reshape(-1, 1)
    info = {
        'n_fit_hours_before_warmup': n_fit, 'n_warmup_hours_dropped': warmup,
        'recency_hour_lags': [1, 2, 3, 4], 'recency_day_average_lags': [1, 2],
        'recency_feature_count': 989,
        'recency_temperature_policy': 'observed_through_anchor_then_forecast',
        'fit_uses_perfect_future_temperature': temperature_mode == 'true',
        'recency_history_indexing': 'original_row_order',
        'forecast_horizon': dm.forecast_horizon,
    }
    if use_load_lag_48:
        loads = np.concatenate([p['load'].numpy() for p in packs])
        fit_dates = pd.DatetimeIndex(fitted_seq['forecast_time'].ravel())
        test_dates = pd.DatetimeIndex(flat_test['forecast_time'].ravel())
        fit_lags = lookup_load_lag_48(times, loads, fit_dates, fit_dates - pd.Timedelta(hours=24))
        test_lags = lookup_load_lag_48(times, loads, test_dates, test_dates - pd.Timedelta(hours=24))
        valid_fit = np.isfinite(fit_lags)
        if not valid_fit.any():
            raise ValueError('No valid Recency-L48 training samples: exact 48-hour load lags are missing')
        valid_test = np.isfinite(test_lags)
        if not valid_test.any():
            raise ValueError('No valid Recency-L48 test samples: exact 48-hour load lags are missing')
        
        fitted_seq = {k: v[valid_fit] for k, v in fitted_seq.items()}
        fitted_temp = fitted_temp[valid_fit]
        fitted_seq['load_lag_48'] = fit_lags[valid_fit, None]
        flat_test = {k: v[valid_test] for k, v in flat_test.items()}
        flat_test['load_lag_48'] = test_lags[valid_test, None]
        flat_test['test_row_index'] = np.flatnonzero(valid_test)
        flat_test_temp = flat_test_temp[valid_test]
        info.update({
            'recency_feature_count': 990, 'load_lag_feature': 'load_lag_48',
            'load_lag_hours': 48, 'load_lag_indexing': 'exact_timestamp',
            'load_lag_duplicate_policy': 'last_observation_in_original_order',
            'load_lag_missing_policy': 'evaluate_valid_points_save_full_alignment',
            'load_lag_scaling': 'DataModule_train_only_load_scaler',
            'forecast_origin_policy': 'target_timestamp_minus_24h',
            'n_fit_missing_load_lag_48_dropped': int((~valid_fit).sum()),
            'n_test_missing_load_lag_48': int((~valid_test).sum()),
            'n_test_points_before_load_lag_filter': len(test_dates),
            'n_test_valid_load_lag_48': int(valid_test.sum()),
        })
    return fitted_seq, fitted_temp, flat_test, flat_test_temp, info


def save_l48_alignment(dm, test_seq, l48_test_seq, out_dir):
    """Save the full test timeline and the rows excluded for missing load lags."""
    from pathlib import Path
    dates = pd.DatetimeIndex(np.asarray(test_seq['forecast_time']).ravel())
    rows = l48_test_seq['test_row_index']
    valid = np.zeros(len(dates), dtype=bool)
    valid[rows] = True
    loads = np.full(len(dates), np.nan)
    loads[rows] = dm.load_scaler.inverse_transform(l48_test_seq['load_lag_48']).ravel()
    frame = pd.DataFrame({
        'test_row_index': np.arange(len(dates)), 'time': dates,
        'forecast_origin': dates - pd.Timedelta(hours=24),
        'load_lag_48_time': dates - pd.Timedelta(hours=48),
        'load_lag_48_denorm': loads, 'valid_load_lag_48': valid,
        'missing_reason': np.where(valid, '', 'missing_or_nonfinite_exact_l48'),
    })
    out_dir = Path(out_dir)
    frame.to_csv(out_dir / 'test_alignment_recency_l48.csv', index=False)
    frame.loc[~valid].to_csv(out_dir / 'test_missing_load_lag_48.csv', index=False)


def prepare_baseline(*, args, seed, data_module, fit_seq, fit_temperature,
                     test_seq, test_temperature, out_subdir):
    """Prepare causal recency features and align every evaluated test array."""
    from benchmark.preparation import PreparedBaseline
    from temperature_inputs import denormalize_load_np
    from .model import UnrestrictedModel

    fit_seq, fit_temperature, model_test_seq, model_test_temperature, info = prepare_recency_inputs(
        data_module, fit_seq, fit_temperature, test_seq, test_temperature,
        temperature_mode=args.model_temperature_mode, seed=seed,
        error_variance=args.error_variance, use_load_lag_48=True,
    )
    save_l48_alignment(data_module, test_seq, model_test_seq, out_subdir)
    rows = model_test_seq["test_row_index"]
    test_seq = {key: np.asarray(value)[rows] for key, value in test_seq.items()}
    test_temperature = np.asarray(test_temperature)[rows]
    model = UnrestrictedModel.from_seq(fit_seq, use_his_temp=False)
    return PreparedBaseline(
        model=model,
        fit_seq=fit_seq,
        fit_temperature=fit_temperature,
        model_test_seq=model_test_seq,
        model_test_temperature=model_test_temperature,
        test_seq=test_seq,
        test_temperature=test_temperature,
        protocol="recency_l48_trainval_causal_h4d2_l48_v1",
        extra_columns={
            "test_row_index": rows,
            "load_lag_48_denorm": denormalize_load_np(
                data_module, model_test_seq["load_lag_48"]
            ).ravel(),
        },
        extra_info=info,
    )


def finalize_baseline(prepared, prediction):
    """Check the aligned predictions and return the lag/feature audit metadata."""
    if not np.isfinite(prediction).all():
        raise ValueError("recency_l48 predictions contain NaN/Inf")
    return prepared.extra_info
