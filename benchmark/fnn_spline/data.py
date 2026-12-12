"""Reuse project splits, calendar and synthetic forecasts; fit local scalers on train only."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from dataset import DataModule
from temperature_inputs import resolve_temperature_input, denormalize_temperature_np, denormalize_load_np
from benchmark.fnn_spline.config import config_from_args, validate_task
from benchmark.fnn_spline.model import temperature_spline

LAG_HOURS = np.arange(24, 169, 24)


@dataclass
class FNNSplineData:
    splits: dict
    feature_scaler: StandardScaler
    target_scaler: MinMaxScaler
    training_series: np.ndarray
    audit: pd.DataFrame
    info: dict


def exact_load_lags(times, loads, target_times):
    """Exact wall-clock lags; same policy as recency_l48 for duplicate labels."""
    observed = pd.Series(np.asarray(loads).ravel(), index=pd.DatetimeIndex(times))
    observed = observed[~observed.index.duplicated(keep='last')]
    requested = pd.DatetimeIndex(target_times).values[:, None] - LAG_HOURS.astype('timedelta64[h]')
    values = observed.reindex(requested.ravel()).to_numpy().reshape(-1, 7)
    return values, requested


def prepare_fnn_spline_data(args, seed):
    validate_task(args)
    c = config_from_args(args)
    kwargs = {key: getattr(args, key) for key in ('data_dir', 'sub_data_file', 'start_date', 'end_date',
              'look_back_wins', 'step_hours', 'forecast_horizon', 'pred_len', 'calendar_encoding',
              'use_holiday', 'holiday_country')}
    kwargs.update(temperature_mode='synthetic_forecast', use_his_temp=False, hist_load_mode='daily')
    dm = DataModule(kwargs, batch_size=c.batch_size, test_start=args.test_start, test_end=args.test_end,
                    train_val_ratio=(c.train_ratio, 1-c.train_ratio),
                    calendar_encoding=args.calendar_encoding, use_his_temp=False)
    packs = [dm.data_train.pack, dm.data_val.pack, dm.data_test.pack]
    times = np.concatenate([p['datetime'] for p in packs])
    loads = denormalize_load_np(dm, np.concatenate([p['load'].numpy() for p in packs]))
    train_end = len(packs[0]['datetime'])
    if pd.Timestamp(times[train_end-1]) >= pd.Timestamp(times[train_end]):
        raise ValueError('train/validation boundary shares a duplicate timestamp; choose a nearby train_ratio')
    splits, audits = {}, []
    offset = 0
    warmup = (args.look_back_wins-1)*args.step_hours + 24
    for name, pack, rng_offset in zip(('train', 'val', 'test'), packs, (2, 3, 1)):
        seq = dm.stack_split(name)
        dates = pd.DatetimeIndex(seq['forecast_time'].ravel())
        # Generate on the SAME unfiltered target array, using the SAME shared helper
        # and RNG stream as TA. Never regenerate forecasts after filtering history.
        forecast = resolve_temperature_input(dm, seq, 'synthetic_forecast',
                   rng=np.random.default_rng(seed+rng_offset), error_variance=args.error_variance)
        temp = denormalize_temperature_np(dm, forecast).reshape(-1, 1)
        lags, requested = exact_load_lags(times, loads, dates)
        calendar = seq['cal_input'].reshape(len(dates), -1)
        raw_features = np.column_stack([lags, temp, temperature_spline(temp, c.temperature_threshold), calendar])
        actual = denormalize_load_np(dm, seq['load_target'])
        valid = np.isfinite(raw_features).all(axis=1) & np.isfinite(actual).all(axis=1)
        # Follow recency_l48: preserve the entire reference timeline separately,
        # predict/evaluate only rows with exact available lags. Never impute load.
        if not valid.any():
            raise ValueError(f'{name} has no finite causal samples')
        splits[name] = {'raw_features': raw_features[valid], 'actual': actual[valid],
                        'forecast_time': dates.values[valid, None],
                        'target_row': offset + warmup + np.flatnonzero(valid),
                        'forecast_temperature_celsius': temp[valid]}
        audits.append(pd.DataFrame({'split': name, 'forecast_time': dates,
                    'forecast_origin': dates-pd.Timedelta(hours=24), 'included': valid,
                    'exclusion_reason': np.where(valid, '', 'missing_exact_lag_or_nonfinite_data'),
                    **{f'lag_{lag}_time': requested[:, i] for i, lag in enumerate(LAG_HOURS)}}))
        if name == 'test':
            splits[name]['full_alignment'] = pd.DataFrame({
                'forecast_time': dates, 'target_row': offset + warmup + np.arange(len(dates)),
                'actual_denorm': actual.ravel(), 'valid_for_evaluation': valid,
                'forecast_temperature_celsius': temp.ravel(),
                'temperature_spline': raw_features[:, 8],
                'missing_reason': np.where(valid, '', 'missing_exact_lag_or_nonfinite_data'),
            })
        offset += len(pack['datetime'])
    feature_scaler = StandardScaler().fit(splits['train']['raw_features'])
    target_scaler = MinMaxScaler().fit(splits['train']['actual'])
    for part in splits.values():
        part['features'] = feature_scaler.transform(part['raw_features']).astype(np.float32)
        part['load_target'] = target_scaler.transform(part['actual']).astype(np.float32)
    info = {'temperature_unit': 'Celsius (project reformed data)', 'lag_hours': LAG_HOURS.tolist(),
            'feature_names': [f'load_lag_{lag}' for lag in LAG_HOURS] + ['forecast_temperature_celsius', 'temperature_spline']
                             + [f'calendar_{i}' for i in range(calendar.shape[1])],
            'calendar_encoding': args.calendar_encoding, 'holiday_country': dm.holiday_country,
            'calendar_dim': calendar.shape[1], 'input_dim': raw_features.shape[1],
            'test_policy': 'existing_TA_Selection_exact_targets (user selected)',
            'test_start_config': str(args.test_start), 'test_end_config': str(args.test_end),
            'test_first_target': str(splits['test']['forecast_time'][0,0]),
            'test_last_target': str(splits['test']['forecast_time'][-1,0]),
            'test_timeline_exactly_matches_benchmark': True,
            'test_targets_exactly_match_benchmark': bool(splits['test']['full_alignment'].valid_for_evaluation.all()),
            'n_test_total': len(splits['test']['full_alignment']),
            'n_test_valid': len(splits['test']['actual']),
            'n_test_missing': int((~splits['test']['full_alignment'].valid_for_evaluation).sum()), 'segment_warmup_rows': warmup,
            'split_raw_rows': [len(p['datetime']) for p in packs],
            'sample_counts': {k: len(v['actual']) for k,v in splits.items()},
            'train_ratio': c.train_ratio, 'scaler_fit_end': str(splits['train']['forecast_time'][-1,0]),
            'scaler_policy': 'local StandardScaler(features), MinMaxScaler(target); train samples only; no clipping',
            'temperature_source': 'temperature_inputs.resolve_temperature_input synthetic_forecast; seed+2/+3/+1',
            'duplicate_history_policy': 'last observation at exact past timestamp (recency_l48 convention)',
            'missing_test_policy': 'recency_l48 convention: preserve full alignment; evaluate exact-lag valid points only; no imputation',
            'validation_target_outside_train_range': int(((splits['val']['load_target']<0)|(splits['val']['load_target']>1)).sum())}
    return FNNSplineData(splits, feature_scaler, target_scaler, loads[:train_end],
                         pd.concat(audits, ignore_index=True), info)
