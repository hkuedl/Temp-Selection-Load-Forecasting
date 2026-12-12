"""Exact hourly TFT windows, local 80/20 split, shared target forecasts."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from dataset import DataModule, get_data, _split_by_test_dates, _min_anchor, build_is_holiday
from temperature_inputs import resolve_temperature_input, denormalize_temperature_np
from benchmark.tft.config import validate_task, output_identity


@dataclass
class TFTDirect24Data:
    splits: dict
    load_scaler: StandardScaler
    temp_scaler: StandardScaler
    training_series: np.ndarray
    audit: pd.DataFrame
    info: dict


def source_digest(args):
    path = Path(args.sub_data_file)
    if not path.is_absolute():
        path = Path(args.data_dir) / path
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_forecasts(args, seed, raw, cache_dir=None):
    """Replay TA's original split/RNG streams BEFORE applying TFT's 80/20 split.

    Reference scalers use the original training prefix (contained in TFT train
    for the project's 50/50 setting); used solely to reproduce float32 Celsius
    round-trips. They never normalize TFT model inputs.
    """
    identity = {'seed': int(seed), 'source': source_digest(args), **output_identity(args)}
    cache = Path(cache_dir) / 'temperature_forecast_tft.npz' if cache_dir else None
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if json.loads(str(saved['identity'])) == identity:
                return saved['forecast'].copy(), saved['test_rows'].copy(), json.loads(str(saved['provenance']))
    if args.tv_r_train / (args.tv_r_train + args.tv_r_val) > .8:
        raise ValueError('TA reference scaler fit must be contained in TFT training prefix')
    kwargs = {k: getattr(args, k) for k in ('data_dir', 'sub_data_file', 'start_date', 'end_date',
              'look_back_wins', 'step_hours', 'forecast_horizon', 'pred_len', 'use_holiday', 'holiday_country')}
    kwargs.update(temperature_mode='synthetic_forecast', use_his_temp=False, calendar_encoding='numeric')
    dm = DataModule(kwargs, batch_size=64, test_start=args.test_start, test_end=args.test_end,
                    train_val_ratio=(args.tv_r_train, args.tv_r_val), calendar_encoding='numeric', use_his_temp=False)
    # A separate stream is needed only for rows omitted by the reference segment
    # warmup. Existing TA/Selection target rows always overwrite these values.
    true = raw['real_temp'].numpy().reshape(-1, 1)
    normalized = dm.temp_scaler.transform(true).astype(np.float32)
    forecast = denormalize_temperature_np(dm, resolve_temperature_input(
        dm, {'temp_true': normalized}, 'synthetic_forecast', rng=np.random.default_rng(seed+4), error_variance=1.)).ravel()
    offset, test_rows = 0, None
    warmup = _min_anchor(args.look_back_wins, args.step_hours) + 24
    for name, rng_offset in (('train', 2), ('val', 3), ('test', 1)):
        seq = dm.stack_split(name)
        values = denormalize_temperature_np(dm, resolve_temperature_input(
            dm, seq, 'synthetic_forecast', rng=np.random.default_rng(seed+rng_offset), error_variance=1.)).ravel()
        rows = offset + warmup + np.arange(len(values))
        forecast[rows] = values
        if name == 'test':
            test_rows = rows
        offset += len(dm._dataset(name).pack['datetime'])
    provenance = {'source': 'shared resolve_temperature_input; original TA split before TFT resplit',
                  'rng_offsets': {'reference_train': 2, 'reference_val': 3, 'test': 1, 'new_warmup_rows': 4},
                  'reused_export': None}
    # Optional existing pointwise exports already contain the exact input used.
    # Only accept matching timeline AND forecast values; unrelated/stale protocols
    # must never silently replace the reference stream. Compact curves omit T.
    root = Path(args.save_dir) / 'classifier'
    group, stem = Path(args.data_dir).name, Path(args.sub_data_file).stem
    prefix = f'*/{group}/{stem}/hisTemp_RFalse_UFalse/-modelTemp_synthetic_forecast-discTemp_synthetic_forecast-errorVar_1.0/**/-seed{seed}'
    exports = sorted(root.glob(prefix + '/disc_points_*.csv'))
    exports += sorted(root.glob(prefix + '/rulecosi_*/rulecosi_test_points.csv'))
    for path in exports:
        header = pd.read_csv(path, nrows=0).columns
        time_col = next((k for k in ('forecast_time', 'time') if k in header), None)
        if time_col is None or 'temp_hat_celsius' not in header:
            continue
        saved = pd.read_csv(path, usecols=[time_col, 'temp_hat_celsius'])
        if (len(saved) == len(test_rows)
                and np.array_equal(pd.to_datetime(saved[time_col]).to_numpy(), pd.to_datetime(raw['datetime'][test_rows]).to_numpy())
                and np.allclose(saved.temp_hat_celsius, forecast[test_rows], rtol=0, atol=1e-5)):
            forecast[test_rows] = saved.temp_hat_celsius.to_numpy(dtype=np.float32)
            provenance['reused_export'] = str(path)
            break
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, forecast=forecast, test_rows=test_rows,
                            identity=json.dumps(identity, sort_keys=True), provenance=json.dumps(provenance))
    return forecast, test_rows, provenance


def exact_history(times, loads, targets):
    observed = pd.Series(loads, index=pd.DatetimeIndex(times))
    observed = observed[~observed.index.duplicated(keep='last')].sort_index()
    requested = pd.DatetimeIndex(targets).values[:, None] - np.arange(191, 23, -1).astype('timedelta64[h]')
    values = observed.reindex(requested.ravel()).to_numpy().reshape(-1, 168)
    missing = ~np.isfinite(values)
    return values, requested, missing


def prepare_tft_data(args, seed, cache_dir=None, scalers=None):
    validate_task(args)
    table, raw, _ = get_data(args.data_dir, args.sub_data_file, args.start_date, args.end_date,
                             use_holiday=True, holiday_country=args.holiday_country)
    times = pd.DatetimeIndex(raw['datetime'])
    loads = raw['load'].numpy()
    t1, t2, n = _split_by_test_dates(table, args.test_start, args.test_end, (.8, .2))
    if times[t1-1] >= times[t1]:
        raise ValueError('80/20 boundary shares a duplicate timestamp')
    forecast, reference_test_rows, provenance = reference_forecasts(args, seed, raw, cache_dir)
    policy = getattr(args, 'tft_missing_history', 'exclude')
    candidates = np.arange(n)
    x, requested, missing = exact_history(times, loads, times)
    valid = np.isfinite(x).all(1) & np.isfinite(loads) & np.isfinite(forecast)
    valid &= requested[:, 0] >= times.min().to_datetime64()
    # Keep preprocessing/model-fit observations available at validation origin.
    # The raw chronological split remains exactly floor(0.8 * pretest rows).
    val_guard = (times - pd.Timedelta(hours=24)) >= times[t1-1]
    rows_by_split = {'train': candidates[:t1], 'val': candidates[t1:t2],
                     'test': reference_test_rows}
    if policy != 'exclude' and not valid[reference_test_rows].all():
        bad = times[reference_test_rows[~valid[reference_test_rows]]]
        raise ValueError(f'TFT cannot preserve all test points: {len(bad)} lack finite 168h history; '
                         f'first={bad[0]}. Select exclude for the existing recency_l48/FNN missing-history policy.')
    train_rows = rows_by_split['train'][valid[rows_by_split['train']]]
    if not len(train_rows):
        raise ValueError('no valid training windows')
    if scalers is None:
        ls = StandardScaler().fit(loads[:t1][np.isfinite(loads[:t1]), None])
        ts = StandardScaler().fit(forecast[train_rows, None])
    else:
        ls, ts = scalers
    # Calendar is computed from timestamps, including missing hours, never from
    # future load/temperature. The project's exact holiday semantics are reused.
    hourly = pd.date_range(times.min(), times.max(), freq='h')
    calendar = pd.DataFrame({'hour': hourly.hour, 'weekday': hourly.dayofweek,
                             'holiday': build_is_holiday(pd.Series(hourly), raw['holiday_country'])}, index=hourly)
    splits, audits = {}, []
    for name, rows in rows_by_split.items():
        keep = valid[rows]
        reasons = np.where(keep, '', 'missing_history_or_nonfinite_target').astype(object)
        if name == 'val':
            reasons[~val_guard[rows]] = 'origin_before_training_fit_end'
            keep = keep & val_guard[rows]
        audits.append(pd.DataFrame({'split': name, 'target_row': rows, 'forecast_time': times[rows],
            'forecast_origin': times[rows]-pd.Timedelta(hours=24), 'encoder_start': requested[rows, 0],
            'encoder_end': requested[rows, -1], 'decoder_end': times[rows], 'included': keep,
            'missing_history_hours': missing[rows].sum(1),
            'exclusion_reason': reasons}))
        rows = rows[keep]
        if not len(rows):
            raise ValueError(f'empty {name} split')
        enc_cal = calendar.reindex(requested[rows].ravel()).to_numpy().reshape(-1, 168, 3)
        dec_times = times[rows].values[:, None] - np.arange(23, -1, -1).astype('timedelta64[h]')
        dec_cal = calendar.reindex(dec_times.ravel()).to_numpy().reshape(-1, 24, 3)
        encoder = np.concatenate([((x[rows]-ls.mean_[0])/ls.scale_[0])[..., None], enc_cal], axis=-1).astype(np.float32)
        decoder = np.zeros((len(rows), 24, 4), dtype=np.float32)
        decoder[:, :, :3] = dec_cal
        decoder[:, -1, 3] = ts.transform(forecast[rows, None]).ravel()
        mask = np.zeros((len(rows), 24), dtype=bool)
        mask[:, -1] = True
        splits[name] = {'encoder': encoder, 'decoder': decoder, 'temperature_mask': mask,
                        'load_target': ls.transform(loads[rows, None]).astype(np.float32),
                        'actual': loads[rows, None], 'forecast_time': times[rows].values[:, None],
                        'target_row': rows, 'forecast_temperature_celsius': forecast[rows]}
    info = {'protocol_description': 'TFT adapted for direct 24-hour-ahead point forecasting with target-time temperature only',
            'split_row_boundaries': [t1, t2, n], 'train_ratio': .8,
            'validation_origin_guard_excluded': int((~val_guard[t1:t2]).sum()),
            'scaler_fit_end': str(times[t1-1]), 'scaler_fit': 'load: raw training prefix; temperature: training target forecasts',
            'test_start_config': args.test_start, 'test_end_config': args.test_end,
            'test_first_target': str(times[reference_test_rows[0]]), 'test_last_target': str(times[reference_test_rows[-1]]),
            'test_targets_exactly_match_benchmark': bool(np.array_equal(splits['test']['target_row'], reference_test_rows)),
            'n_test_reference': len(reference_test_rows), 'sample_counts': {k: len(v['actual']) for k,v in splits.items()},
            'temperature': provenance, 'missing_history_policy': policy,
            'duplicate_history_policy': 'last observation at identical past timestamp; preserve every target row',
            'holiday_country': raw['holiday_country'], 'source_sha256': source_digest(args)}
    splits['test']['full_alignment'] = pd.DataFrame({
        'time': times[reference_test_rows], 'target_row': reference_test_rows,
        'actual_denorm': loads[reference_test_rows], 'temp_hat_celsius': forecast[reference_test_rows],
        'valid_for_evaluation': valid[reference_test_rows],
        'missing_reason': np.where(valid[reference_test_rows], '', 'missing_exact_hourly_history_or_nonfinite_target')})
    info['test_timeline_exactly_matches_benchmark'] = True
    info['n_test_missing'] = int((~valid[reference_test_rows]).sum())
    return TFTDirect24Data(splits, ls, ts, loads[:t1], pd.concat(audits, ignore_index=True), info)
