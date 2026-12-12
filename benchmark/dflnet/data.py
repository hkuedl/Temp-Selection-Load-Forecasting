"""Exact wall-clock causal windows and independent pre-test chronological split."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from dataset import (_load_table, _time_column, _load_column, _temperature_column,
                     _split_by_test_dates, _min_anchor)
from benchmark.dflnet.config import config_from_args


@dataclass
class DflNetTData:
    splits: dict
    load_scaler: StandardScaler
    temp_scaler: StandardScaler
    training_series: np.ndarray
    audit: pd.DataFrame
    info: dict


def build_history(history, target_times, input_length=168, forecast_horizon=24):
    """Return unscaled [N,L,2], exclusion reasons, requested hourly timestamps.

    Only timestamp reindexing, never positional shifting across missing hours.
    No fill/interpolation, no access to future values, and no scaler refitting.
    """
    if not history.index.is_unique or history.empty:
        raise ValueError('history must have nonempty unique timestamps')
    times = pd.DatetimeIndex(target_times)
    origins = times - pd.Timedelta(hours=forecast_horizon)
    requested = origins.values[:, None] - np.arange(input_length - 1, -1, -1).astype('timedelta64[h]')
    positions = history.index.get_indexer(requested.ravel()).reshape(-1, input_length)
    windows = history[['load', 'temperature']].to_numpy(dtype=float)[np.maximum(positions, 0)].copy()
    windows[positions < 0] = np.nan
    reasons = np.full(len(times), '', dtype=object)
    reasons[~np.isfinite(windows[:, :, 1]).all(axis=1)] = 'missing_temperature_history'
    reasons[~np.isfinite(windows[:, :, 0]).all(axis=1)] = 'missing_load_history'
    reasons[requested[:, 0] < history.index.min().to_datetime64()] = 'insufficient_history'
    return windows, reasons, requested


def last_full_calendar_year(times):
    """Full year coverage by endpoints; internal gaps are audited per window."""
    times = pd.DatetimeIndex(times)
    for year in range(times.max().year, times.min().year - 1, -1):
        start = pd.Timestamp(year=year, month=1, day=1)
        end = pd.Timestamp(year=year + 1, month=1, day=1) - pd.Timedelta(hours=1)
        if times.min() <= start and times.max() >= end:
            return start, end
    raise ValueError('no complete calendar-year coverage')


def prepare_dflnet_data(args, *, scalers=None, validation_origin_guard=True):
    config = config_from_args(args)
    table = _load_table(args.data_dir, args.sub_data_file)
    tc = _time_column(table)
    if table[tc].isna().any():
        raise ValueError('source contains unparseable timestamps; correct them explicitly')
    # Match get_data inclusive timestamp filtering, including its midnight end.
    end = pd.Timestamp(args.end_date)
    if config.test_policy == 'calendar' and end == end.normalize():
        end += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    table = table[table[tc].between(pd.Timestamp(args.start_date), end)]
    table = table.sort_values(tc).reset_index(drop=True)
    if table.empty:
        raise ValueError('DflNet-T data interval is empty')
    if config.test_policy == 'calendar':
        test_start, last_hour = last_full_calendar_year(table[tc])
        table = table[table[tc] <= last_hour].reset_index(drop=True)
        test_end = last_hour.normalize()
    else:
        test_start, test_end = pd.Timestamp(args.test_start), pd.Timestamp(args.test_end)
    t1, t2, n = _split_by_test_dates(table, str(test_start), str(test_end),
                                    (config.train_ratio, 1 - config.train_ratio))
    times = pd.DatetimeIndex(table[tc])
    # Never split identical target timestamps between training and validation.
    requested_t1 = t1
    while t1 > 0 and times[t1 - 1] == times[t1]:
        t1 -= 1
    if t1 == 0:
        raise ValueError('no training segment before timestamp-safe boundary')
    load = table[_load_column(table)].to_numpy(dtype=float)
    temp = table[_temperature_column(table)].to_numpy(dtype=float)

    def fit_scaler(values):
        finite = values[:t1][np.isfinite(values[:t1])]
        return StandardScaler().fit(finite[:, None])

    ls, ts = scalers if scalers is not None else (fit_scaler(load), fit_scaler(temp))
    history = pd.DataFrame({'load': load, 'temperature': temp}, index=times)
    # Same-time repeated observations only; no future timestamp is combined.
    history = history.groupby(level=0, sort=True).mean()
    project_offset = _min_anchor(args.look_back_wins, args.step_hours) + config.forecast_horizon
    splits, audits, counts = {}, [], {}
    for name, start, stop in [('train', 0, t1), ('val', t1, t2), ('test', t2, n)]:
        # Test targets match the existing segment-local warmup in project mode.
        # v2 validation origins must also be no earlier than model/scaler fit end.
        offset = project_offset if name == 'test' and config.test_policy == 'project' else 0
        rows = np.arange(start, stop)
        x, reasons, requested = build_history(history, times[rows], config.input_length, config.forecast_horizon)
        reasons[~np.isfinite(load[rows])] = 'nonfinite_target'
        reasons[:offset] = 'project_test_warmup'
        if name == 'val' and validation_origin_guard:
            origins = times[rows] - pd.Timedelta(hours=config.forecast_horizon)
            reasons[(reasons == '') & (origins < times[t1-1])] = 'origin_before_training_end'
        keep = reasons == ''
        if not keep.any():
            raise ValueError(f'DflNet-T {name}: no valid causal samples')
        x = x[keep]
        x[:, :, 0] = (x[:, :, 0] - ls.mean_[0]) / ls.scale_[0]
        x[:, :, 1] = (x[:, :, 1] - ts.mean_[0]) / ts.scale_[0]
        splits[name] = {
            'history': x.astype(np.float32),
            'load_target': ls.transform(load[rows[keep], None]).astype(np.float32),
            'forecast_time': times[rows[keep]].to_numpy()[:, None],
            'target_row': rows[keep],
        }
        audits.append(pd.DataFrame({
            'split': name, 'target_row': rows, 'forecast_time': times[rows],
            'forecast_origin': times[rows] - pd.Timedelta(hours=config.forecast_horizon),
            'history_start': requested[:, 0], 'history_end': requested[:, -1],
            'included': keep, 'exclusion_reason': reasons,
        }))
        counts[name] = {'candidate_targets': len(rows), 'valid_targets': int(keep.sum()),
                        'excluded_targets': int((~keep).sum()),
                        'exclusion_reasons': pd.Series(reasons[~keep]).value_counts().to_dict(),
                        'first_target': str(times[rows[keep][0]]), 'last_target': str(times[rows[keep][-1]])}
    info = {
        'split_row_boundaries': [t1, t2, n], 'requested_train_boundary': requested_t1,
        'sample_counts': counts, 'train_ratio': config.train_ratio,
        'test_policy': config.test_policy, 'test_interval_start': str(test_start),
        'test_interval_end': str(test_end), 'project_test_warmup_rows': project_offset if config.test_policy == 'project' else 0,
        'test_targets_exactly_match_benchmark': config.test_policy == 'project' and counts['test']['valid_targets'] == n-t2-project_offset,
        'duplicate_source_timestamps': int(times.duplicated().sum()),
        'duplicate_history_policy': 'mean at identical past timestamp; preserve original target rows',
        'missing_history_policy': 'exclude with audit, no interpolation or backfill',
        'input_scaler_fit': 'finite raw observations strictly in training segment; frozen at evaluation',
        'scaler_fit_end': str(times[t1-1]),
        'validation_origin_guard': validation_origin_guard,
        'load_scaler_mean': float(ls.mean_[0]), 'load_scaler_scale': float(ls.scale_[0]),
        'temperature_scaler_mean': float(ts.mean_[0]), 'temperature_scaler_scale': float(ts.scale_[0]),
        'input_length': config.input_length, 'forecast_horizon': config.forecast_horizon,
        'temperature_mode': 'historical_observed_only',
    }
    return DflNetTData(splits, ls, ts, load[:t1], pd.concat(audits, ignore_index=True), info)
