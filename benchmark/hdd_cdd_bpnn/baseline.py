"""Daily HDD/CDD inputs for the Greek BPNN, fixed bases 18/24 degrees C.

The source's full target-day weather is used to construct synthetic forecasts,
including weather after a configured midnight end_date. No extra load targets
are fitted/evaluated. All hours of a date share its daily temperature forecast.
This is an adaptation from the paper's supplied daily weather forecasts to the
project's synthetic hourly weather forecasts (averaged BEFORE thresholding).
"""
import numpy as np
import pandas as pd

from dataset import _load_table, _time_column, _temperature_column
from benchmark.hdd_cdd_bpnn.model import degree_days


def validate_hdd_horizon(horizon,pred_len):
    if horizon<1 or pred_len<1 or horizon+pred_len-1>24:
        raise ValueError('HDD/CDD-BPNN requires observed 24-hour load lags: forecast_horizon + pred_len - 1 must be <= 24')


def daily_forecast_means(weather, target_days, *, mode, rng, variance, cutoff_by_day=None, raw=None):
    """Return daily forecast means and observed-hour counts.

Fill missing weather only from observations available at the forecast origin.
Average duplicate weather labels without changing load observations."""
    if not np.isfinite(variance) or variance<0:raise ValueError('error_variance must be finite and nonnegative')
    result={}
    grouped={d:g for d,g in weather.groupby(weather.datetime.dt.normalize(),sort=True)}
    inits=pd.DatetimeIndex(raw['forecast_inits_sorted']).asi8 if mode=='forecast' else None
    for day in sorted(set(pd.Timestamp(d) for d in target_days)):
        group=grouped.get(day)
        hourly = (group.groupby(group.datetime.dt.hour).temperature.mean().reindex(range(24))
                  if group is not None else pd.Series(np.nan,index=range(24)))
        values=hourly.to_numpy(dtype=float)
        observed_hours=int(np.isfinite(values).sum())
        if mode=='forecast':
            cutoff=pd.Timestamp(cutoff_by_day[day]).value
            pos=np.searchsorted(inits,cutoff,side='right')-1
            values=np.array([raw['forecast_lookup'].get((int(inits[pos]),int(pd.Timestamp(t).value)),np.nan)
                             if pos>=0 else np.nan for t in pd.date_range(day,periods=24,freq='h')])
            if not np.isfinite(values).all():
                raise ValueError(f'{day.date()} is missing full-day forecasts available at the origin; complete the forecast table or use synthetic_forecast')
        elif mode in ('true','synthetic_forecast'):
            if observed_hours<24:
                if cutoff_by_day is None or day not in cutoff_by_day:
                    raise ValueError(f'{day.date()} has missing daily temperatures; supply weather observed by the forecast origin')
                past=weather[weather.datetime<=pd.Timestamp(cutoff_by_day[day])].sort_values('datetime')
                past=past[np.isfinite(past.temperature)]
                if past.empty:raise ValueError(f'{day.date()} has missing daily temperatures and no available historical weather')
                for hour in np.flatnonzero(~np.isfinite(values)):
                    same_hour=past[past.datetime.dt.hour==hour]
                    values[hour]=float((same_hour if len(same_hour) else past).temperature.iloc[-1])
            if mode=='synthetic_forecast':
                values=values+rng.normal(0,np.sqrt(variance),24)
        else:raise ValueError(f'Unknown temperature mode: {mode}')
        result[day]=(float(values.mean()),observed_hours)
    return result


def prepare_hdd_inputs(dm,fit_seq,test_seq,*,temperature_mode,seed,error_variance):
    validate_hdd_horizon(dm.forecast_horizon,dm.pred_len)
    packs=[dm.data_train.pack,dm.data_val.pack,dm.data_test.pack]
    times=np.concatenate([p['datetime'] for p in packs])
    loads=np.concatenate([p['load'].numpy() for p in packs])
    holidays=np.concatenate([p['is_holiday'].numpy() for p in packs])
    n_fit=len(fit_seq['forecast_time']);fit_targets=np.arange(168,n_fit)
    if not len(fit_targets):raise ValueError('HDD/CDD-BPNN requires more than 168 hours of fitting data')
    fit_origins=fit_targets-dm.forecast_horizon
    shape=np.asarray(test_seq['forecast_time']).shape
    starts=n_fit+dm.step_hours*(dm.look_back_wins-1)+dm.forecast_horizon+np.arange(shape[0])
    test_targets=(starts[:,None]+np.arange(shape[1])).ravel()
    test_origins=np.repeat(starts-dm.forecast_horizon,shape[1])
    if not np.array_equal(times[test_targets],np.asarray(test_seq['forecast_time']).ravel()):
        raise ValueError('HDD/CDD test rows do not align with DataModule windows')
    all_dates=pd.DatetimeIndex(times)
    fit_days=all_dates[fit_targets].normalize();test_days=all_dates[test_targets].normalize()
    # Read-only temperature lookup from the source, without changing DataModule.
    table=_load_table(dm.dataset_kwargs['data_dir'],dm.dataset_kwargs['sub_data_file'])
    tc,temperature_col=_time_column(table),_temperature_column(table)
    weather=table[[tc,temperature_col]].rename(columns={tc:'datetime',temperature_col:'temperature'}).sort_values('datetime')
    weather=weather[weather.datetime<max(fit_days.max(),test_days.max())+pd.Timedelta(days=1)]
    raw=dm._load_raw_data()[1] if temperature_mode=='forecast' else None
    cutoff={}
    for day,origin in zip(fit_days,all_dates[fit_origins]):
        cutoff[day]=min(cutoff.get(day,origin),origin)
    test_cutoff={}
    for day,origin in zip(test_days,all_dates[test_origins]):
        test_cutoff[day]=min(test_cutoff.get(day,origin),origin)
    val_start=pd.Timestamp(packs[1]['datetime'][0]).normalize()
    fit_weather={}
    for days,offset in [(fit_days[fit_days<val_start],2),(fit_days[fit_days>=val_start],3)]:
        fit_weather.update(daily_forecast_means(weather,days,mode=temperature_mode,
                           rng=np.random.default_rng(seed+offset),variance=error_variance,cutoff_by_day=cutoff,raw=raw))
    test_weather=daily_forecast_means(weather,test_days,mode='synthetic_forecast',rng=np.random.default_rng(seed+1),variance=error_variance,cutoff_by_day=test_cutoff)
    def features(targets,origins,days,lookup):
        indices=targets[:,None]-np.array([24,168])
        if np.any(indices<0) or np.any(indices>origins[:,None]):raise ValueError('BPNN load lags are unavailable at the forecast origin')
        mean=np.array([lookup[d][0] for d in days])
        hdd,cdd=degree_days(mean)
        dates=all_dates[targets]
        rest=np.maximum((dates.weekday>=5).astype(float),holidays[targets])
        x=np.column_stack([hdd,cdd,dates.hour,dates.weekday,rest,loads[indices]])
        normalized=dm.temp_scaler.transform(mean[:,None]).astype(np.float32)
        return x,normalized,mean
    fit={k:np.asarray(v)[168:] for k,v in fit_seq.items()}
    fit['hdd_features'],fit_temp,_=features(fit_targets,fit_origins,fit_days,fit_weather)
    test={'forecast_time':np.asarray(test_seq['forecast_time']).reshape(-1,1)}
    test['hdd_features'],test_temp,test_mean=features(test_targets,test_origins,test_days,test_weather)
    test['daily_mean_temperature_celsius']=test_mean
    test['daily_temperature_hour_count']=np.full(len(test_days),24)
    test['daily_temperature_imputed_hours']=np.array([24-test_weather[d][1] for d in test_days])
    info={
        'paper_model':'HDD/CDD two-hidden-layer BPNN (Table 2)',
        'heating_base_celsius':18.,'cooling_base_celsius':24.,'lag_hours':[24,168],
        'n_warmup_hours_dropped':168,'n_fit_hours_before_warmup':n_fit,
        'degree_day_definition':'max(0,18-mean_daily_forecast_C), max(0,mean_daily_forecast_C-24)',
        'daily_forecast_policy':'one daily value shared by all hours; average hourly synthetic forecasts before thresholding',
        'temperature_error_variance_applies_to':'hourly forecasts in Celsius^2; daily mean noise variance = error_variance / 24',
        'day_partition_policy':'days before validation-start date use seed+2; other fit days seed+3; test days seed+1',
        'full_day_weather_from_source':True,'daily_weather_rows_min':min(v[1] for v in [*fit_weather.values(),*test_weather.values()]),
        'daily_weather_rows_max':max(v[1] for v in [*fit_weather.values(),*test_weather.values()]),
        'missing_weather_policy':'latest same-hour temperature observed by forecast origin; otherwise latest observed temperature',
        'fit_days_with_weather_imputation':{str(d.date()):24-v[1] for d,v in fit_weather.items() if v[1]<24 and temperature_mode!='forecast'},
        'test_days_with_weather_imputation':{str(d.date()):24-v[1] for d,v in test_weather.items() if v[1]<24},
        'weather_duplicate_policy':'average duplicate weather hours for daily mean; keep every original load row',
        'test_temperature_column':'daily mean forecast Celsius actually used by HDD/CDD',
        'forecast_horizon':dm.forecast_horizon,'load_lag_indexing':'original_hourly_row_order',
        'holiday_country':dm.holiday_country,'holiday_weekend_policy':'weekend OR configured calendar rest day',
        'training_protocol':'fixed epochs on train+val; no selection, early stopping or test feedback',
    }
    return fit,fit_temp,test,test_temp,info


def prepare_baseline(*, args, seed, data_module, fit_seq, fit_temperature,
                     test_seq, test_temperature, out_subdir):
    """Prepare daily degree-day features and the temperatures actually evaluated."""
    from benchmark.preparation import PreparedBaseline
    from .model import UnrestrictedModel

    test_shape = np.asarray(test_seq["forecast_time"]).shape
    fit_seq, fit_temperature, model_test_seq, model_test_temperature, info = prepare_hdd_inputs(
        data_module, fit_seq, test_seq, temperature_mode=args.model_temperature_mode,
        seed=seed, error_variance=args.error_variance,
    )
    test_temperature = model_test_temperature.reshape(test_shape)
    model = UnrestrictedModel.from_seq(
        fit_seq, epochs=args.hdd_bpnn_epochs, batch_size=getattr(args, "hdd_bpnn_batch_size", 1)
    )
    return PreparedBaseline(
        model=model,
        fit_seq=fit_seq,
        fit_temperature=fit_temperature,
        model_test_seq=model_test_seq,
        model_test_temperature=model_test_temperature,
        test_seq=test_seq,
        test_temperature=test_temperature,
        protocol="hdd_cdd_bpnn_trainval_daily_h18_c24_v1",
        extra_columns={
            "daily_mean_forecast_celsius": model_test_seq["daily_mean_temperature_celsius"],
            "HDD": model_test_seq["hdd_features"][:, 0],
            "CDD": model_test_seq["hdd_features"][:, 1],
            "daily_temperature_hour_count": model_test_seq["daily_temperature_hour_count"],
            "daily_temperature_imputed_hours": model_test_seq["daily_temperature_imputed_hours"],
        },
        extra_info=info,
    )


def finalize_baseline(prepared, prediction):
    """Include the fitted BPNN's training metadata in the existing audit output."""
    prepared.extra_info.update(prepared.model.fit_info_)
    return prepared.extra_info
