"""Load tables, build calendar features and sequence windows, and construct chronological data splits."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset as TorchDataset, default_collate
from utils import get_active_seed, reproducible_dataloader_kwargs

FORECAST_COLS = {"init_time_beijing", "valid_time_beijing", "temp_celsius"}
CALENDAR_ENCODINGS = ("numeric", "onehot", "cyclical")
# daily: t-(lb-1)*step, ..., t-step, t
# daily_plus_recent combines daily samples with hourly samples from recent_hourly_days.
HIST_LOAD_MODES = ("daily", "daily_plus_recent")
RECENT_HOURLY_DAYS_CHOICES = (1, 3)




def needs_forecast_table(temperature_mode: str) -> bool:
    """Only forecast mode requires an external forecast table."""
    return str(temperature_mode).lower().strip() == "forecast"


def collate_forecast_batch(batch: list) -> Dict[str, Any]:
    """Collate tensors normally while preserving timestamp strings as NumPy arrays."""
    if not batch:
        return {}
    out: Dict[str, Any] = {}
    for k in batch[0].keys():
        if k == "datetime_pred":
            out[k] = np.stack([np.asarray(b[k]) for b in batch], axis=0)
        else:
            out[k] = default_collate([b[k] for b in batch])
    return out


def _time_column(df: pd.DataFrame) -> str:
    for name in ("Data_Hour", "Date_Hour", "Date"):
        if name in df.columns:
            return name
    raise ValueError(
        f"表须含时间列 'Data_Hour' / 'Date_Hour' / 'Date' 之一，当前: {list(df.columns)}"
    )


def _load_column(df: pd.DataFrame) -> str:
    if "Load" in df.columns:
        return "Load"
    if "load" in df.columns:
        return "load"
    raise ValueError(f"表须含 'Load' 或 'load'，当前: {list(df.columns)}")


def _temperature_column(df: pd.DataFrame) -> str:
    if "Temperature" in df.columns:
        return "Temperature"
    if "temp" in df.columns:
        return "temp"
    raise ValueError(f"表须含 'Temperature' 或 'temp'，当前: {list(df.columns)}")


def _parse_time_series(series: pd.Series) -> pd.Series:
    """Parse timestamps, including YYYY/MM/DD/24 as midnight of the following day."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series)
    s = series.astype(str).str.strip()
    slash_mask = s.str.match(r"^\d{4}/\d{1,2}/\d{1,2}/\d{1,2}$")
    if slash_mask.any():
        out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
        if (~slash_mask).any():
            out.loc[~slash_mask] = pd.to_datetime(s.loc[~slash_mask], errors="coerce")
        parts = s.loc[slash_mask].str.split("/", expand=True).astype(int)
        ts = pd.to_datetime(
            dict(year=parts[0], month=parts[1], day=parts[2], hour=parts[3] % 24),
            errors="coerce",
        )
        ts = ts + pd.to_timedelta((parts[3] // 24).to_numpy(), unit="D")
        out.loc[slash_mask] = ts
        return out
    return pd.to_datetime(s, errors="coerce")


def _load_table(data_dir: str, sub_data_file: str) -> pd.DataFrame:
    path = (
        sub_data_file
        if os.path.isabs(sub_data_file)
        else os.path.join(data_dir, sub_data_file)
    )
    ext = os.path.splitext(path)[-1].lower()
    if ext in (".xlsx", ".xls", ".xlsm"):
        df = pd.read_excel(path)
    elif ext == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"不支持扩展名 {ext!r}，请用 .csv / .xlsx")
    tc = _time_column(df)
    df[tc] = _parse_time_series(df[tc])
    return df




def normalize_calendar_encoding(encoding: str) -> str:
    key = str(encoding).lower().strip().replace("-", "_")
    key = {"one_hot": "onehot", "sin_cos": "cyclical", "sincos": "cyclical"}.get(
        key, key
    )
    if key not in CALENDAR_ENCODINGS:
        raise ValueError(f"calendar_encoding 须为 {CALENDAR_ENCODINGS}，当前 {encoding!r}")
    return key


def encode_calendar(hour: np.ndarray, weekday: np.ndarray, encoding: str) -> np.ndarray:
    hour_i = np.asarray(hour, dtype=np.int64).reshape(-1)
    wd_i = np.asarray(weekday, dtype=np.int64).reshape(-1)
    enc = normalize_calendar_encoding(encoding)
    if enc == "numeric":
        return np.stack([hour_i, wd_i], axis=1).astype(np.float32)
    if enc == "onehot":
        return np.concatenate(
            [np.eye(24, dtype=np.float32)[hour_i], np.eye(7, dtype=np.float32)[wd_i]],
            axis=1,
        )
    two_pi = 2.0 * np.pi
    hf, wf = hour_i.astype(np.float64), wd_i.astype(np.float64)
    return np.stack(
        [
            np.sin(two_pi * hf / 24),
            np.cos(two_pi * hf / 24),
            np.sin(two_pi * wf / 7),
            np.cos(two_pi * wf / 7),
        ],
        axis=1,
    ).astype(np.float32)


def calendar_base_dim(encoding: str) -> int:
    enc = normalize_calendar_encoding(encoding)
    return {"numeric": 2, "onehot": 31, "cyclical": 4}[enc]


# CN includes adjusted working days; other countries use weekends plus statutory holidays.
# Country precedence: explicit option, filename alias, directory alias, then CN.

_HOLIDAY_COUNTRY_ALIASES = {
    "cn": "CN",
    "china": "CN",
    "prc": "CN",
    "guangzhou": "CN",
    "shenzhen": "CN",
    "dongguan": "CN",
    "foshan": "CN",
    "东莞": "CN",
    "佛山": "CN",
    "changsha": "CN",
    "hengyang": "CN",
    "yueyang": "CN",
    "长沙": "CN",
    "衡阳": "CN",
    "岳阳": "CN",
    "us": "US",
    "usa": "US",
    "united_states": "US",
    "gefcom": "US",
    "gefcom2014": "US",
    "gefcom2014-e": "US",
    "gefcom2014-e_processed": "US",
    "fr": "FR",
    "france": "FR",
    "de": "DE",
    "germany": "DE",
    "it": "IT",
    "italy": "IT",
    "es": "ES",
    "spain": "ES",
    "be": "BE",
    "belgium": "BE",
    "nl": "NL",
    "netherlands": "NL",
    "pt": "PT",
    "portugal": "PT",
    "pl": "PL",
    "poland": "PL",
    "at": "AT",
    "austria": "AT",
    "ch": "CH",
    "switzerland": "CH",
    "se": "SE",
    "sweden": "SE",
    "no": "NO",
    "norway": "NO",
    "dk": "DK",
    "denmark": "DK",
    "fi": "FI",
    "finland": "FI",
    "ie": "IE",
    "ireland": "IE",
    "gb": "GB",
    "uk": "GB",
    "united_kingdom": "GB",
    "cz": "CZ",
    "czech": "CZ",
    "czech_republic": "CZ",
    "hu": "HU",
    "hungary": "HU",
    "ro": "RO",
    "romania": "RO",
    "bg": "BG",
    "bulgaria": "BG",
    "hr": "HR",
    "croatia": "HR",
    "sk": "SK",
    "slovakia": "SK",
    "si": "SI",
    "slovenia": "SI",
    "ee": "EE",
    "estonia": "EE",
    "lv": "LV",
    "latvia": "LV",
    "lt": "LT",
    "lithuania": "LT",
    "lu": "LU",
    "luxembourg": "LU",
}

# Directory aliases apply only when the filename does not identify the country.
_HOLIDAY_DATA_DIR_ALIASES = {
    "india_data_reformed": "IN",
    "texas_reformed_data": "US",
    "iso_new_england_data_reformed": "US",
    "pjm_reformed_data": "US",
}


def _lookup_holiday_country_alias(name: str) -> Optional[str]:
    key = str(name).strip().lower().replace(" ", "_")
    for cand in (key, key.replace("-", "_"), key.replace("_", "-")):
        mapped = _HOLIDAY_COUNTRY_ALIASES.get(cand)
        if mapped is not None:
            return mapped
    return None


def normalize_holiday_country(country: Optional[str]) -> Optional[str]:
    """Normalize country codes; None, 'auto', and empty strings request inference."""
    if country is None:
        return None
    key = str(country).strip()
    if not key or key.lower() in ("auto", "infer", "from_file"):
        return None
    mapped = _lookup_holiday_country_alias(key)
    if mapped is not None:
        return mapped
    if len(key) == 2 and key.isalpha():
        return key.upper()
    raise ValueError(
        f"无法识别 holiday_country={country!r}；请传 ISO 代码（如 CN/FR/DE/IT/US）"
        f"或已登记别名，或设为 auto 按数据文件名推断"
    )


def _infer_holiday_country_from_data_dir(data_dir: Optional[str]) -> Optional[str]:
    if not data_dir:
        return None
    folder = os.path.basename(os.path.normpath(str(data_dir)))
    key = folder.strip().lower().replace(" ", "_")
    for cand in (key, key.replace("-", "_"), key.replace("_", "-")):
        mapped = _HOLIDAY_DATA_DIR_ALIASES.get(cand)
        if mapped is not None:
            return mapped
    return None


def infer_holiday_country(
    sub_data_file: Optional[str],
    data_dir: Optional[str] = None,
) -> str:
    """Infer the country from the filename, then the final data-directory name; default to CN."""
    if sub_data_file:
        stem = os.path.splitext(os.path.basename(str(sub_data_file)))[0]
        mapped = _lookup_holiday_country_alias(stem)
        if mapped is not None:
            return mapped
        try:
            return normalize_holiday_country(stem)
        except ValueError:
            pass
    from_dir = _infer_holiday_country_from_data_dir(data_dir)
    if from_dir is not None:
        return from_dir
    return "CN"


def resolve_holiday_country(
    holiday_country: Optional[str] = None,
    sub_data_file: Optional[str] = None,
    data_dir: Optional[str] = None,
) -> str:
    """Prefer an explicit country; otherwise infer it from the data source."""
    explicit = normalize_holiday_country(holiday_country)
    if explicit is not None:
        return explicit
    return infer_holiday_country(sub_data_file, data_dir)


def _build_public_holiday_calendar(country: str, years) -> Any:
    """Build non-Chinese statutory holidays without adding ordinary weekends."""
    import holidays

    years = sorted({int(y) for y in years})
    return holidays.country_holidays(country, years=years)


def is_rest_day(d, holiday_country: str = "CN", holiday_calendar: Any = None) -> bool:
    """CN uses chinese_calendar, including weekends and adjusted working days.
    Other countries use weekends plus their statutory holidays."""
    date = pd.Timestamp(d).date()
    country = resolve_holiday_country(holiday_country)
    if country == "CN":
        from chinese_calendar import is_holiday

        return bool(is_holiday(date))
    if date.weekday() >= 5:
        return True
    if holiday_calendar is None:
        holiday_calendar = _build_public_holiday_calendar(country, [date.year])
    return date in holiday_calendar


def build_is_holiday(datetimes: pd.Series, holiday_country: str = "CN") -> np.ndarray:
    """Cache by unique date and return aligned float32 rest-day indicators."""
    dt = pd.to_datetime(datetimes)
    dates = dt.dt.normalize()
    uniq = pd.Index(dates.unique())
    country = resolve_holiday_country(holiday_country)
    holiday_calendar = None
    if country != "CN" and len(uniq) > 0:
        years = pd.DatetimeIndex(uniq).year.unique().tolist()
        holiday_calendar = _build_public_holiday_calendar(country, years)
    mapping = {
        ts: float(
            is_rest_day(ts, holiday_country=country, holiday_calendar=holiday_calendar)
        )
        for ts in uniq
    }
    return dates.map(mapping).to_numpy(dtype=np.float32)


def holiday_feature_series(
    datetimes: pd.Series,
    *,
    use_holiday: bool = True,
    holiday_country: Optional[str] = None,
    sub_data_file: Optional[str] = None,
    data_dir: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    country = resolve_holiday_country(holiday_country, sub_data_file, data_dir)
    if not use_holiday:
        return np.zeros(len(datetimes), dtype=np.float32), country
    return build_is_holiday(datetimes, holiday_country=country), country


def append_holiday_feature(cal: np.ndarray, is_holiday: np.ndarray) -> np.ndarray:
    hol = np.asarray(is_holiday, dtype=np.float32).reshape(-1, 1)
    return np.concatenate([cal, hol], axis=1).astype(np.float32)




def normalize_hist_load_mode(mode: str) -> str:
    key = str(mode).lower().strip().replace("-", "_")
    aliases = {
        "day": "daily",
        "same_hour": "daily",
        "daily_only": "daily",
        "plus_recent": "daily_plus_recent",
        "recent": "daily_plus_recent",
        "daily_plus_hourly": "daily_plus_recent",
    }
    key = aliases.get(key, key)
    if key not in HIST_LOAD_MODES:
        raise ValueError(f"hist_load_mode 须为 {HIST_LOAD_MODES}，当前 {mode!r}")
    return key


def normalize_recent_hourly_days(days: int) -> int:
    d = int(days)
    if d not in RECENT_HOURLY_DAYS_CHOICES:
        raise ValueError(
            f"recent_hourly_days 须为 {RECENT_HOURLY_DAYS_CHOICES}，当前 {days!r}"
        )
    return d


def _min_anchor(look_back_wins: int, step_hours: int = 24) -> int:
    return step_hours * (look_back_wins - 1)


def _hist_offsets(
    look_back_wins: int,
    step_hours: int = 24,
    hist_load_mode: str = "daily",
    recent_hourly_days: int = 1,
) -> np.ndarray:
    """History offsets relative to the forecast origin, shared by load and past temperature."""
    mode = normalize_hist_load_mode(hist_load_mode)
    if mode == "daily":
        # Preserve reverse daily sampling order: t, t-step, ..., t-(lb-1)*step.
        return step_hours * np.arange(look_back_wins, dtype=np.int64)

    # Daily offsets end at recent_days; remaining recent history is sampled hourly.
    rd = normalize_recent_hourly_days(recent_hourly_days)
    if rd >= look_back_wins:
        raise ValueError(
            f"recent_hourly_days={rd} 须 < look_back_wins={look_back_wins}，否则无日采样锚点可保留"
        )
    daily = step_hours * np.arange(look_back_wins - 1, rd - 1, -1, dtype=np.int64)
    recent = np.arange(rd * step_hours - 1, -1, -1, dtype=np.int64)
    return np.concatenate([daily, recent])


def _hist_len(
    look_back_wins: int,
    step_hours: int = 24,
    hist_load_mode: str = "daily",
    recent_hourly_days: int = 1,
) -> int:
    return int(
        len(
            _hist_offsets(
                look_back_wins,
                step_hours,
                hist_load_mode,
                recent_hourly_days=recent_hourly_days,
            )
        )
    )


def _num_samples(
    seg_len: int,
    look_back_wins: int,
    forecast_horizon: int,
    pred_len: int,
    step_hours: int = 24,
) -> int:
    return max(
        0,
        seg_len
        - _min_anchor(look_back_wins, step_hours)
        - forecast_horizon
        - pred_len
        + 1,
    )


def _scaler_transform_1d(scaler: StandardScaler, x: torch.Tensor) -> torch.Tensor:
    arr = scaler.transform(x.detach().cpu().numpy().reshape(-1, 1)).astype(np.float32)
    return torch.from_numpy(arr.squeeze(-1))




def _init_before_forecast(
    sorted_inits: pd.DatetimeIndex, t: pd.Timestamp
) -> pd.Timestamp:
    pos = int(sorted_inits.searchsorted(t, side="left")) - 1
    if pos < 0:
        raise ValueError(f"没有 init_time_beijing < {t}")
    return pd.Timestamp(sorted_inits[pos])


def _load_forecast_table(
    temp_file: str,
) -> Tuple[Dict[Tuple[int, int], float], pd.DatetimeIndex]:
    tf = pd.read_csv(temp_file)
    tf["init_time_beijing"] = pd.to_datetime(tf["init_time_beijing"], errors="coerce")
    tf["valid_time_beijing"] = pd.to_datetime(tf["valid_time_beijing"], errors="coerce")
    tf = (
        tf.dropna(subset=list(FORECAST_COLS))
        .sort_values(["init_time_beijing", "valid_time_beijing"])
        .drop_duplicates(["init_time_beijing", "valid_time_beijing"], keep="last")
    )
    series = tf.set_index(["init_time_beijing", "valid_time_beijing"])["temp_celsius"]
    idx = series.index
    i0 = pd.DatetimeIndex(idx.get_level_values(0)).asi8.astype(np.int64)
    i1 = pd.DatetimeIndex(idx.get_level_values(1)).asi8.astype(np.int64)
    lookup = {
        (int(i0[k]), int(i1[k])): float(series.iloc[k]) for k in range(len(series))
    }
    inits = pd.DatetimeIndex(idx.get_level_values(0).unique().sort_values())
    return lookup, inits


def _validate_forecast_table(temp_file: str) -> None:
    columns = pd.read_csv(temp_file, nrows=0).columns
    if not FORECAST_COLS.issubset(columns):
        raise ValueError(f"temp_file 须含列 {FORECAST_COLS}，当前 {list(columns)}")


def get_data(
    data_dir,
    sub_data_file,
    start_date,
    end_date,
    temp_file=None,
    use_holiday: bool = True,
    holiday_country: Optional[str] = None,
):
    """Load the time series; only forecast mode reads the external temp_file table."""
    start_date, end_date = pd.to_datetime(start_date), pd.to_datetime(end_date)
    df = _load_table(data_dir, sub_data_file)
    tc = _time_column(df)
    df = (
        df[df[tc].between(start_date, end_date, inclusive="both")]
        .sort_values(tc)
        .reset_index(drop=True)
    )

    if temp_file is not None:
        _validate_forecast_table(temp_file)
        forecast_lookup, forecast_inits = _load_forecast_table(temp_file)
    else:
        forecast_lookup, forecast_inits = {}, pd.DatetimeIndex([])

    load_col = _load_column(df)
    temp_col = _temperature_column(df)
    dt = pd.to_datetime(df[tc], errors="coerce")
    hour = dt.dt.hour.to_numpy(dtype=np.int64)
    weekday = dt.dt.dayofweek.to_numpy(dtype=np.int64)
    is_holiday, resolved_country = holiday_feature_series(
        dt,
        use_holiday=use_holiday,
        holiday_country=holiday_country,
        sub_data_file=sub_data_file,
        data_dir=data_dir,
    )
    return (
        df,
        {
            "datetime": dt.dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
            "hour": torch.from_numpy(hour.astype(np.float32)),
            "weekday": torch.from_numpy(weekday.astype(np.float32)),
            "is_holiday": torch.from_numpy(is_holiday.astype(np.float32)),
            "holiday_country": resolved_country,
            "load": torch.from_numpy(df[load_col].to_numpy(dtype=np.float32)),
            "real_temp": torch.from_numpy(df[temp_col].to_numpy(dtype=np.float32)),
            "wall_time_ns": np.asarray(dt, dtype="datetime64[ns]").astype(np.int64),
            "forecast_lookup": forecast_lookup,
            "forecast_inits_sorted": forecast_inits,
        },
        len(df),
    )




def _empty_samples(hist_len: int, pred_len: int, calendar_dim: int) -> Dict[str, Any]:
    """Return empty arrays with the same structure as nonempty sequence samples."""
    return {
        "load_input": torch.zeros(0, hist_len, dtype=torch.float32),
        "temp_his": torch.zeros(0, hist_len, dtype=torch.float32),
        "temp_fut": torch.zeros(0, pred_len, dtype=torch.float32),
        "temp_true": torch.zeros(0, pred_len, dtype=torch.float32),
        "cal_input": torch.zeros(0, pred_len, calendar_dim, dtype=torch.float32),
        "load_target": torch.zeros(0, pred_len, dtype=torch.float32),
        "datetime_pred": np.empty((0, pred_len), dtype=object),
    }


def _calendar_feature_matrix(
    hour: np.ndarray,
    weekday: np.ndarray,
    is_holiday: np.ndarray,
    target_indices: np.ndarray,
    pred_len: int,
    calendar_encoding: str,
    use_holiday: bool,
) -> torch.Tensor:
    """Calendar features for each target timestamp, with shape (N, pred_len, C)."""
    features = []
    for step in range(pred_len):
        calendar = encode_calendar(
            hour[target_indices + step],
            weekday[target_indices + step],
            calendar_encoding,
        )
        if use_holiday:
            calendar = append_holiday_feature(
                calendar, is_holiday[target_indices + step]
            )
        features.append(calendar)
    return torch.from_numpy(np.stack(features, axis=1).astype(np.float32))


def _forecast_temperature_matrix(
    *,
    target_indices: np.ndarray,
    pred_len: int,
    real_temp: np.ndarray,
    wall_ns: np.ndarray,
    forecast_lookup: Dict[Tuple[int, int], float],
    forecast_inits: pd.DatetimeIndex,
    temp_mu: float,
    temp_sig: float,
) -> torch.Tensor:
    """Read future temperatures from the forecast table, retaining the historical fallback to observed values."""
    temp_fut = np.empty((len(target_indices), pred_len), dtype=np.float32)
    for row, target_start in enumerate(target_indices):
        init = _init_before_forecast(
            forecast_inits, pd.Timestamp(int(wall_ns[target_start]), unit="ns")
        )
        init_ns = int(pd.Timestamp(init).value)
        for step in range(pred_len):
            target = target_start + step
            value = forecast_lookup.get((init_ns, int(wall_ns[target])))
            temp_fut[row, step] = (
                real_temp[target] if value is None else (value - temp_mu) / temp_sig
            )
    return torch.from_numpy(temp_fut.astype(np.float32))


def _build_split_pack(
    *,
    load: torch.Tensor,
    real_temp: torch.Tensor,
    hour: torch.Tensor,
    weekday: torch.Tensor,
    is_holiday: torch.Tensor,
    datetimes: np.ndarray,
    wall_ns: np.ndarray,
    forecast_lookup: Dict[Tuple[int, int], float],
    forecast_inits: pd.DatetimeIndex,
    look_back_wins: int,
    forecast_horizon: int,
    pred_len: int,
    step_hours: int,
    temp_mu: float,
    temp_sig: float,
    calendar_encoding: str,
    use_forecast_table: bool = True,
    hist_load_mode: str = "daily",
    recent_hourly_days: int = 1,
    use_holiday: bool = True,
) -> Dict[str, Any]:
    """Build raw arrays and unflattened sequence windows for one time-series segment."""
    mode = normalize_hist_load_mode(hist_load_mode)
    rd = (
        normalize_recent_hourly_days(recent_hourly_days)
        if mode == "daily_plus_recent"
        else 1
    )
    n = _num_samples(len(load), look_back_wins, forecast_horizon, pred_len, step_hours)
    min_a = _min_anchor(look_back_wins, step_hours)
    hist_len = _hist_len(look_back_wins, step_hours, mode, recent_hourly_days=rd)
    sig = temp_sig if temp_sig != 0.0 else 1.0
    cal_dim = calendar_base_dim(calendar_encoding) + (1 if use_holiday else 0)

    if n == 0:
        samples = _empty_samples(hist_len, pred_len, cal_dim)
    else:
        anchors = min_a + np.arange(n, dtype=np.int64)
        offsets = _hist_offsets(look_back_wins, step_hours, mode, recent_hourly_days=rd)
        hist_idx = anchors[:, None] - offsets[None, :]  # (n, hist_len)
        target_idx = anchors + forecast_horizon  # (n,)

        load_np = load.numpy().astype(np.float32)
        temp_np = real_temp.numpy().astype(np.float32)
        hour_np = hour.numpy().astype(np.float32)
        wd_np = weekday.numpy().astype(np.float32)
        hol_np = is_holiday.numpy().astype(np.float32)

        load_input = torch.from_numpy(load_np[hist_idx].astype(np.float32))
        temp_his = torch.from_numpy(temp_np[hist_idx].astype(np.float32))
        load_target = torch.from_numpy(
            load_np[target_idx[:, None] + np.arange(pred_len)[None, :]].astype(
                np.float32
            )
        )
        temp_true = torch.from_numpy(
            temp_np[target_idx[:, None] + np.arange(pred_len)[None, :]].astype(
                np.float32
            )
        )

        if use_forecast_table:
            temp_fut = _forecast_temperature_matrix(
                target_indices=target_idx,
                pred_len=pred_len,
                real_temp=temp_np,
                wall_ns=wall_ns,
                forecast_lookup=forecast_lookup,
                forecast_inits=forecast_inits,
                temp_mu=temp_mu,
                temp_sig=sig,
            )
        else:
            temp_fut = temp_true.clone()

        cal_input = _calendar_feature_matrix(
            hour_np, wd_np, hol_np, target_idx, pred_len, calendar_encoding, use_holiday
        )
        datetime_pred = np.stack(
            [datetimes[target_idx[i] : target_idx[i] + pred_len] for i in range(n)],
            axis=0,
        )
        samples = {
            "load_input": load_input,
            "temp_his": temp_his,
            "temp_fut": temp_fut,
            "temp_true": temp_true,
            "cal_input": cal_input,
            "load_target": load_target,
            "datetime_pred": datetime_pred,
        }

    return {
        "load": load,
        "real_temp": real_temp,
        "hour": hour,
        "weekday": weekday,
        "is_holiday": is_holiday,
        "datetime": datetimes,
        **samples,
    }


class Dataset(TorchDataset):
    """Each sample is a sequence dictionary; MLP models flatten inputs in their forward pass."""

    def __init__(
        self,
        pack: Dict[str, Any],
        look_back_wins: int,
        forecast_horizon: int = 24,
        pred_len: int = 1,
        step_hours: int = 24,
    ) -> None:
        self.pack = pack
        self.look_back_wins = look_back_wins
        self.forecast_horizon = forecast_horizon
        self.pred_len = pred_len
        self.step_hours = step_hours

    def __len__(self) -> int:
        return int(self.pack["load_target"].shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "load_input": self.pack["load_input"][idx],
            "temp_his": self.pack["temp_his"][idx],
            "temp_fut": self.pack["temp_fut"][idx],
            "temp_true": self.pack["temp_true"][idx],
            "cal_input": self.pack["cal_input"][idx],
            "load_target": self.pack["load_target"][idx],
            "datetime_pred": np.asarray(self.pack["datetime_pred"][idx], dtype=object),
        }


def _segment_range_str(dt_arr: np.ndarray, start: int, end: int) -> str:
    if end <= start:
        return "(空)"
    return f"{dt_arr[start]} ~ {dt_arr[end - 1]}"


def _split_by_ratio(
    n: int, train_ratio: float, valid_ratio: float
) -> Tuple[int, int, int]:
    t1 = int(n * train_ratio)
    t2 = t1 + int(n * valid_ratio)
    return t1, t2, n


def _split_by_test_dates(
    df: pd.DataFrame,
    test_start: str,
    test_end: str,
    train_val_ratio: Tuple[float, float],
) -> Tuple[int, int, int]:
    tc = _time_column(df)
    ts = pd.to_datetime(df[tc])
    t0 = pd.Timestamp(test_start)
    t_end = pd.Timestamp(test_end) + pd.Timedelta(days=1)
    mask = (ts >= t0) & (ts < t_end)
    if not mask.any():
        raise ValueError(f"测试区间 [{test_start}, {test_end}] 与数据无交集")
    idx = np.flatnonzero(mask.to_numpy())
    t2, n = int(idx[0]), int(idx[-1]) + 1
    if idx[-1] - idx[0] + 1 != len(idx):
        raise ValueError("测试时段在表中不连续")
    if n < len(df):
        raise ValueError("测试区间之后仍有数据，请调整 end_date 或 test_end")
    prefix = t2
    r_tr, r_va = float(train_val_ratio[0]), float(train_val_ratio[1])
    t1 = int(prefix * r_tr / (r_tr + r_va))
    t1 = max(1, min(t1, prefix - 1)) if prefix > 1 else t1
    if prefix - t1 <= 0:
        raise ValueError("验证集为空，请调整 train_val_ratio 或延长训练数据")
    return t1, t2, n


def _make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    persistent_workers: bool = False,
) -> DataLoader:
    """Preserve the existing shuffle and worker settings for each split."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_forecast_batch,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        **reproducible_dataloader_kwargs(seed),
    )


class DataModule:
    def __init__(
        self,
        dataset_kwargs: Dict[str, Any],
        batch_size: int = 16,
        train_ratio: Optional[float] = None,
        valid_ratio: Optional[float] = None,
        test_start: Optional[str] = None,
        test_end: Optional[str] = None,
        train_val_ratio: Tuple[float, float] = (9.0, 1.0),
        calendar_encoding: str = "numeric",
        use_his_temp: bool = True,
    ):
        self.dataset_kwargs = dataset_kwargs
        self.batch_size = batch_size
        self.look_back_wins = int(dataset_kwargs["look_back_wins"])  # Daily history points, including the forecast origin.
        self.forecast_horizon = int(dataset_kwargs["forecast_horizon"])
        self.pred_len = int(dataset_kwargs["pred_len"])
        self.step_hours = int(
            dataset_kwargs.get("step_hours", 24)
        )  # Daily spacing; recent history is expanded hourly.
        self.hist_load_mode = normalize_hist_load_mode(
            dataset_kwargs.get("hist_load_mode", "daily")
        )
        self.recent_hourly_days = normalize_recent_hourly_days(
            dataset_kwargs.get("recent_hourly_days", 1)
        )
        self.calendar_encoding = normalize_calendar_encoding(
            dataset_kwargs.get("calendar_encoding", calendar_encoding)
        )
        self.use_his_temp = bool(dataset_kwargs.get("use_his_temp", use_his_temp))
        self.use_holiday = bool(dataset_kwargs.get("use_holiday", True))
        self.holiday_country = resolve_holiday_country(
            dataset_kwargs.get("holiday_country"),
            dataset_kwargs.get("sub_data_file"),
            dataset_kwargs.get("data_dir"),
        )

        self.train_ratio = train_ratio
        self.valid_ratio = valid_ratio
        self.test_start = test_start
        self.test_end = test_end
        self.train_val_ratio = train_val_ratio
        self._date_split = test_start is not None and test_end is not None

        self.seed = int(get_active_seed())
        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.load_scaler = StandardScaler()
        self.temp_scaler = StandardScaler()
        self.setup()

    def setup(self) -> None:
        df, raw, n_rows, use_forecast_table = self._load_raw_data()
        min_rows = (
            _min_anchor(self.look_back_wins, self.step_hours)
            + self.forecast_horizon
            + self.pred_len
        )
        if n_rows < min_rows:
            raise ValueError(f"数据长度 {n_rows} < 最少需要 {min_rows}")
        t1, t2, n = self._resolve_split_indices(df, n_rows)
        self._validate_segment_lengths(t1, t2, n)
        temp_mu, temp_sig = self._fit_scalers(raw, t1)

        self.data_train = self._build_dataset(
            raw, 0, t1, temp_mu, temp_sig, use_forecast_table
        )
        self.data_val = self._build_dataset(
            raw, t1, t2, temp_mu, temp_sig, use_forecast_table
        )
        self.data_test = self._build_dataset(
            raw, t2, n, temp_mu, temp_sig, use_forecast_table
        )
        self._print_summary(raw["datetime"], raw, t1, t2, n)

    def _load_raw_data(self) -> Tuple[pd.DataFrame, Dict[str, Any], int, bool]:
        temperature_mode = str(
            self.dataset_kwargs.get("temperature_mode", "synthetic_forecast")
        ).lower()
        use_forecast_table = needs_forecast_table(temperature_mode)
        temp_file = self.dataset_kwargs.get("temp_file") if use_forecast_table else None
        df, raw, n_rows = get_data(
            self.dataset_kwargs["data_dir"],
            self.dataset_kwargs["sub_data_file"],
            self.dataset_kwargs["start_date"],
            self.dataset_kwargs["end_date"],
            temp_file,
            use_holiday=self.use_holiday,
            holiday_country=self.holiday_country,
        )
        self.holiday_country = str(raw.get("holiday_country", self.holiday_country))
        return df, raw, n_rows, use_forecast_table

    def _resolve_split_indices(
        self, df: pd.DataFrame, n_rows: int
    ) -> Tuple[int, int, int]:
        if self._date_split:
            return _split_by_test_dates(
                df, self.test_start, self.test_end, self.train_val_ratio
            )
        train_ratio = self.train_ratio if self.train_ratio is not None else 0.6
        valid_ratio = self.valid_ratio if self.valid_ratio is not None else 0.2
        return _split_by_ratio(n_rows, train_ratio, valid_ratio)

    def _validate_segment_lengths(self, t1: int, t2: int, n: int) -> None:
        lb, fh, pl, sh = (
            self.look_back_wins,
            self.forecast_horizon,
            self.pred_len,
            self.step_hours,
        )
        min_rows = _min_anchor(lb, sh) + fh + pl
        for name, size in [("训练", t1), ("验证", t2 - t1), ("测试", n - t2)]:
            if size < min_rows:
                raise ValueError(f"{name}段长度 {size} < 最少需要 {min_rows}")

    def _fit_scalers(self, raw: Dict[str, Any], train_end: int) -> Tuple[float, float]:
        """Fit scalers on the training segment only and return temperature scaling parameters."""
        self.load_scaler.fit(raw["load"][:train_end].numpy().reshape(-1, 1))
        self.temp_scaler.fit(raw["real_temp"][:train_end].numpy().reshape(-1, 1))
        temp_mu = float(self.temp_scaler.mean_[0])
        temp_sig = float(self.temp_scaler.scale_[0]) or 1.0
        return temp_mu, temp_sig

    def _build_dataset(
        self,
        raw: Dict[str, Any],
        start: int,
        end: int,
        temp_mu: float,
        temp_sig: float,
        use_forecast_table: bool,
    ) -> Dataset:
        pack = _build_split_pack(
            load=_scaler_transform_1d(self.load_scaler, raw["load"][start:end]),
            real_temp=_scaler_transform_1d(
                self.temp_scaler, raw["real_temp"][start:end]
            ),
            hour=raw["hour"][start:end].clone(),
            weekday=raw["weekday"][start:end].clone(),
            is_holiday=raw["is_holiday"][start:end].clone(),
            datetimes=raw["datetime"][start:end].copy(),
            wall_ns=np.asarray(raw["wall_time_ns"][start:end], dtype=np.int64),
            forecast_lookup=raw["forecast_lookup"],
            forecast_inits=raw["forecast_inits_sorted"],
            look_back_wins=self.look_back_wins,
            forecast_horizon=self.forecast_horizon,
            pred_len=self.pred_len,
            step_hours=self.step_hours,
            temp_mu=temp_mu,
            temp_sig=temp_sig,
            calendar_encoding=self.calendar_encoding,
            use_forecast_table=use_forecast_table,
            hist_load_mode=self.hist_load_mode,
            recent_hourly_days=self.recent_hourly_days,
            use_holiday=self.use_holiday,
        )
        return Dataset(
            pack,
            self.look_back_wins,
            self.forecast_horizon,
            self.pred_len,
            self.step_hours,
        )

    def _print_summary(
        self, datetimes: np.ndarray, raw: Dict[str, Any], t1: int, t2: int, n: int
    ) -> None:
        hist_len = _hist_len(
            self.look_back_wins,
            self.step_hours,
            self.hist_load_mode,
            recent_hourly_days=self.recent_hourly_days,
        )
        cal_dim = calendar_base_dim(self.calendar_encoding) + (
            1 if self.use_holiday else 0
        )
        holiday_ratio = float(raw["is_holiday"].mean()) if self.use_holiday else 0.0
        print(
            f"Dataset ready: train {len(self.data_train)} / val {len(self.data_val)} / test {len(self.data_test)} windows\n"
            f"  hist_load_mode={self.hist_load_mode}, recent_hourly_days={self.recent_hourly_days}, hist_len={hist_len} (lb={self.look_back_wins}, step={self.step_hours})\n"
            f"  calendar_encoding={self.calendar_encoding}, use_holiday={self.use_holiday}, "
            f"holiday_country={self.holiday_country}, cal_dim={cal_dim}, "
            f"holiday_hour_ratio={holiday_ratio:.4f}\n"
            f"  train: {_segment_range_str(datetimes, 0, t1)} ({t1}h)\n"
            f"  val:   {_segment_range_str(datetimes, t1, t2)} ({t2 - t1}h)\n"
            f"  test:  {_segment_range_str(datetimes, t2, n)} ({n - t2}h)"
        )

    def denormalize_load(self, tensor: torch.Tensor) -> torch.Tensor:
        arr = self.load_scaler.inverse_transform(
            tensor.detach().cpu().numpy().reshape(-1, 1)
        ).astype(np.float32)
        out = torch.from_numpy(arr.reshape(tensor.shape))
        return out.to(device=tensor.device, dtype=tensor.dtype)

    def _dataset(self, split: str) -> Dataset:
        key = split.lower().strip()
        mapping = {
            "train": self.data_train,
            "val": self.data_val,
            "test": self.data_test,
        }
        return mapping[key]

    def stack_split(self, split: str) -> Dict[str, np.ndarray]:
        """Collate all sequence samples in a split into a NumPy dictionary."""
        ds = self._dataset(split)
        batch = collate_forecast_batch([ds[i] for i in range(len(ds))])
        out: Dict[str, np.ndarray] = {}
        for k, v in batch.items():
            if k == "datetime_pred":
                out["forecast_time"] = np.asarray(v, dtype=object)
            else:
                out[k] = v.detach().cpu().numpy().astype(np.float32)
        return out

    def get_train_loader(self) -> DataLoader:
        return _make_loader(
            self.data_train,
            batch_size=self.batch_size,
            shuffle=True,
            seed=self.seed,
            num_workers=2,
            persistent_workers=True,
        )

    def get_val_loader(self) -> DataLoader:
        return _make_loader(
            self.data_val,
            batch_size=self.batch_size,
            shuffle=False,
            seed=self.seed + 1,
            num_workers=2,
            persistent_workers=True,
        )

    def get_test_loader(self) -> DataLoader:
        return _make_loader(
            self.data_test,
            batch_size=self.batch_size,
            shuffle=False,
            seed=self.seed + 2,
            num_workers=0,
        )
