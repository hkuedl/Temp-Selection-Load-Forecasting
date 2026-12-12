"""Data, parsing, and validation layer for the static RuleCOSI+ Rule Matrix.

This module deliberately does not import the fitted RuleCOSI object.  Its public
CSV exports are sufficient for a faithful, portable rendering, and this avoids
depending on the Python/xgboost version used to produce an experiment.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import re
import os
import subprocess
import sys
from typing import Iterable

import numpy as np
import pandas as pd


RULESET_TAG = "rulecosi_sc_pc_v1_a0.5b0.01c0.25_selsupp_eq1_strict_complexity"
DEFAULT_ROOT = Path("results/classifier")
DEFAULT_DATA_DIR = Path("/home/user/data/hunan_data_reformed")
# Same windows as main.ipynb: start_date, end_date, test_start, test_end.
DATA_WINDOWS = {
    "hunan_data_reformed": ("2021-01-01", "2023-12-31", "2022-12-31", "2023-12-31"),
    "GuangDong_data_reformed": ("2021-05-12", "2024-05-12", "2023-05-12", "2024-05-12"),
    "PJM_reformed_data": ("2022-05-07", "2025-05-07", "2024-05-07", "2025-05-07"),
    "iso_new_England_data_reformed": ("2016-08-31", "2019-08-31", "2018-08-31", "2019-08-31"),
    "Texas_reformed_data": ("2020-12-31", "2023-12-31", "2022-12-31", "2023-12-31"),
    "India_data_reformed": ("2020-12-31", "2023-12-31", "2022-12-31", "2023-12-31"),
    "real_Europe_data_reformed": ("2016-01-30", "2019-01-30", "2018-01-30", "2019-01-30"),
}
_ATOM = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*(≤|≥|<=|>=|<|>|=|!=|≠)\s*(-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str
    threshold: float

    def accepts(self, values: np.ndarray) -> np.ndarray:
        if self.op == "<": return values < self.threshold
        if self.op == "<=": return values <= self.threshold
        if self.op == ">": return values > self.threshold
        if self.op == ">=": return values >= self.threshold
        if self.op == "=": return values == self.threshold
        if self.op == "!=": return values != self.threshold
        raise ValueError(f"Unsupported operator {self.op!r}")


@dataclass
class Rule:
    id: int
    conditions: list[Condition]
    decision: int
    confidence: float
    extraction_coverage: float
    is_default: bool


@dataclass
class RuleStats:
    rule_id: int
    validation_first_hit_count: int
    coverage_validation: float
    test_first_hit_count: int
    coverage_test: float
    confidence_validation: float
    mape_restricted: float
    mape_unrestricted: float
    forecast_gain_pp: float
    decision: int


@dataclass
class Bundle:
    root: Path
    ruleset_dir: Path
    rules: list[Rule]
    physical_rules: pd.DataFrame
    test: pd.DataFrame
    features: pd.DataFrame
    train_reference_load: np.ndarray
    stats: list[RuleStats]
    validation_checks: dict
    load_mean: float
    load_scale: float
    temp_mean: float
    temp_scale: float
    rule_feature_mean: dict[str, float]
    rule_feature_scale: dict[str, float]
    delta_reference_validation: np.ndarray
    dataset_config: "DatasetConfig"


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset settings used to create one saved RuleCOSI experiment.

    These fields mirror the data-related arguments assembled in ``main.ipynb``.
    They are read from the experiment's reproducibility record, rather than
    guessed from whichever visualisation CLI defaults happen to be active.
    """
    data_dir: Path
    sub_data_file: str
    start_date: str
    end_date: str
    test_start: str
    test_end: str
    train_val_ratio: float
    look_back_wins: int
    step_hours: int
    forecast_horizon: int
    pred_len: int
    hist_load_mode: str
    recent_hourly_days: int
    calendar_encoding: str
    use_holiday: bool
    holiday_country: str


def _as_bool(value, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


# Kept in sync with dataset.py.  The visualisation package deliberately does
# not import dataset.py because that module also imports the training stack.
_HOLIDAY_COUNTRY_ALIASES = {
    "cn": "CN", "china": "CN", "prc": "CN", "guangzhou": "CN", "shenzhen": "CN",
    "dongguan": "CN", "foshan": "CN", "changsha": "CN", "hengyang": "CN", "yueyang": "CN",
    "东莞": "CN", "佛山": "CN", "长沙": "CN", "衡阳": "CN", "岳阳": "CN",
    "us": "US", "usa": "US", "united_states": "US", "gefcom": "US", "gefcom2014": "US",
    "gefcom2014_e": "US", "gefcom2014_e_processed": "US",
    "fr": "FR", "france": "FR", "de": "DE", "germany": "DE", "it": "IT", "italy": "IT",
    "es": "ES", "spain": "ES", "be": "BE", "belgium": "BE", "nl": "NL", "netherlands": "NL",
    "pt": "PT", "portugal": "PT", "pl": "PL", "poland": "PL", "at": "AT", "austria": "AT",
    "ch": "CH", "switzerland": "CH", "se": "SE", "sweden": "SE", "no": "NO", "norway": "NO",
    "dk": "DK", "denmark": "DK", "fi": "FI", "finland": "FI", "ie": "IE", "ireland": "IE",
    "gb": "GB", "uk": "GB", "united_kingdom": "GB", "cz": "CZ", "czech": "CZ",
    "czech_republic": "CZ", "hu": "HU", "hungary": "HU", "ro": "RO", "romania": "RO",
    "bg": "BG", "bulgaria": "BG", "hr": "HR", "croatia": "HR", "sk": "SK", "slovakia": "SK",
    "si": "SI", "slovenia": "SI", "ee": "EE", "estonia": "EE", "lv": "LV", "latvia": "LV",
    "lt": "LT", "lithuania": "LT", "lu": "LU", "luxembourg": "LU", "in": "IN", "india": "IN",
}
_HOLIDAY_DATA_DIR_ALIASES = {
    "india_data_reformed": "IN", "texas_reformed_data": "US",
    "iso_new_england_data_reformed": "US", "pjm_reformed_data": "US",
}


def _normalise_holiday_country(value: str | None) -> str | None:
    if value is None or not str(value).strip() or str(value).strip().lower() in {"auto", "infer", "from_file"}:
        return None
    key = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if key in _HOLIDAY_COUNTRY_ALIASES:
        return _HOLIDAY_COUNTRY_ALIASES[key]
    if len(key) == 2 and key.isalpha():
        return key.upper()
    raise ValueError(f"Unsupported holiday_country={value!r}; use an ISO country code such as CN, FR, DE, IT, US, or IN")


def resolve_holiday_country(holiday_country: str | None, sub_data_file: str | None, data_dir: Path | None) -> str:
    """Exact country-resolution precedence used by the training dataset."""
    explicit = _normalise_holiday_country(holiday_country)
    if explicit is not None:
        return explicit
    if sub_data_file:
        stem = Path(str(sub_data_file)).stem.lower().replace(" ", "_").replace("-", "_")
        if stem in _HOLIDAY_COUNTRY_ALIASES:
            return _HOLIDAY_COUNTRY_ALIASES[stem]
        if len(stem) == 2 and stem.isalpha():
            return stem.upper()
    if data_dir:
        inferred = _HOLIDAY_DATA_DIR_ALIASES.get(Path(data_dir).name.lower().replace("-", "_"))
        if inferred is not None:
            return inferred
    return "CN"


def _read_dataset_config(ruleset_dir: Path, *, dataset_name: str, data_dir_override: Path | None = None,
                         data_file_override: str | None = None) -> DatasetConfig:
    """Load main.ipynb's persisted data arguments from this experiment."""
    hparams: dict[str, object] = {}
    reproducibility = ruleset_dir / "reproducibility.json"
    if reproducibility.exists():
        payload = json.loads(reproducibility.read_text(encoding="utf-8"))
        hparams = dict(payload.get("hparams", {}))
    saved_data_dir = hparams.get("--data_dir")
    data_dir = Path(data_dir_override if data_dir_override is not None else saved_data_dir or DEFAULT_DATA_DIR)
    sub_data_file = str(data_file_override or hparams.get("--sub_data_file") or dataset_name)
    try:
        default_start, default_end, default_test_start, default_test_end = data_window(data_dir)
    except ValueError:
        if not hparams:
            raise
        default_start = default_end = default_test_start = default_test_end = ""
    train_ratio = float(hparams.get("--tv_r_train", .5))
    val_ratio = float(hparams.get("--tv_r_val", .5))
    if train_ratio <= 0 or val_ratio <= 0:
        raise ValueError(f"Invalid saved train/validation ratios: train={train_ratio}, val={val_ratio}")
    country = resolve_holiday_country(hparams.get("--holiday_country"), sub_data_file, data_dir)
    return DatasetConfig(
        data_dir=data_dir, sub_data_file=sub_data_file,
        start_date=str(hparams.get("--start_date") or default_start),
        end_date=str(hparams.get("--end_date") or default_end),
        test_start=str(hparams.get("--test_start") or default_test_start),
        test_end=str(hparams.get("--test_end") or default_test_end),
        train_val_ratio=train_ratio / (train_ratio + val_ratio),
        look_back_wins=int(hparams.get("--look_back_wins", 7)),
        step_hours=int(hparams.get("--step_hours", 24)),
        forecast_horizon=int(hparams.get("--forecast_horizon", 24)),
        pred_len=int(hparams.get("--pred_len", 1)),
        hist_load_mode=str(hparams.get("--hist_load_mode", "daily")),
        recent_hourly_days=int(hparams.get("--recent_hourly_days", 1)),
        calendar_encoding=str(hparams.get("--calendar_encoding", "onehot")),
        use_holiday=_as_bool(hparams.get("--use_holiday"), default=True),
        holiday_country=country,
    )


def _discriminator_directory_tag(discriminator: str, sample_weight_tag: str) -> str:
    prefixes = {
        "xgboost": "n500d6lr0.1sub0.8col0.8l21t0.5",
        "random_forest": "n500d6mss2msl10mfsqrtbs1t0.5",
    }
    if discriminator not in prefixes:
        raise ValueError(f"Unsupported discriminator: {discriminator!r}")
    return prefixes[discriminator] + sample_weight_tag


def discover_ruleset(*, results_root: Path, dataset_group: str, dataset_name: str,
                     backbone: str, seed: int, history_tag: str = "hisTemp_RFalse_UFalse",
                     temperature_tag: str = "-modelTemp_synthetic_forecast-discTemp_synthetic_forecast-errorVar_1.0",
                     ruleset_tag: str = RULESET_TAG, sample_weight_tag: str = "w0",
                     discriminator: str = "xgboost") -> Path:
    """Resolve exactly one experiment; fail loudly if its directory is ambiguous."""
    disc_tag = _discriminator_directory_tag(discriminator, sample_weight_tag)
    base = results_root / discriminator / dataset_group / dataset_name / history_tag / temperature_tag
    candidates = []
    for parent in base.glob(f"R_{backbone}-U_{backbone}/{backbone}_*/{disc_tag}/-seed{seed}"):
        path = parent / ruleset_tag
        if path.is_dir(): candidates.append(path)
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one ruleset for backbone={backbone!r}, seed={seed}; found {len(candidates)} under {base}")
    return candidates[0]


def available_backbones(*, results_root: Path, dataset_group: str, dataset_name: str,
                        history_tag: str, temperature_tag: str, ruleset_tag: str,
                        sample_weight_tag: str, seed: int, discriminator: str = "xgboost") -> list[str]:
    disc_tag = _discriminator_directory_tag(discriminator, sample_weight_tag)
    base = results_root / discriminator / dataset_group / dataset_name / history_tag / temperature_tag
    found = set()
    for p in base.glob(f"R_*-U_*/*/{disc_tag}/-seed{seed}/{ruleset_tag}"):
        name = p.parents[3].name
        if name.startswith("R_") and "-U_" in name:
            found.add(name[2:name.index("-U_")])
    return sorted(found)


def parse_rules(rules_path: Path, physical_path: Path) -> tuple[list[Rule], pd.DataFrame]:
    raw = pd.read_csv(rules_path)
    physical = pd.read_csv(physical_path)
    if len(raw) != len(physical):
        raise ValueError("rules.csv and rules_physical.csv have different rule counts")
    rules: list[Rule] = []
    for pos, (r, p) in enumerate(zip(raw.to_dict("records"), physical.to_dict("records")), start=1):
        expression = str(r["A"])
        atoms = _ATOM.findall(expression.replace("≤", "<=").replace("≥", ">="))
        if expression.strip() not in ("()", "") and not atoms:
            raise ValueError(f"Cannot parse conditions in rule {pos}: {expression}")
        conditions = [Condition(f, {"≤": "<=", "≥": ">=", "≠": "!="}.get(op, op), float(v)) for f, op, v in atoms]
        # A parser must consume every comparator-bearing term; otherwise rendering it would be unsafe.
        if len(atoms) != expression.count("(") - (1 if expression.strip() == "()" else 0):
            raise ValueError(f"Unrecognised condition syntax in rule {pos}: {expression}")
        y = int(str(r["y"]).strip("[] "))
        rules.append(Rule(pos, conditions, y, float(r["conf"]), float(r["cov"]), bool(p["is_default_rule"])))
    if not rules[-1].is_default:
        raise ValueError("Final RuleCOSI rule is not a default rule; decision-list coverage cannot be guaranteed")
    return rules, physical


def _raw_table_path(data_dir: Path, data_file: str) -> Path:
    """Prefer CSV, then the Excel tables used by the Europe experiments."""
    requested = data_dir / data_file
    if requested.exists():
        return requested
    # Older exports without a manifest may supply a dataset stem instead of a filename.
    for suffix in (".csv", ".xlsx", ".xls", ".xlsm"):
        path = data_dir / f"{data_file}{suffix}"
        if path.exists(): return path
    raise FileNotFoundError(f"Raw data required for train quantiles is missing: {requested} (or a CSV/Excel file with that stem)")


def _parse_raw_time(series: pd.Series) -> pd.Series:
    """Parse clock times, including YYYY/MM/DD/HH where hour 24 means the next midnight."""
    if pd.api.types.is_datetime64_any_dtype(series): return pd.to_datetime(series)
    text = series.astype(str).str.strip()
    slash = text.str.match(r"^\d{4}/\d{1,2}/\d{1,2}/\d{1,2}$")
    if not slash.any(): return pd.to_datetime(text, errors="coerce")
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if (~slash).any(): out.loc[~slash] = pd.to_datetime(text.loc[~slash], errors="coerce")
    parts = text.loc[slash].str.split("/", expand=True).astype(int)
    parsed = pd.to_datetime(dict(year=parts[0], month=parts[1], day=parts[2], hour=parts[3] % 24), errors="coerce")
    out.loc[slash] = parsed + pd.to_timedelta((parts[3] // 24).to_numpy(), unit="D")
    return out


def data_window(data_dir: Path) -> tuple[str, str, str, str]:
    """Return start_date, end_date, test_start, test_end for a known raw-data directory."""
    key = Path(data_dir).name
    if key not in DATA_WINDOWS:
        known = ", ".join(sorted(DATA_WINDOWS))
        raise ValueError(f"No date window is configured for data directory {key!r}. Known directories: {known}")
    return DATA_WINDOWS[key]


def _raw_load_table(data_dir: Path, data_file: str) -> pd.DataFrame:
    path = _raw_table_path(data_dir, data_file)
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls", ".xlsm"} else pd.read_csv(path)
    time_col = next((c for c in ("Data_Hour", "Date_Hour", "Date") if c in df), None)
    load_col = "Load" if "Load" in df else "load" if "load" in df else None
    temp_col = "Temperature" if "Temperature" in df else "temp" if "temp" in df else None
    if not time_col or not load_col or not temp_col: raise ValueError(f"Expected time/load/temperature columns in {path}; got {list(df.columns)}")
    out = pd.DataFrame({"time": _parse_raw_time(df[time_col]), "load": pd.to_numeric(df[load_col]), "temp": pd.to_numeric(df[temp_col])})
    if out.time.isna().any(): raise ValueError("Raw time axis has NaT timestamps")
    return out.reset_index(drop=True)


def _clip_experiment_window(raw: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    """Keep the same inclusive calendar window used by dataset.get_data."""
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    # Match dataset.get_data: filter before sorting, retaining duplicate times.
    out = raw.loc[raw.time.between(start, end, inclusive="both")].sort_values("time").reset_index(drop=True)
    if out.empty: raise ValueError(f"No raw rows inside [{start_date}, {end_date}]")
    return out


def _train_prefix(raw: pd.DataFrame, test_start: str, test_end: str, train_val_ratio: float) -> int:
    """Match dataset._split_by_test_dates and return the training-row count."""
    ts = raw.time
    mask = (ts >= pd.Timestamp(test_start)) & (ts < pd.Timestamp(test_end) + pd.Timedelta(days=1))
    if not mask.any():
        raise ValueError(f"Test window [{test_start}, {test_end}] does not overlap raw series {ts.iloc[0]} .. {ts.iloc[-1]}")
    idx = np.flatnonzero(mask.to_numpy())
    test_i, n = int(idx[0]), int(idx[-1]) + 1
    if idx[-1] - idx[0] + 1 != len(idx): raise ValueError("Test period is not contiguous in the raw series")
    if n < len(raw): raise ValueError("Rows remain after test_end; adjust end_date or test_end")
    if test_i <= 1: raise ValueError(f"Test start {test_start} leaves no train/validation prefix")
    train_end = int(test_i * train_val_ratio / (train_val_ratio + (1 - train_val_ratio)))
    train_end = max(1, min(train_end, test_i - 1))
    return train_end


def _cached_rulecosi_payload(ruleset_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[list[tuple[str, str, float]]]]:
    """Read the exact second-stage standardisation saved with the existing rule list.

    Some lightweight rendering environments do not contain xgboost, even though
    joblib needs it merely to unpickle the cached model.  In that case a known
    local experiment interpreter is used in a short read-only subprocess and
    emits only the three arrays needed by the renderer.
    """
    caches = sorted(ruleset_dir.glob("_cache_rulecosi_sc_*.joblib"))
    if not caches:
        caches = sorted(ruleset_dir.glob("_cache_rulecosi_*.joblib"))
    if len(caches) != 1: raise FileNotFoundError(f"Expected one RuleCOSI cache in {ruleset_dir}; found {len(caches)}")
    cache = caches[0]
    try:
        import joblib
        pack = joblib.load(cache)
        names = list(pack["feature_names"])
        atoms = [[(names[int(c.att_index)], str(c.op.__name__), float(c.value)) for _, c in rule.A] for rule in pack["model"].simplified_ruleset_.rules]
        return np.asarray(pack["feature_mean"], float).reshape(-1), np.asarray(pack["feature_scale"], float).reshape(-1), names, atoms
    except Exception as first_error:
        candidates = [os.environ.get("RULE_VIS_PYTHON"), "/home/user/anaconda3/envs/timellm/bin/python"]
        code = "import joblib,json,sys,numpy as np; p=joblib.load(sys.argv[1]); n=list(p['feature_names']); a=[[(n[int(c.att_index)],str(c.op.__name__),float(c.value)) for _,c in r.A] for r in p['model'].simplified_ruleset_.rules]; print(json.dumps({'m':np.asarray(p['feature_mean']).reshape(-1).tolist(),'s':np.asarray(p['feature_scale']).reshape(-1).tolist(),'n':n,'a':a}))"
        for executable in candidates:
            if not executable or not Path(executable).is_file(): continue
            run = subprocess.run([executable, "-c", code, str(cache)], capture_output=True, text=True)
            if run.returncode == 0:
                payload = json.loads(run.stdout)
                return np.asarray(payload["m"], float), np.asarray(payload["s"], float), list(payload["n"]), payload["a"]
        raise RuntimeError(f"Cannot read saved RuleCOSI feature standardisation from {cache}; install its experiment dependencies or set RULE_VIS_PYTHON. Original error: {first_error}")


def _feature_frame(test: pd.DataFrame, raw: pd.DataFrame, *, config: DatasetConfig,
                   load_mean: float, load_scale: float, temp_mean: float, temp_scale: float) -> pd.DataFrame:
    """Reconstruct discriminator features in the original sliding-window row order."""
    if config.hist_load_mode != "daily":
        raise ValueError(f"RuleMatrix currently renders daily historical-load rules only; saved hist_load_mode={config.hist_load_mode!r}")
    if config.calendar_encoding != "onehot":
        raise ValueError(f"RuleMatrix currently renders one-hot calendar rules only; saved calendar_encoding={config.calendar_encoding!r}")
    if config.pred_len != 1:
        raise ValueError(f"RuleMatrix currently renders pred_len=1 rules only; saved pred_len={config.pred_len}")
    time = pd.to_datetime(test["time"])
    test_mask = raw.time.ge(pd.Timestamp(config.test_start)) & raw.time.lt(
        pd.Timestamp(config.test_end) + pd.Timedelta(days=1))
    test_rows = np.flatnonzero(test_mask.to_numpy())
    if not len(test_rows) or np.any(np.diff(test_rows) != 1):
        raise ValueError("Raw test rows must form one nonempty contiguous segment")
    warmup = config.step_hours * (config.look_back_wins - 1) + config.forecast_horizon
    target_rows = test_rows[warmup:]
    targets = raw.iloc[target_rows]
    if len(targets) != len(test) or not np.array_equal(targets.time.to_numpy(), time.to_numpy()):
        raise ValueError("Saved test timestamps disagree with the original sliding-window row order")
    if not np.allclose(targets.load.to_numpy(float), test.actual_denorm.to_numpy(float),
                       rtol=1e-6, atol=1e-3):
        raise ValueError("Saved test targets disagree with raw loads in sliding-window row order")
    f = pd.DataFrame(index=test.index)
    # In main.ipynb, daily history contains anchor, anchor-step, ... and the
    # prediction target is anchor+forecast_horizon.  Hence History[j] is the
    # target minus forecast_horizon+j*step_hours in ROWS, as in dataset.py.
    # Timestamp subtraction would lose duplicate rows or shift history at gaps.
    for j in range(config.look_back_wins):
        history_rows = target_rows - config.forecast_horizon - j * config.step_hours
        val = raw.iloc[history_rows]["load"]
        if val.isna().any(): raise ValueError(f"Missing raw historical load for HistLoad[{j}]")
        # Match dataset._scaler_transform_1d / StandardScaler.transform.  The
        # two-dimensional mean/scale arrays are intentional: NumPy rounds a
        # float32 vector minus a float64 scalar differently at split-boundary
        # values, and even one ULP can change a RuleCOSI first hit.
        normalized = val.to_numpy(dtype=np.float32, copy=True).reshape(-1, 1)
        normalized -= np.asarray([load_mean], dtype=np.float64)
        normalized /= np.asarray([load_scale], dtype=np.float64)
        f[f"load_hist_{j}"] = normalized[:, 0]
    for h in range(24): f[f"cal_hour_{h:02d}"] = (time.dt.hour.to_numpy() == h).astype(float)
    for d in range(7): f[f"cal_weekday_{d}"] = (time.dt.dayofweek.to_numpy() == d).astype(float)
    f["cal_is_holiday"] = _rest_day_feature(time, country=config.holiday_country, use_holiday=config.use_holiday)
    temp_fut = test["temp_hat_celsius"].to_numpy(dtype=np.float32, copy=True).reshape(-1, 1)
    temp_fut -= np.asarray([temp_mean], dtype=np.float64)
    temp_fut /= np.asarray([temp_scale], dtype=np.float64)
    f["temp_fut"] = temp_fut[:, 0]
    f["pred_delta_u_minus_r"] = (test["unrestricted_prediction_denorm"].to_numpy(float) - test["restricted_prediction_denorm"].to_numpy(float)) / load_scale
    return f


def _rest_day_feature(time: pd.Series, *, country: str, use_holiday: bool) -> np.ndarray:
    """Mirror dataset.py: CN uses Chinese make-up workdays; other countries use weekends plus national holidays."""
    if not use_holiday:
        return np.zeros(len(time), dtype=np.float32)
    dates = pd.to_datetime(time).dt.strftime("%Y-%m-%d").tolist()
    if country == "CN":
        try:
            from chinese_calendar import is_holiday
            return np.asarray([float(is_holiday(pd.Timestamp(d).date())) for d in dates], dtype=np.float32)
        except ImportError:
            code = "import json,sys; from chinese_calendar import is_holiday; from datetime import date; ds=json.load(sys.stdin); print(json.dumps([float(is_holiday(date.fromisoformat(d))) for d in ds]))"
    else:
        try:
            import holidays
            calendar = holidays.country_holidays(country, years=sorted({pd.Timestamp(d).year for d in dates}))
            return np.asarray([float(pd.Timestamp(d).weekday() >= 5 or pd.Timestamp(d).date() in calendar) for d in dates], dtype=np.float32)
        except ImportError:
            code = "import json,sys,holidays; from datetime import date; p=json.load(sys.stdin); c=holidays.country_holidays(p['country'], years=sorted({date.fromisoformat(d).year for d in p['dates']})); print(json.dumps([float(date.fromisoformat(d).weekday() >= 5 or date.fromisoformat(d) in c) for d in p['dates']]))"
            dates = {"country": country, "dates": dates}
    executable = os.environ.get("RULE_VIS_PYTHON", "/home/user/anaconda3/envs/timellm/bin/python")
    run = subprocess.run([executable, "-c", code], input=json.dumps(dates), capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"A cal_is_holiday rule requires the {country} holiday calendar; install its dependency or set RULE_VIS_PYTHON. {run.stderr.strip()}")
    return np.asarray(json.loads(run.stdout), dtype=np.float32)


def first_hit_ids(rules: Iterable[Rule], features: pd.DataFrame) -> np.ndarray:
    remaining = np.ones(len(features), dtype=bool)
    assigned = np.zeros(len(features), dtype=int)
    for rule in rules:
        mask = remaining.copy()
        for c in rule.conditions:
            # Preserve the inference dtype, especially for exact one-hot equality.
            vals = features[c.feature].to_numpy()
            if np.isnan(vals).any(): raise ValueError(f"Rule {rule.id} uses {c.feature}; no trustworthy source is configured")
            mask &= c.accepts(vals)
        assigned[mask] = rule.id
        remaining[mask] = False
    if remaining.any() or (assigned == 0).any(): raise AssertionError("Decision list failed to assign every sample")
    return assigned


def _stats(rules: list[Rule], test: pd.DataFrame, test_ids: np.ndarray,
           validation_ids: np.ndarray) -> list[RuleStats]:
    """Keep extraction/validation and held-out test first-hit statistics separate."""
    y = test.actual_denorm.to_numpy(float); pr = test.restricted_prediction_denorm.to_numpy(float); pu = test.unrestricted_prediction_denorm.to_numpy(float)
    eps = 1e-8
    output = []
    for rule in rules:
        test_mask = test_ids == rule.id; n_test = int(test_mask.sum())
        n_validation = int(np.sum(validation_ids == rule.id))
        if n_test:
            mr = float(np.mean(np.abs((pr[test_mask] - y[test_mask]) / (y[test_mask] + eps))) * 100)
            mu = float(np.mean(np.abs((pu[test_mask] - y[test_mask]) / (y[test_mask] + eps))) * 100)
            gain = (mr - mu) if rule.decision == 1 else (mu - mr)
        else: mr = mu = gain = float("nan")
        output.append(RuleStats(rule.id, n_validation, n_validation / len(validation_ids),
                                n_test, n_test / len(test), rule.confidence, mr, mu, gain, rule.decision))
    return output


def load_bundle(*, ruleset_dir: Path, dataset_name: str, data_dir: Path | None = None,
                data_file: str | None = None) -> Bundle:
    config = _read_dataset_config(ruleset_dir, dataset_name=dataset_name,
                                  data_dir_override=data_dir, data_file_override=data_file)
    rules, physical = parse_rules(ruleset_dir / "rules.csv", ruleset_dir / "rules_physical.csv")
    test = pd.read_csv(ruleset_dir / "rulecosi_test_points.csv")
    test["time"] = pd.to_datetime(test["time"])
    if test.time.isna().any(): raise ValueError("Test points have NaT timestamps")
    raw = _clip_experiment_window(_raw_load_table(config.data_dir, config.sub_data_file), config.start_date, config.end_date)
    val = pd.read_csv(ruleset_dir / "rulecosi_val_points.csv")
    if not {"restricted_prediction_denorm", "unrestricted_prediction_denorm"}.issubset(val.columns):
        raise ValueError("Validation points lack the R/U predictions required for a non-test Delta reference")
    delta_reference = (val["unrestricted_prediction_denorm"].to_numpy(float) - val["restricted_prediction_denorm"].to_numpy(float))
    if "rulecosi_rule_id" not in val:
        raise ValueError("Validation points lack rulecosi_rule_id required for validation first-hit flow")
    validation_ids = val["rulecosi_rule_id"].to_numpy(int)
    if not np.isin(validation_ids, [r.id for r in rules]).all():
        raise ValueError("Validation points contain an invalid RuleCOSI rule ID")
    # The saved validation routing must agree with the final sequence-consistent
    # export.  This prevents a stale points CSV from silently changing the flow.
    if {"first_hit_count", "statistics_scope"}.issubset(physical.columns):
        # SC-PC refreshes first-hit statistics after pruning on validation data.
        scopes = physical["statistics_scope"]
        if scopes.nunique(dropna=False) != 1 or not scopes.isin(
                ["final_train_first_hit", "pc_validation_first_hit"]).all():
            raise ValueError("Rules must declare a consistent final_train_first_hit or pc_validation_first_hit scope")
        exported_counts = physical["first_hit_count"].to_numpy(int)
        observed_counts = np.asarray([np.sum(validation_ids == r.id) for r in rules], dtype=int)
        if not np.array_equal(observed_counts, exported_counts):
            raise AssertionError("Validation point rule IDs disagree with exported final first-hit counts")
    train_end = _train_prefix(raw, config.test_start, config.test_end, config.train_val_ratio)
    train_load = raw.load.iloc[:train_end].to_numpy(float)
    load_mean, load_scale = float(train_load.mean()), float(train_load.std(ddof=0))
    temp_train = raw.temp.iloc[:train_end].to_numpy(float)
    temp_mean, temp_scale = float(temp_train.mean()), float(temp_train.std(ddof=0))
    # RuleCOSI applies a second scaler to discriminator features.  Use the exact
    # arrays persisted with the extracted model: recomputing them from rounded CSV
    # exports is not sufficiently precise for boundary cases.
    mean_arr, scale_arr, cache_names, exact_atoms = _cached_rulecosi_payload(ruleset_dir)
    if len(mean_arr) != len(cache_names) or len(scale_arr) != len(cache_names): raise ValueError("Malformed cached RuleCOSI standardisation")
    if len(exact_atoms) != len(rules): raise ValueError("Cached RuleCOSI list disagrees with rules.csv")
    op_map = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "=", "ne": "!="}
    # CSV is valuable for human inspection but rounds thresholds.  Predicate values
    # below are the executable values embedded in the final cached decision list.
    for rule, atoms in zip(rules, exact_atoms):
        rule.conditions = [Condition(str(f), op_map.get(str(op), str(op)), float(v)) for f, op, v in atoms]
    disc_mean, disc_scale = pd.Series(mean_arr, index=cache_names), pd.Series(scale_arr, index=cache_names)
    features = _feature_frame(test, raw, config=config, load_mean=load_mean, load_scale=load_scale, temp_mean=temp_mean, temp_scale=temp_scale)
    # Every used feature, including the holiday flag, passes through the saved
    # discriminator scaler before evaluating the cached predicates.
    used_names = sorted({c.feature for r in rules for c in r.conditions})
    features.loc[:, used_names] = ((features[used_names].to_numpy(dtype=np.float32) - disc_mean[used_names].to_numpy(dtype=np.float32)) / disc_scale[used_names].to_numpy(dtype=np.float32)).astype(np.float32)
    features = features.astype(np.float32)
    ids = first_hit_ids(rules, features)
    saved = test.rulecosi_rule_id.to_numpy(int)
    agreement = float(np.mean(ids == saved))
    if agreement != 1.0:
        mismatch = int(np.sum(ids != saved))
        raise AssertionError(f"Recomputed first-hit IDs disagree with saved RuleCOSI IDs: {mismatch}/{len(ids)}")
    stats = _stats(rules, test, ids, validation_ids)
    checks = {"n_validation": int(len(validation_ids)), "validation_first_hit_sum": int(sum(s.validation_first_hit_count for s in stats)),
              "validation_rule_id_counts_match_export": True,
              "n_test": int(len(test)), "test_first_hit_sum": int(sum(s.test_first_hit_count for s in stats)),
              "saved_rule_id_agreement": agreement, "all_samples_assigned": bool((ids > 0).all()),
              "n_rules": len(rules), "test_time_start": str(test.time.min()), "test_time_end": str(test.time.max()),
              "holiday_country": config.holiday_country, "data_file": config.sub_data_file}
    return Bundle(ruleset_dir.parent, ruleset_dir, rules, physical, test, features, train_load, stats, checks, load_mean, load_scale, temp_mean, temp_scale,
                  {k: float(v) for k, v in disc_mean.items()}, {k: float(v) for k, v in disc_scale.items()}, delta_reference, config)


def interval_for(rule: Rule, feature: str) -> tuple[float | None, bool, float | None, bool]:
    """Return normalized lower/upper constraints and whether each endpoint is closed."""
    lower = upper = None; lc = uc = False
    for c in rule.conditions:
        if c.feature != feature: continue
        if c.op in (">", ">=") and (lower is None or c.threshold > lower): lower, lc = c.threshold, c.op == ">="
        if c.op in ("<", "<=") and (upper is None or c.threshold < upper): upper, uc = c.threshold, c.op == "<="
        if c.op == "=": lower = upper = c.threshold; lc = uc = True
    return lower, lc, upper, uc


def save_data_summary(bundle: Bundle, out: Path) -> None:
    ref = np.sort(bundle.train_reference_load)
    delta_abs_ref = np.sort(np.abs(bundle.delta_reference_validation))
    def signed_magnitude_q(value: float, side: str = "right") -> float:
        if np.isclose(value, 0.):
            return 0.
        magnitude_q = 100 * np.searchsorted(delta_abs_ref, abs(value), side=side) / len(delta_abs_ref)
        return float(np.copysign(magnitude_q, value))
    mappings = []
    delta_mappings = []
    for rule in bundle.rules:
        for c in rule.conditions:
            if c.feature.startswith("load_hist_"):
                disc_value = c.threshold * bundle.rule_feature_scale[c.feature] + bundle.rule_feature_mean[c.feature]
                physical = disc_value * bundle.load_scale + bundle.load_mean
                mappings.append({"rule_id": rule.id, "feature": c.feature, "operator": c.op,
                                 "rulecosi_standardized_threshold": c.threshold,
                                 "physical_load_threshold": physical,
                                 "pooled_train_quantile_percent": 100 * np.searchsorted(ref, physical, side="right") / len(ref)})
            elif c.feature == "pred_delta_u_minus_r":
                disc_value = c.threshold * bundle.rule_feature_scale[c.feature] + bundle.rule_feature_mean[c.feature]
                physical = disc_value * bundle.load_scale
                delta_mappings.append({"rule_id": rule.id, "feature": c.feature, "operator": c.op,
                                       "rulecosi_standardized_threshold": c.threshold,
                                       "physical_delta_threshold": physical,
                                       "signed_magnitude_quantile_percent": signed_magnitude_q(physical)})
    payload = {"validation": bundle.validation_checks, "ruleset_dir": str(bundle.ruleset_dir),
               "dataset_config": {**asdict(bundle.dataset_config), "data_dir": str(bundle.dataset_config.data_dir)},
               "delta_definition": "unrestricted_prediction_denorm - restricted_prediction_denorm",
               "histload_order": "HistLoad[0] ... HistLoad[6] = 1 ... 7 days before forecast time, same hour",
               "confidence": "RuleCOSI+ confidence exported from the validation/rule-extraction decision list (final first-hit scope)",
               "rule_stats": [asdict(s) for s in bundle.stats],
               "quantile_reference": {"source": "raw training segment only", "n_load_values": int(len(bundle.train_reference_load)), "load_mean": bundle.load_mean, "load_scale": bundle.load_scale,
                                      "historical_load_threshold_mapping": mappings},
               "delta_quantile_reference": {"source": "validation set; existing saved R/U predictions", "definition": "unrestricted_prediction_denorm - restricted_prediction_denorm", "coordinate": "sign(delta) * 100 * P(|Delta| <= |delta|); delta=0 maps to 0", "n_values": int(len(bundle.delta_reference_validation)), "threshold_mapping": delta_mappings}}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
