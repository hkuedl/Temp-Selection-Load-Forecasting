#!/usr/bin/env python3
"""Batch runner for forecasting backbones and independent baselines.

Independent baselines skip discriminators, selection, and rule extraction.
Recency-L48 requires forecast_horizon=24 and pred_len=1.

Examples:
    python run_experiments.py --models vanilla --datasets yueyang --max-runs 1
    python run_experiments.py --models dflnet,fnn_spline,tft --dry-run --max-runs 3

Use --help for model-specific and batch options."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from typing import Any

from model_registry import forecast_hy_setting
from upstream_cache_identity import (
    REPRO_ENV,
    _canonical_fingerprint_payload,
    build_reproducibility_manifest,
    resolve_experiment_cache_fingerprint,
    resolve_upstream_cache_fingerprint,
)

SCRIPT_DIR = Path(__file__).resolve().parent

# Shared parameters; keep defaults aligned with main.ipynb.
FIXED_ARGS: dict[str, Any] = {
    "--save_dir": str(SCRIPT_DIR / "results"),
    "--model_temperature_mode": "synthetic_forecast",
    "--disc_temperature_mode": "synthetic_forecast",
    "--error_variance": 1.0,
    "--look_back_wins": 7,
    "--step_hours": 24,
    "--forecast_horizon": 24,
    "--pred_len": 1,
    # Window parameters affect samples and must participate in upstream cache identity.
    "--hist_load_mode": "daily",
    "--recent_hourly_days": 1,
    "--calendar_encoding": "onehot",
    "--use_his_temp_restricted": False,
    "--use_his_temp_unrestricted": False,
    "--use_holiday": True,
    "--holiday_country": "auto",
    "--tv_r_train": 0.5,
    "--tv_r_val": 0.5,
    # Backbone architecture and training
    "--hidden_size": 128,
    "--encoder_layers": 2,
    "--decoder_layers": 1,
    "--dropout": 0.1,
    "--batch_size": 64,
    "--lr": 1e-3,
    "--weight_decay": 1e-4,
    "--num_epochs": 50,
    "--eval_batch_size": 4096,
    "--patience": 20,
    "--nbeats_hidden_size": 128,
    "--nbeats_num_layers": 2,
    "--nbeats_n_blocks": 1,
    "--nbeats_dropout": 0.1,
    "--nbeats_n_harmonics": 2,
    "--nbeats_n_polynomials": 2,
    "--nbeats_shared_weights": False,
    "--nbeats_activation": "ReLU",
    # Discriminator settings
    "--disc_use_sample_weight": False,
    "--disc_weight_mode": "cost_sensitive",  # |MSE_R-MSE_U| / (mean + 1e-8)
    "--disc_weight_alpha": 1.0,  # Used only by logarithmic sample weighting.
    # Directory suffix: wcost for lambda=1, otherwise wcostlam<lambda>.
    "--disc_weight_lambda": 1.0,
    "--disc_threshold": 0.5,
    "--xgb_n_estimators": 500,
    "--xgb_max_depth": 6,
    "--xgb_learning_rate": 0.1,
    "--xgb_subsample": 0.8,
    "--xgb_colsample_bytree": 0.8,
    "--xgb_reg_lambda": 1.0,
    "--rf_n_estimators": 500,
    "--rf_max_depth": 6,
    "--rf_min_samples_split": 2,
    "--rf_min_samples_leaf": 10,
    "--rf_max_features": "sqrt",
    "--rf_bootstrap": True,
    "--rf_max_samples": -1,
    "--rf_n_jobs": 1,
    "--rf_class_weight": "none",
    "--device": "cuda:0",
    "--force_retrain": False,
    # Explicit batch options override notebook defaults.
    "--use_rulecosi": True,
    # SC+PC minimizes complexity subject to a strict validation-MAPE constraint.
    "--rulecosi_method": "sequence_consistent+pc",
    "--rulecosi_conf_threshold": 0.5,
    "--rulecosi_cov_threshold": 0.01,
    "--rulecosi_confidence_level": 0.25,
    "--rulecosi_rule_order": "supp",  # Used only by original RuleCOSI.
    "--rulecosi_sc_select_order": "supp",
    "--rulecosi_sc_equivalent_prune": True,
}

# Dataset configurations
DATASETS: list[dict[str, Any]] = [
    {
        "name": "guangzhou",
        "--data_dir": "/home/user/data/GuangDong_data_reformed",
        "--sub_data_file": "guangzhou.xlsx",
        "--start_date": "2021-05-12",
        "--end_date": "2024-05-12",
        "--test_start": "2023-05-12",
        "--test_end": "2024-05-12",
    },
    {
        "name": "yueyang",
        "--data_dir": "/home/user/data/hunan_data_reformed",
        "--sub_data_file": "岳阳.csv",
        "--start_date": "2021-01-01",
        "--end_date": "2023-12-31",
        "--test_start": "2022-12-31",
        "--test_end": "2023-12-31",
    },
    {
        "name": "GEFCom2014-E",
        "--data_dir": "/home/user/data",
        "--sub_data_file": "GEFCom2014-E_processed.csv",
        "--start_date": "2011-12-31",
        "--end_date": "2014-12-31",
        "--test_start": "2013-12-31",
        "--test_end": "2014-12-31",
    },
    {
        "name": "France",
        "--data_dir": "/home/user/data/real_Europe_data_reformed",
        "--sub_data_file": "France.xlsx",
        "--start_date": "2016-01-30",
        "--end_date": "2019-01-30",
        "--test_start": "2018-01-30",
        "--test_end": "2019-01-30",
    },
    {
        "name": "Italy",
        "--data_dir": "/home/user/data/real_Europe_data_reformed",
        "--sub_data_file": "Italy.xlsx",
        "--start_date": "2016-01-30",
        "--end_date": "2019-01-30",
        "--test_start": "2018-01-30",
        "--test_end": "2019-01-30",
    },
    {
        "name": "Maharashtra",
        "--data_dir": "/home/user/data/India_data_reformed",
        "--sub_data_file": "Maharashtra_data_2017_2023.xlsx",
        "--start_date": "2020-12-31",
        "--end_date": "2023-12-31",
        "--test_start": "2022-12-31",
        "--test_end": "2023-12-31",
    },
    {
        "name": "PJM_dominon",
        "--data_dir": "/home/user/data/PJM_reformed_data",
        "--sub_data_file": "Dominion Energy.csv",
        "--start_date": "2022-05-07",
        "--end_date": "2025-05-07",
        "--test_start": "2024-05-07",
        "--test_end": "2025-05-07",
    },
    {
        "name": "PJM_comed",
        "--data_dir": "/home/user/data/PJM_reformed_data",
        "--sub_data_file": "ComEd.csv",
        "--start_date": "2022-05-07",
        "--end_date": "2025-05-07",
        "--test_start": "2024-05-07",
        "--test_end": "2025-05-07",
    },
    {
        "name": "PJM_orion",
        "--data_dir": "/home/user/data/PJM_reformed_data",
        "--sub_data_file": "Orion Energy.csv",
        "--start_date": "2022-05-07",
        "--end_date": "2025-05-07",
        "--test_start": "2024-05-07",
        "--test_end": "2025-05-07",
    },
]

# Experiment grid: backbone x discriminator x seed
MODELS: list[str] = ["vanilla"]
# Available models and the default experiment grid are configured separately.
AVAILABLE_MODELS: list[str] = ['mlp', 'lstm', 'cnn', 'transformer', 'nbeatsx', 'vanilla', 'recency_l48', 'hdd_cdd_bpnn', 'dflnet', 'fnn_spline', 'tft']
DISCRIMINATORS: list[str] = ["xgboost"]
AVAILABLE_DISCRIMINATORS: list[str] = ["xgboost", "random_forest"]
# HDD/CDD-BPNN batch=1 preserves the paper setting; batch=64 is an optional faster setting.
HDD_BPNN_BATCH_SIZE: int = 64
SEEDS: list[int] = [1, 2, 3, 4, 42]

# Paths and execution options
NOTEBOOK = SCRIPT_DIR / "main.ipynb"
LOG_DIR = SCRIPT_DIR / "run_large_scale_logs"
EXECUTE_TIMEOUT_SEC: int | None = None  # None disables the notebook execution timeout.
SAVE_EXECUTED_NOTEBOOK = False

def _load_manifest_file(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return manifest if isinstance(manifest, dict) else None


def upstream_cache_fingerprint_for_notebook(
    out_subdir: Path,
    run_args: dict[str, Any],
    manifest: dict[str, Any],
    model_tag: str,
    disc_tag: str,
) -> str:
    """Use the notebook's resolver so both entry points reuse the same upstream cache."""
    return resolve_upstream_cache_fingerprint(
        out_subdir,
        _args_namespace(run_args),
        int(manifest["seed"]),
        model_tag,
        disc_tag,
        manifest=manifest,
    )


def _fmt_arg_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _normalize_flag(key: str) -> str:
    return key if key.startswith("--") else f"--{key}"


def dataset_name(dataset: dict[str, Any]) -> str:
    if "name" in dataset:
        return str(dataset["name"])
    sub = dataset.get("--sub_data_file", "dataset")
    return Path(str(sub)).stem


def merge_run_args(
    fixed: dict[str, Any],
    dataset: dict[str, Any],
    combo: dict[str, Any],
) -> dict[str, Any]:
    merged = {**fixed}
    for src in (dataset, combo):
        for key, value in src.items():
            if key == "name" or str(key).startswith("_"):
                continue
            merged[_normalize_flag(key)] = value
    # Keep normalization aligned with the notebook for matching directories and completion markers.
    if merged.get("--model") in ('vanilla', 'recency_l48', 'hdd_cdd_bpnn', 'dflnet', 'fnn_spline', 'tft'):
        merged["--use_rulecosi"] = False
    if merged.get("--model") in ('vanilla',) and (
        merged.get("--use_his_temp_restricted") or merged.get("--use_his_temp_unrestricted")
    ):
        raise ValueError("vanilla 不含历史温度，请将两个 --use_his_temp_* 均设为 False")
    if merged.get("--model") in ('recency_l48', 'hdd_cdd_bpnn'):
        merged["--use_his_temp_restricted"] = False
        merged["--use_his_temp_unrestricted"] = False
    if merged.get("--model") == "recency_l48":
        from benchmark.recency_l48.baseline import validate_l48_horizon
        validate_l48_horizon(merged.get("--forecast_horizon", 24), merged.get("--pred_len", 1))
    if merged.get("--model") == "hdd_cdd_bpnn":
        from benchmark.hdd_cdd_bpnn.baseline import validate_hdd_horizon
        validate_hdd_horizon(int(merged.get("--forecast_horizon", 24)), int(merged.get("--pred_len", 1)))
        hdd_batch_size = int(merged.get("--hdd_bpnn_batch_size", HDD_BPNN_BATCH_SIZE))
        if hdd_batch_size == 1:
            merged.pop("--hdd_bpnn_batch_size", None)  # Preserve historical experiment fingerprints.
        else:
            merged["--hdd_bpnn_batch_size"] = hdd_batch_size
        merged.setdefault("--hdd_bpnn_epochs", 1000)
    else:
        merged.pop("--hdd_bpnn_batch_size", None)
        merged.pop("--hdd_bpnn_epochs", None)  # Do not add model-specific options to other models' cache identities.
    if merged.get("--model") == "dflnet":
        from dataclasses import asdict
        from benchmark.dflnet.config import config_from_args
        config = config_from_args(_args_namespace(merged))
        merged.update({"--dflnet_" + k: v for k, v in asdict(config).items()})
        merged["--forecast_horizon"] = config.forecast_horizon
        merged["--pred_len"] = config.output_length
        merged["--use_his_temp_restricted"] = False
        merged["--use_his_temp_unrestricted"] = False
    else:
        for key in list(merged):
            if key.startswith("--dflnet_"):
                merged.pop(key)
    if merged.get("--model") == "fnn_spline":
        from dataclasses import asdict
        from benchmark.fnn_spline.config import config_from_args, validate_task
        config = config_from_args(_args_namespace(merged))
        validate_task(_args_namespace(merged))
        merged.update({"--fnn_spline_" + k: v for k, v in asdict(config).items()})
        merged["--use_his_temp_restricted"] = False
        merged["--use_his_temp_unrestricted"] = False
    else:
        for key in list(merged):
            if key.startswith("--fnn_spline_"):
                merged.pop(key)
    if merged.get("--model") == "tft":
        from benchmark.tft.config import validate_task
        merged.setdefault("--tft_missing_history", "exclude")
        validate_task(_args_namespace(merged))
        merged["--use_his_temp_restricted"] = False
        merged["--use_his_temp_unrestricted"] = False
    else:
        for key in list(merged):
            if key.startswith("--tft_"):
                merged.pop(key)
    return merged


def build_hparams_argv(run_args: dict[str, Any]) -> list[str]:
    argv: list[str] = []
    for flag, value in run_args.items():
        argv.extend([_normalize_flag(flag), _fmt_arg_value(value)])
    if run_args.get("--model") == "hdd_cdd_bpnn" and "--hdd_bpnn_batch_size" not in run_args:
        # Omit batch=1 from identity but pass it explicitly to override the notebook default.
        argv.extend(["--hdd_bpnn_batch_size", "1"])
    return argv


def _args_namespace(run_args: dict[str, Any]) -> Namespace:
    kw: dict[str, Any] = {}
    for flag, value in run_args.items():
        key = flag[2:] if flag.startswith("--") else flag
        kw[key] = value
    return Namespace(**kw)


def predict_out_subdir(run_args: dict[str, Any], seed: int) -> tuple[Path, str]:
    """Return the notebook's (output directory, model tag) for completion checks.
    Metrics use metrics_<model>.csv; paired-model directories use R_<model>-U_<model>."""

    def get(flag: str, default=None):
        return run_args.get(flag, default)

    stem = Path(str(get("--sub_data_file", "data.csv"))).stem
    data_group = Path(str(get("--data_dir", "."))).name
    model_tag = str(get("--model", "mlp")).lower()
    if model_tag == "tft":
        from benchmark.tft.config import tft_output_dir
        return tft_output_dir(_args_namespace(run_args), seed), model_tag
    if model_tag == "fnn_spline":
        from benchmark.fnn_spline.config import fnn_spline_output_dir
        ns = _args_namespace(run_args)
        ns.save_dir = str(get("--save_dir", SCRIPT_DIR / "results"))
        if not Path(ns.save_dir).is_absolute():
            ns.save_dir = str(SCRIPT_DIR / ns.save_dir)
        return fnn_spline_output_dir(ns, seed), model_tag
    if model_tag == "dflnet":
        from benchmark.dflnet.config import dflnet_output_dir
        ns = _args_namespace(run_args)
        ns.save_dir = str(get("--save_dir", SCRIPT_DIR / "results"))
        if not Path(ns.save_dir).is_absolute():
            ns.save_dir = str(SCRIPT_DIR / ns.save_dir)
        return dflnet_output_dir(ns, seed), model_tag
    if model_tag in ('vanilla', 'recency_l48', 'hdd_cdd_bpnn'):
        save_dir = Path(str(get("--save_dir", SCRIPT_DIR / "results")))
        if not save_dir.is_absolute():
            save_dir = (SCRIPT_DIR / save_dir).resolve()
        return (
            save_dir / "benchmark" / model_tag / data_group / stem
            / {'vanilla': 'trainval_all_hours_v2', 'recency_l48': 'trainval_causal_h4d2_l48_v1', 'hdd_cdd_bpnn': f"trainval_daily_h18_c24_bpnn55x55_e{int(get('--hdd_bpnn_epochs', 1000))}_v1" + (f"_batch{int(get('--hdd_bpnn_batch_size', 1))}" if int(get('--hdd_bpnn_batch_size', 1)) != 1 else '')}[model_tag]
            / (f"-modelTemp_{get('--model_temperature_mode', 'synthetic_forecast')}"
               f"-testTemp_synthetic_forecast-errorVar_{get('--error_variance', 1.0)}")
            / f"-seed{seed}", model_tag,
        )
    model_pair_tag = f"R_{model_tag}-U_{model_tag}"
    disc_tag = str(get("--discriminator_model", "random_forest")).lower()

    basic_setting = (
        f"-modelTemp_{get('--model_temperature_mode', 'synthetic_forecast')}"
        f"-discTemp_{get('--disc_temperature_mode', 'synthetic_forecast')}"
        f"-errorVar_{get('--error_variance', 1.0)}"
    )

    ns = _args_namespace(run_args)
    hy_r = forecast_hy_setting(model_tag, ns)
    hy_u = forecast_hy_setting(model_tag, ns)
    hy_setting = hy_r if hy_r == hy_u else f"{hy_r}__{hy_u}"

    if disc_tag == "xgboost":
        disc_setting = (
            f"n{int(get('--xgb_n_estimators', 500))}"
            f"d{int(get('--xgb_max_depth', 6))}"
            f"lr{float(get('--xgb_learning_rate', 0.1)):g}"
            f"sub{float(get('--xgb_subsample', 0.8)):g}"
            f"col{float(get('--xgb_colsample_bytree', 0.8)):g}"
            f"l2{float(get('--xgb_reg_lambda', 1.0)):g}"
            f"t{float(get('--disc_threshold', 0.5)):g}"
        )
    elif disc_tag == "random_forest":
        disc_setting = (
            f"n{int(get('--rf_n_estimators', 500))}"
            f"d{int(get('--rf_max_depth', 6))}"
            f"mss{int(get('--rf_min_samples_split', 2))}"
            f"msl{int(get('--rf_min_samples_leaf', 10))}"
            f"mf{get('--rf_max_features', 'sqrt')}"
            f"bs{int(bool(get('--rf_bootstrap', True)))}"
            f"t{float(get('--disc_threshold', 0.5)):g}"
        )
    else:
        raise ValueError(f"Unsupported discriminator: {disc_tag!r}")
    if bool(get("--disc_use_sample_weight", False)):
        if get("--disc_weight_mode", "cost_sensitive") == "cost_sensitive":
            weight_lambda = float(get("--disc_weight_lambda", 0.5))
            disc_setting += (
                "wcost" if weight_lambda == 1.0 else f"wcostlam{weight_lambda}"
            )
        else:
            disc_setting += f"w1a{float(get('--disc_weight_alpha', 1.0)):g}"
    else:
        disc_setting += "w0"

    save_dir = Path(str(get("--save_dir", SCRIPT_DIR / "results")))
    if not save_dir.is_absolute():
        save_dir = (SCRIPT_DIR / save_dir).resolve()
    his_temp_tag = (
        f"hisTemp_R{get('--use_his_temp_restricted', False)}"
        f"_U{get('--use_his_temp_unrestricted', False)}"
    )
    out_subdir = (
        save_dir
        / "classifier"
        / disc_tag
        / data_group
        / stem
        / his_temp_tag
        / basic_setting
        / model_pair_tag
        / hy_setting
        / disc_setting
        / f"-seed{seed}"
    )
    return out_subdir, model_tag


def rulecosi_setting(run_args: dict[str, Any]) -> str:
    """Match rule_extraction.rulecosi_pipeline.rulecosi_tag."""

    def get(flag: str, default=None):
        return run_args.get(flag, default)

    method = str(get("--rulecosi_method", "original"))
    if method not in {"original", "sequence_consistent", "utility_aware", "sequence_consistent+pc"}:
        raise ValueError(
            f"无效的 --rulecosi_method={method!r}；"
            "请选择 original、sequence_consistent、utility_aware 或 sequence_consistent+pc。"
        )
    if method == "sequence_consistent+pc":
        return (
            f"sc_pc_v1_a{float(get('--rulecosi_conf_threshold', 0.5)):g}"
            f"b{float(get('--rulecosi_cov_threshold', 0.01)):g}"
            f"c{float(get('--rulecosi_confidence_level', 0.25)):g}"
            f"_sel{get('--rulecosi_sc_select_order', 'supp')}"
            f"_eq{int(bool(get('--rulecosi_sc_equivalent_prune', True)))}_strict_complexity"
        )
    if method == "utility_aware":
        return (
            f"ua_v1_a{float(get('--rulecosi_conf_threshold', 0.5)):g}"
            f"b{float(get('--rulecosi_cov_threshold', 0.01)):g}"
            f"c{float(get('--rulecosi_confidence_level', 0.25)):g}"
            f"_sel{get('--rulecosi_sc_select_order', 'supp')}"
            f"_eq{int(bool(get('--rulecosi_sc_equivalent_prune', True)))}"
        )
    if method == "sequence_consistent":
        return (
            f"sc_v1_a{float(get('--rulecosi_conf_threshold', 0.5)):g}"
            f"b{float(get('--rulecosi_cov_threshold', 0.01)):g}"
            f"c{float(get('--rulecosi_confidence_level', 0.25)):g}"
            f"_sel{get('--rulecosi_sc_select_order', 'supp')}"
            f"_eq{int(bool(get('--rulecosi_sc_equivalent_prune', True)))}"
        )
    return (
        f"rc_a{float(get('--rulecosi_conf_threshold', 0.5)):g}"
        f"b{float(get('--rulecosi_cov_threshold', 0.01)):g}"
        f"c{float(get('--rulecosi_confidence_level', 0.25)):g}"
        f"_{get('--rulecosi_rule_order', 'supp')}"
    )


def metrics_ready(out_subdir: Path, model_tag: str, run_args: dict[str, Any] | None = None) -> bool:
    """Rule-enabled metrics live under rulecosi_<tag>/; other metrics stay in the seed directory."""
    if run_args is not None and bool(run_args.get("--use_rulecosi", False)):
        rc_dir = out_subdir / f"rulecosi_{rulecosi_setting(run_args)}"
        return (rc_dir / f"metrics_{model_tag}.csv").is_file()
    return (out_subdir / f"metrics_{model_tag}.csv").is_file()


def rulecosi_ready(
    out_subdir: Path,
    run_args: dict[str, Any],
    *,
    expected_upstream_cache_fingerprint: str | None = None,
) -> bool:
    """Check that rule artifacts belong to the upstream models selected for this run.
    File existence alone cannot distinguish stale rules from another upstream cache."""
    if not bool(run_args.get("--use_rulecosi", False)):
        return True
    rc_dir = out_subdir / f"rulecosi_{rulecosi_setting(run_args)}"
    required = (
        "rules.csv",
        "rulecosi_val_points.csv",
        "rulecosi_test_points.csv",
    )
    if not all((rc_dir / filename).is_file() for filename in required):
        return False
    if expected_upstream_cache_fingerprint is None:
        return True
    stored = _load_manifest_file(rc_dir / "reproducibility.json")
    observed = stored.get("runtime_observed") if isinstance(stored, dict) else None
    source = observed.get("upstream_cache_fingerprint") if isinstance(observed, dict) else None
    return source == expected_upstream_cache_fingerprint


def _manifest_path(out_subdir: Path, run_args: dict[str, Any]) -> Path:
    if bool(run_args.get("--use_rulecosi", False)):
        return out_subdir / f"rulecosi_{rulecosi_setting(run_args)}" / "reproducibility.json"
    return out_subdir / "reproducibility.json"


def _load_stored_manifest(out_subdir: Path, run_args: dict[str, Any]) -> dict[str, Any] | None:
    try:
        with _manifest_path(out_subdir, run_args).open("r", encoding="utf-8") as f:
            stored = json.load(f)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return stored if isinstance(stored, dict) else None


def _same_experiment(stored: dict[str, Any] | None, manifest: dict[str, Any]) -> bool:
    if not stored:
        return False
    if stored.get("fingerprint") == manifest.get("fingerprint"):
        return True
    return _canonical_fingerprint_payload(stored) == _canonical_fingerprint_payload(manifest)


def run_complete(
    out_subdir: Path,
    model_tag: str,
    run_args: dict[str, Any],
    manifest: dict[str, Any],
) -> bool:
    """Skip only complete artifacts belonging to the same experiment, ignoring observed GPU/platform metadata."""
    if not metrics_ready(out_subdir, model_tag, run_args):
        return False
    if model_tag == "tft":
        from benchmark.tft.config import PROTOCOL
        required = ["test_load_curves_tft.csv", "test_forecast_tft.csv",
                    "tft_baseline_info.json", "tft_sample_alignment.csv",
                    "training_history_tft.csv", "preprocessing_tft.joblib",
                    "temperature_forecast_tft.npz", "checkpoints/best.pt",
                    "test_missing_history_tft.csv", "metrics_tft_common_selection.csv"]
        if not all((out_subdir / f).is_file() for f in required):
            return False
        try:
            info = json.loads((out_subdir / "tft_baseline_info.json").read_text())
            from benchmark.tft.data import source_digest
            return (info.get("protocol") == PROTOCOL
                    and info.get("source_sha256") == source_digest(_args_namespace(run_args))
                    and _same_experiment(_load_stored_manifest(out_subdir, run_args), manifest))
        except (OSError, ValueError):
            return False
    if model_tag == "fnn_spline":
        from benchmark.fnn_spline.config import PROTOCOL
        required = ["test_load_curves_fnn_spline.csv", "fnn_spline_baseline_info.json",
                    "test_alignment_fnn_spline.csv", "test_missing_load_lags_fnn_spline.csv",
                    "fnn_spline_sample_alignment.csv", "training_history_fnn_spline.csv",
                    "preprocessing_fnn_spline.joblib", "checkpoints/best.pt"]
        if not all((out_subdir / name).is_file() for name in required):
            return False
        try:
            info = json.loads((out_subdir / "fnn_spline_baseline_info.json").read_text())
        except (OSError, ValueError):
            return False
        return (info.get("protocol") == PROTOCOL
                and _same_experiment(_load_stored_manifest(out_subdir, run_args), manifest))
    if model_tag == "dflnet":
        from benchmark.dflnet.config import PROTOCOL
        required = ["test_load_curves_dflnet.csv", "dflnet_baseline_info.json",
                    "dflnet_sample_alignment.csv", "training_history_dflnet.csv",
                    "preprocessing_dflnet.joblib", "checkpoints/best.pt"]
        if not all((out_subdir / name).is_file() for name in required):
            return False
        try:
            info = json.loads((out_subdir / "dflnet_baseline_info.json").read_text())
        except (OSError, ValueError):
            return False
        return (info.get("protocol") == PROTOCOL
                and _same_experiment(_load_stored_manifest(out_subdir, run_args), manifest))
    if model_tag in ('vanilla', 'recency_l48', 'hdd_cdd_bpnn'):
        required = [f"test_load_curves_{model_tag}.csv", f"{model_tag}_baseline.joblib", f"{model_tag}_baseline_info.json"]
        if model_tag == "recency_l48":
            required += ["test_alignment_recency_l48.csv", "test_missing_load_lag_48.csv"]
        if not all((out_subdir / name).is_file() for name in required):
            return False
        try:
            info = json.loads((out_subdir / f"{model_tag}_baseline_info.json").read_text())
        except (OSError, ValueError):
            return False
        return (info.get("protocol") == {'vanilla': 'vanilla_trainval_all_hours_v2', 'recency_l48': 'recency_l48_trainval_causal_h4d2_l48_v1', 'hdd_cdd_bpnn': 'hdd_cdd_bpnn_trainval_daily_h18_c24_v1'}[model_tag]
                and _same_experiment(_load_stored_manifest(out_subdir, run_args), manifest))
    expected_upstream_fingerprint = upstream_cache_fingerprint_for_notebook(
        out_subdir,
        run_args,
        manifest,
        str(run_args["--model"]).lower(),
        str(run_args["--discriminator_model"]).lower(),
    )
    if not rulecosi_ready(
        out_subdir,
        run_args,
        expected_upstream_cache_fingerprint=expected_upstream_fingerprint,
    ):
        return False
    return _same_experiment(_load_stored_manifest(out_subdir, run_args), manifest)


def cache_fingerprint_for_notebook(
    out_subdir: Path,
    run_args: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    """Use the notebook's resolver so both entry points reuse the same rule cache."""
    return resolve_experiment_cache_fingerprint(
        out_subdir,
        _args_namespace(run_args),
        int(manifest["seed"]),
        manifest=manifest,
    )


def write_reproducibility_manifest(out_subdir: Path, run_args: dict[str, Any], manifest: dict[str, Any]) -> None:
    """Write atomically so interrupted runs cannot leave a truncated completion marker."""
    path = _manifest_path(out_subdir, run_args)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, path)


def iter_combos(models: list[str], discriminators: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for model in models:
        # Standalone baselines run once; a discriminator placeholder preserves CLI compatibility.
        discs = (discriminators[:1] or ["xgboost"]) if model in ('vanilla', 'recency_l48', 'hdd_cdd_bpnn', 'dflnet', 'fnn_spline', 'tft') else discriminators
        for disc in discs:
            out.append({"model": model, "discriminator_model": disc})
    return out


def run_notebook(
    hparams_argv: list[str],
    seed: int,
    experiment_fingerprint: str,
    upstream_cache_fingerprint: str,
    run_id: int,
    log_file: Path,
    dry_run: bool = False,
    discard_output: bool = False,
) -> tuple[int, float]:
    env = os.environ.copy()
    env["HPARAMS"] = " ".join(shlex.quote(x) for x in hparams_argv)
    env["SEED"] = str(seed)
    env.pop("PYTHONHASHSEED", None)
    env["EXPERIMENT_FINGERPRINT"] = experiment_fingerprint
    env["UPSTREAM_CACHE_FINGERPRINT"] = upstream_cache_fingerprint
    env.update(REPRO_ENV)
    env["GRID_SEARCH_QUIET"] = "1"
    env.setdefault("TQDM_DISABLE", "1")
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("PYTHONWARNINGS", "ignore")

    if SAVE_EXECUTED_NOTEBOOK:
        output_dir = LOG_DIR / "executed_notebooks"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"run_{run_id:04d}_seed{seed}.ipynb"
        output_args = ["--output", output_path.name, "--output-dir", str(output_dir)]
    else:
        tmp = tempfile.NamedTemporaryFile(suffix=".ipynb", delete=False)
        tmp.close()
        output_path = Path(tmp.name)
        output_args = ["--output", str(output_path)]

    timeout_arg = (
        "--ExecutePreprocessor.timeout=-1"
        if EXECUTE_TIMEOUT_SEC is None
        else f"--ExecutePreprocessor.timeout={EXECUTE_TIMEOUT_SEC}"
    )
    nbconvert_bin = Path(sys.executable).with_name("jupyter-nbconvert")
    if nbconvert_bin.is_file():
        cmd = [str(nbconvert_bin)]
    else:
        cmd = [sys.executable, "-m", "jupyter", "nbconvert"]
    cmd += [
        "--log-level=ERROR",
        "--execute",
        "--to",
        "notebook",
        timeout_arg,
        *output_args,
        str(NOTEBOOK),
    ]

    log_file.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"\n{'=' * 80}\n"
        f"[{datetime.now().isoformat(timespec='seconds')}] run_id={run_id} seed={seed}\n"
        f"HPARAMS={env['HPARAMS']}\n"
        f"CUBLAS_WORKSPACE_CONFIG={env['CUBLAS_WORKSPACE_CONFIG']} "
        f"CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')} "
        f"EXPERIMENT_FINGERPRINT={experiment_fingerprint} "
        f"UPSTREAM_CACHE_FINGERPRINT={upstream_cache_fingerprint}\n"
        f"CMD={' '.join(shlex.quote(c) for c in cmd)}\n"
        f"{'=' * 80}\n"
    )

    if dry_run:
        with log_file.open("a", encoding="utf-8") as f:
            f.write(header)
        return 0, 0.0

    t0 = time.time()
    try:
        if discard_output:
            with log_file.open("a", encoding="utf-8") as f:
                f.write(header)
            proc = subprocess.run(
                cmd,
                cwd=str(SCRIPT_DIR),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            elapsed = time.time() - t0
            with log_file.open("a", encoding="utf-8") as f:
                f.write(f"\nexit_code={proc.returncode} elapsed_sec={elapsed:.1f}\n")
        else:
            with log_file.open("a", encoding="utf-8") as f:
                f.write(header)
                proc = subprocess.run(
                    cmd,
                    cwd=str(SCRIPT_DIR),
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                elapsed = time.time() - t0
                f.write(f"\nexit_code={proc.returncode} elapsed_sec={elapsed:.1f}\n")
        return proc.returncode, elapsed
    finally:
        if not SAVE_EXECUTED_NOTEBOOK:
            output_path.unlink(missing_ok=True)


def select_datasets(names: str | None) -> list[dict[str, Any]]:
    if not DATASETS:
        raise ValueError("DATASETS 为空")
    if not names:
        return DATASETS
    wanted = {p.strip() for p in names.split(",") if p.strip()}
    selected = [ds for ds in DATASETS if dataset_name(ds) in wanted]
    if not selected:
        available = ", ".join(dataset_name(ds) for ds in DATASETS)
        raise ValueError(f"未匹配到数据集: {names!r}，可选: {available}")
    return selected


def _parse_list(text: str | None, allowed: list[str], *, label: str) -> list[str]:
    if not text:
        return list(allowed)
    items = [p.strip().lower() for p in text.split(",") if p.strip()]
    unknown = [x for x in items if x not in allowed]
    if unknown:
        raise ValueError(f"{label} 含未知项 {unknown}，可选: {', '.join(allowed)}")
    if not items:
        raise ValueError(f"{label} 为空")
    return items


def main() -> int:
    parser = argparse.ArgumentParser(
        description="批量运行 main.ipynb 的大规模实验（数据集 × 骨干 × 判别器 × 种子）"
    )
    parser.add_argument("--dry-run", action="store_true", help="只列出组合，不实际执行")
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="忽略完成标记及 backbone／判别器／RuleCOSI 缓存，从头完整重跑",
    )
    parser.add_argument("--max-runs", type=int, default=None, help="最多执行多少组（不含 skip）")
    parser.add_argument(
        "--discard-output",
        action="store_true",
        help="彻底丢弃 notebook 的 stdout/stderr（日志只留头+退出码，最省空间）",
    )
    parser.add_argument("--datasets", type=str, default=None, help="只跑指定数据集，逗号分隔")
    parser.add_argument("--hdd-bpnn-batch-size", type=int, default=None, help="HDD/CDD-BPNN 专用 batch size；默认取 HDD_BPNN_BATCH_SIZE")
    parser.add_argument("--hdd-bpnn-epochs", type=int, default=None, help="仅覆盖 HDD/CDD-BPNN 的轮数；论文默认 1000")
    parser.add_argument("--models", type=str, default=None, help="只跑指定骨干，逗号分隔：" + ", ".join(AVAILABLE_MODELS))
    parser.add_argument(
        "--discriminators", type=str, default=None, help="只跑指定判别器，逗号分隔：xgboost / random_forest"
    )
    parser.add_argument(
        "--rulecosi-method",
        choices=["original", "sequence_consistent", "utility_aware", "sequence_consistent+pc"],
        default=None,
        help="覆盖 FIXED_ARGS 中的方法；sequence_consistent+pc 为 SC 后严格验证 MAPE 约束的复杂度优先剪枝",
    )
    parser.add_argument(
        "--rulecosi-sc-select-order",
        choices=["cov", "conf", "supp"],
        default=None,
        help="每轮候选规则的主选择指标；utility_aware 必须使用 supp",
    )
    parser.add_argument(
        "--rulecosi-sc-equivalent-prune",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="sequence_consistent / utility_aware / sequence_consistent+pc：是否执行原规则提取阶段的验证集预测等价冗余删除（不控制 PC 后处理）",
    )
    from benchmark.dflnet.config import add_dflnet_arguments
    add_dflnet_arguments(parser, batch=True)
    from benchmark.fnn_spline.config import add_fnn_spline_arguments
    add_fnn_spline_arguments(parser, batch=True)
    from benchmark.tft.config import add_tft_arguments
    add_tft_arguments(parser, batch=True)
    args = parser.parse_args()

    fixed_args = dict(FIXED_ARGS)
    for key, value in vars(args).items():
        if key.startswith(('dflnet_', 'fnn_spline_', 'tft_')) and value is not None:
            fixed_args["--" + key] = value
    if args.hdd_bpnn_batch_size is not None:
        fixed_args["--hdd_bpnn_batch_size"] = args.hdd_bpnn_batch_size
    if args.hdd_bpnn_epochs is not None:
        fixed_args["--hdd_bpnn_epochs"] = args.hdd_bpnn_epochs
    # --no-skip bypasses backbone, discriminator, and rule caches as well as completion checks.
    if args.no_skip:
        fixed_args["--force_retrain"] = True
    if args.rulecosi_method is not None:
        fixed_args["--rulecosi_method"] = args.rulecosi_method
    if args.rulecosi_sc_select_order is not None:
        fixed_args["--rulecosi_sc_select_order"] = args.rulecosi_sc_select_order
    if args.rulecosi_sc_equivalent_prune is not None:
        fixed_args["--rulecosi_sc_equivalent_prune"] = args.rulecosi_sc_equivalent_prune

    try:
        rulecosi_setting(fixed_args)
    except ValueError as exc:
        parser.error(str(exc))
    if (
        fixed_args.get("--rulecosi_method") == "utility_aware"
        and fixed_args.get("--rulecosi_sc_select_order", "supp") != "supp"
    ):
        parser.error("utility_aware 要求 --rulecosi-sc-select-order supp")

    if not NOTEBOOK.is_file():
        print(f"Notebook not found: {NOTEBOOK}", file=sys.stderr)
        return 1

    try:
        models = _parse_list(args.models, AVAILABLE_MODELS, label="--models") if args.models is not None else list(MODELS)
        discriminators = _parse_list(
            args.discriminators, AVAILABLE_DISCRIMINATORS, label="--discriminators"
        ) if args.discriminators is not None else list(DISCRIMINATORS)
        datasets = select_datasets(args.datasets)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    combos = iter_combos(models, discriminators)
    n_datasets, n_combos, n_seeds = len(datasets), len(combos), len(SEEDS)
    total = n_datasets * n_combos * n_seeds

    already_done = 0
    if not args.no_skip and not args.dry_run:
        for dataset in datasets:
            for combo in combos:
                run_args = merge_run_args(fixed_args, dataset, combo)
                for seed in SEEDS:
                    out_subdir, pair_tag = predict_out_subdir(run_args, seed)
                    manifest = build_reproducibility_manifest(run_args, seed)
                    if run_complete(out_subdir, pair_tag, run_args, manifest):
                        already_done += 1
    to_run = total if (args.no_skip or args.dry_run) else (total - already_done)
    if args.max_runs is not None:
        to_run = min(to_run, args.max_runs)

    print(
        "=== Large-scale Experiment Plan ===\n"
        f"notebook={NOTEBOOK.name}\n"
        f"datasets={n_datasets} {[dataset_name(d) for d in datasets]}\n"
        f"models={models}\n"
        f"discriminators={discriminators}\n"
        f"seeds={SEEDS}\n"
        f"device={fixed_args.get('--device')} rf_n_jobs={fixed_args.get('--rf_n_jobs')}\n"
        f"rulecosi={rulecosi_setting(fixed_args)} (RF/XGBoost only; DT and independent benchmarks disabled)\n"
        f"total={n_datasets}×{n_combos}×{n_seeds}={total}\n"
        f"already_done(skip)={already_done}, to_run={to_run}"
        + (f" (max_runs={args.max_runs})" if args.max_runs is not None else "")
        + (" [dry-run]" if args.dry_run else "")
    )

    executed = skipped = failed = previewed = 0
    run_id = 0
    failures: list[str] = []
    stop_all = False

    for dataset in datasets:
        ds_name = dataset_name(dataset)
        if stop_all:
            break
        for combo in combos:
            if stop_all:
                break
            run_args = merge_run_args(fixed_args, dataset, combo)
            model_tag = str(run_args["--model"]).lower()
            disc_tag = str(run_args["--discriminator_model"]).lower()
            tag = f"{model_tag}_{disc_tag}"
            for seed in SEEDS:
                run_id += 1
                hparams_argv = build_hparams_argv(run_args)
                out_subdir, pair_tag = predict_out_subdir(run_args, seed)
                manifest = build_reproducibility_manifest(run_args, seed)
                fingerprint = cache_fingerprint_for_notebook(out_subdir, run_args, manifest)
                upstream_fingerprint = upstream_cache_fingerprint_for_notebook(
                    out_subdir, run_args, manifest, model_tag, disc_tag
                )
                log_file = LOG_DIR / f"run_{run_id:05d}_{ds_name}_{tag}_seed{seed}.log"

                if (
                    run_complete(out_subdir, pair_tag, run_args, manifest)
                    and not args.no_skip
                    and not args.dry_run
                ):
                    skipped += 1
                    continue

                if args.dry_run:
                    if args.max_runs is not None and previewed >= args.max_runs:
                        stop_all = True
                        break
                    previewed += 1
                    print(
                        f"[dry {run_id}/{total}] {ds_name} {tag} seed={seed} -> {out_subdir}",
                        flush=True,
                    )
                    continue

                if args.max_runs is not None and executed >= args.max_runs:
                    stop_all = True
                    break

                print(
                    f"[run {run_id}/{total}] {ds_name} {tag} seed={seed}",
                    flush=True,
                )
                exit_code, elapsed = run_notebook(
                    hparams_argv=hparams_argv,
                    seed=seed,
                    experiment_fingerprint=fingerprint,
                    upstream_cache_fingerprint=upstream_fingerprint,
                    run_id=run_id,
                    log_file=log_file,
                    dry_run=False,
                    discard_output=args.discard_output,
                )
                executed += 1
                # Validate new artifacts before writing the manifest; the existing manifest may describe an earlier run.
                ready = metrics_ready(out_subdir, pair_tag, run_args) and rulecosi_ready(
                    out_subdir, run_args
                )
                if exit_code == 0 and ready:
                    manifest_to_write = manifest
                    if fingerprint != manifest["fingerprint"]:
                        # Retain the fingerprint associated with the reused cache filename.
                        manifest_to_write = {**manifest, "fingerprint": fingerprint}
                    manifest_to_write = {
                        **manifest_to_write,
                        "runtime_observed": {
                            **dict(manifest_to_write.get("runtime_observed") or {}),
                            "upstream_cache_fingerprint": upstream_fingerprint,
                        },
                    }
                    write_reproducibility_manifest(out_subdir, run_args, manifest_to_write)
                if exit_code != 0 or not ready:
                    failed += 1
                    failures.append(f"{ds_name} {tag} seed={seed} log={log_file}")
                    print(
                        f"  FAIL exit={exit_code} metrics_ready={ready} "
                        f"elapsed={elapsed:.1f}s log={log_file}",
                        flush=True,
                    )
                    if exit_code == 0 and not ready and model_tag == "hdd_cdd_bpnn":
                        print(
                            f"  Notebook exited successfully, but completion files are missing from: {out_subdir}\n"
                            f"  Requested batch_size={run_args.get('--hdd_bpnn_batch_size', 1)} ; "
                            "Check the actual output directory and notebook output.",
                            flush=True,
                        )
                else:
                    print(f"  OK elapsed={elapsed:.1f}s", flush=True)

    print(
        f"\nFinished: total={total}, executed={executed}, skipped={skipped}, "
        f"failed={failed}, previewed={previewed}\n"
        f"Results directory: {fixed_args['--save_dir']}\n"
        f"Log directory: {LOG_DIR}",
        flush=True,
    )
    if failures:
        print("Failed runs:", flush=True)
        for line in failures:
            print(f"  {line}", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
