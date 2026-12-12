"""Load forecasting and discriminator classes from their project modules."""

import importlib
import sys
from typing import Any, Dict, Tuple, Type

from benchmark import MODEL_NAMES as _BENCHMARK_MODELS

_MODEL_PACKAGE = "model"


def _model_module_path(module_name: str) -> str:
    if module_name in _BENCHMARK_MODELS:
        return f"benchmark.{module_name}.model"
    return f"{_MODEL_PACKAGE}.{module_name}"


def _import_project_model(module_name: str):
    """Register legacy top-level module aliases for existing pickled models."""
    full_name = _model_module_path(module_name)
    module = importlib.import_module(full_name)
    sys.modules.setdefault(module_name, module)
    return module


def load_model_classes(model_name: str) -> Tuple[Type[Any], Type[Any]]:
    """Load backbones from model/ and independent baselines from benchmark/<name>/model.py."""
    module_name = model_name
    module = _import_project_model(module_name)

    return module.RestrictedModel, module.UnrestrictedModel


def is_unrestricted_model(model: Any) -> bool:
    """Identify models with a temperature gradient or a separate temperature input."""
    if hasattr(model, "temp_gradient") and callable(getattr(model, "temp_gradient")):
        return True
    return hasattr(model, "flatten_base") and callable(getattr(model, "flatten_base"))


def forecast_model_backend(model_or_name: Any) -> str:
    if isinstance(model_or_name, str):
        name = model_or_name.lower()
        if name in ('vanilla', 'recency_l48', 'hdd_cdd_bpnn'):
            return "sklearn"
        return "torch"
    return getattr(model_or_name, "BACKEND", "torch")


def build_forecast_model_kw(model_name: str, args: Any) -> Dict[str, Any]:
    """Use each model's native architecture parameters without mapping across model types."""
    name = model_name.lower()
    if name in ('vanilla', 'recency_l48', 'hdd_cdd_bpnn'):
        # Independent statistical baselines do not use R/U architecture parameters.
        return {}
    if name == "dflnet":
        from benchmark.dflnet.config import config_from_args
        c = config_from_args(args)
        return dict(input_length=c.input_length, max_lag=c.max_lag,
                    hidden_dim=c.hidden_dim, output_length=c.output_length)
    if name in ("mlp", "lstm", "cnn", "transformer"):
        return dict(
            hidden_size=int(args.hidden_size),
            encoder_layers=int(args.encoder_layers),
            decoder_layers=int(args.decoder_layers),
            dropout=float(args.dropout),
        )
    if name == "nbeatsx":
        return dict(
            hidden_size=int(args.nbeats_hidden_size),
            num_layers=int(args.nbeats_num_layers),
            n_blocks_per_stack=int(args.nbeats_n_blocks),
            dropout=float(args.nbeats_dropout),
            n_harmonics=int(args.nbeats_n_harmonics),
            n_polynomials=int(args.nbeats_n_polynomials),
            shared_weights=bool(args.nbeats_shared_weights),
            activation=str(args.nbeats_activation),
        )
    raise ValueError(f"未知预测模型 {model_name!r}，无法构建 model_kw")


def forecast_hy_setting(model_name: str, args: Any) -> str:
    name = model_name.lower()
    if name == "dflnet":
        from benchmark.dflnet.config import dflnet_setting
        return dflnet_setting(args)
    if name == "hdd_cdd_bpnn":
        return (f"hdd_cdd_bpnn_h18_c24_55x55_e{getattr(args, 'hdd_bpnn_epochs', 1000)}_v1"
                + (f"_batch{args.hdd_bpnn_batch_size}" if getattr(args, "hdd_bpnn_batch_size", 1) != 1 else ""))
    if name == "recency_l48":
        return "recency_causal_h4d2_l48_ols_v1"
    if name == "vanilla":
        return "vanilla_ols_v1"
    if name in ("mlp", "lstm", "cnn", "transformer"):
        return (
            f"{name}_h{args.hidden_size}b{args.batch_size}lr{args.lr}"
            f"e{args.encoder_layers}d{args.decoder_layers}do{args.dropout:g}"
        )
    if name == "nbeatsx":
        return (
            f"nbeatsx_h{args.nbeats_hidden_size}l{args.nbeats_num_layers}"
            f"nb{args.nbeats_n_blocks}do{args.nbeats_dropout:g}"
            f"lr{args.lr}b{args.batch_size}"
        )
    return name


_DISCRIMINATOR_MODULE_ALIASES = {
    "xgboost": "discriminator_xgboost",
    "random_forest": "discriminator_random_forest",
    "rf": "discriminator_random_forest",
}


def load_discriminator_class(discriminator_name: str):
    """Resolve project discriminator modules without colliding with third-party package names."""
    module_name = _DISCRIMINATOR_MODULE_ALIASES[discriminator_name.lower()]
    module = _import_project_model(module_name)

    return module.DiscriminatorModel


def load_standalone_model_class(model_name):
    """Independent neural benchmark, without a fabricated restricted/U pair."""
    if model_name.lower() == 'tft':
        return _import_project_model('tft').TFTDirect24
    if model_name.lower() == 'fnn_spline':
        return _import_project_model('fnn_spline').FNNSpline
    if model_name.lower() == 'dflnet':
        return _import_project_model('dflnet').DflNetT
    raise ValueError(f'Unknown standalone neural model: {model_name}')
