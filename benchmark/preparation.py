"""Shared inputs for the notebook's explicit baseline fit/predict/evaluate steps."""
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any


@dataclass
class PreparedBaseline:
    model: Any
    fit_seq: dict
    fit_temperature: Any
    model_test_seq: dict
    model_test_temperature: Any
    test_seq: dict
    test_temperature: Any
    protocol: str
    extra_columns: dict = field(default_factory=dict)
    extra_info: dict = field(default_factory=dict)


_BASELINE_MODULES = {
    "vanilla": "benchmark.vanilla.baseline",
    "recency_l48": "benchmark.recency_l48.baseline",
    "hdd_cdd_bpnn": "benchmark.hdd_cdd_bpnn.baseline",
}


def load_baseline_adapter(model_name):
    """Select model-specific preparation and export handling once per experiment."""
    return import_module(_BASELINE_MODULES[model_name])
