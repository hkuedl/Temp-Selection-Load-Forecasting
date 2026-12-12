"""Forecasting backbones and discriminators; standalone baselines live in benchmark."""

# Allow existing caches referencing model.hongtao, model.dflnet_t, etc. to load.
from benchmark._compat import install_legacy_imports

install_legacy_imports()
