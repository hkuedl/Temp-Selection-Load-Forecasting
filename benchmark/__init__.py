"""Independent forecasting baselines; shared R/U backbones live in ``model``."""

from ._compat import MODEL_NAMES, install_legacy_imports

# Existing joblib/pickle artifacts contain module paths from before the move.
# Register lazy aliases so importing this package does not import training code.
install_legacy_imports()

__all__ = ["MODEL_NAMES"]
