"""Lazy import aliases for model/config objects stored in existing caches.

New code imports ``benchmark.<name>.model/config/data/baseline``. References
from both earlier layouts resolve to those same modules, without duplicated
classes or eagerly importing optional dependencies for every baseline.
"""

import importlib
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_loader
import sys


MODEL_NAMES = frozenset({
    "vanilla", "recency_l48", "hdd_cdd_bpnn", "dflnet", "fnn_spline", "tft",
})

# Compatibility is limited to retained models. Deleted algorithms have no alias.
_RENAMED = {"hongtao": "vanilla", "dflnet_t": "dflnet", "tft_direct24": "tft"}
_ROOT_MODULES = {
    "hdd_bpnn_baseline": "benchmark.hdd_cdd_bpnn.baseline",
    "recency_l48_baseline": "benchmark.recency_l48.baseline",
}
for _old, _new in {**{n: n for n in ("dflnet", "fnn_spline", "tft")},
                   "dflnet_t": "dflnet", "tft_direct24": "tft"}.items():
    for _part in ("baseline", "config", "data"):
        _ROOT_MODULES[f"{_old}_{_part}"] = f"benchmark.{_new}.{_part}"

LEGACY_MODULES = dict(_ROOT_MODULES)
LEGACY_MODULES.update({f"benchmark.{name}": target for name, target in _ROOT_MODULES.items()})
for _old, _new in {**{n: n for n in MODEL_NAMES}, **_RENAMED}.items():
    LEGACY_MODULES[f"model.{_old}"] = f"benchmark.{_new}.model"
    LEGACY_MODULES[f"benchmark.models.{_old}"] = f"benchmark.{_new}.model"
    LEGACY_MODULES[_old] = f"benchmark.{_new}.model"
for _old, _new in _RENAMED.items():
    for _part in (("model",) if _new == "vanilla" else ("model", "baseline", "config", "data")):
        LEGACY_MODULES[f"benchmark.{_old}.{_part}"] = f"benchmark.{_new}.{_part}"


class _LegacyLoader(Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        self._canonical_spec = module.__spec__
        return module

    def exec_module(self, module):
        # The canonical import has already executed the module. Restore its
        # canonical spec after importlib attached the legacy alias's spec.
        module.__spec__ = self._canonical_spec


class _LegacyFinder(MetaPathFinder):
    _benchmark_legacy_aliases = True

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "benchmark.models" or fullname in {f"benchmark.{n}" for n in _RENAMED}:
            # Virtual package for old pickle/import paths; no obsolete models/
            # directory or duplicate source files are needed in the new layout.
            return spec_from_loader(fullname, loader=None, is_package=True)
        canonical = LEGACY_MODULES.get(fullname)
        if canonical is None:
            return None
        return spec_from_loader(fullname, _LegacyLoader(canonical))


def install_legacy_imports():
    """Install once; aliases are limited to this project's moved modules."""
    if not any(getattr(finder, "_benchmark_legacy_aliases", False)
               for finder in sys.meta_path):
        sys.meta_path.append(_LegacyFinder())
