"""Lazy aliases for rule objects saved before the package reorganization."""

import importlib
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_loader
import sys

_MODULES = frozenset({
    "rulecosi_pipeline", "rulecosi_gating", "sequence_consistent_rulecosi",
    "utility_aware_rulecosi", "performance_constrained_rulecosi",
})


class _LegacyLoader(Loader):
    def __init__(self, name):
        self.name = name

    def create_module(self, spec):
        module = importlib.import_module(f"rule_extraction.{self.name}")
        self.canonical_spec = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self.canonical_spec


class _LegacyFinder(MetaPathFinder):
    _rule_extraction_aliases = True

    def find_spec(self, fullname, path=None, target=None):
        if fullname in _MODULES:
            return spec_from_loader(fullname, _LegacyLoader(fullname))
        return None


def install_legacy_imports():
    if not any(getattr(finder, "_rule_extraction_aliases", False) for finder in sys.meta_path):
        sys.meta_path.append(_LegacyFinder())
