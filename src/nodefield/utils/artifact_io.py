"""Load trusted research artifacts from the current or historical layout.

Pickle and joblib payloads can execute Python code. Load only trusted files.
Historical class names are resolved only during deserialization.
"""

from __future__ import annotations

import importlib
from importlib.abc import MetaPathFinder, Loader
from importlib.util import spec_from_loader
import pickle
import sys
import threading
from types import ModuleType
from typing import BinaryIO, Any

from nodefield.utils.archive_migrations import LEGACY_MODULES


def migrated_module(module: str) -> str:
    if module.startswith("joblib.externals.cloudpickle"):
        return module.removeprefix("joblib.externals.")
    if module == "scripts":
        return "nodefield.experiments"
    if module.startswith("scripts."):
        module = "conditional_node_field_graph_generator.experiments." + module.removeprefix(
            "scripts."
        )
    return LEGACY_MODULES.get(module, module)


class _ArchivedArtifactUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        return super().find_class(migrated_module(module), name)


def load_trusted_artifact(file: BinaryIO) -> Any:
    return _ArchivedArtifactUnpickler(file).load()


def load_trusted_dill(file: BinaryIO) -> Any:
    import dill

    class ArchivedDillUnpickler(dill.Unpickler):
        def find_class(self, module, name):
            return super().find_class(migrated_module(module), name)

    return ArchivedDillUnpickler(file).load()


class _HistoricalImportFinder(MetaPathFinder, Loader):
    """Temporary proxy modules for joblib's NumPy-aware unpickler.

    Do not alias modules in the normal import path. Each proxy forwards old
    class lookups to their canonical new definitions and is removed after load.
    """

    def __init__(self):
        self.created = set()

    def find_spec(self, fullname, path=None, target=None):
        new = migrated_module(fullname)
        if new == fullname:
            return None
        is_package = any(k.startswith(fullname + ".") for k in LEGACY_MODULES) or fullname in (
            "scripts",
            "conditional_node_field_graph_generator",
        )
        return spec_from_loader(fullname, self, is_package=is_package)

    def create_module(self, spec):
        return ModuleType(spec.name)

    def exec_module(self, module):
        canonical = importlib.import_module(migrated_module(module.__name__))
        module.__getattr__ = lambda name: getattr(canonical, name)
        self.created.add(module.__name__)


_archive_lock = threading.RLock()


def load_trusted_joblib(path: Any, **kwargs) -> Any:
    import joblib

    with _archive_lock:
        finder = _HistoricalImportFinder()
        sys.meta_path.insert(0, finder)
        try:
            return joblib.load(path, **kwargs)
        finally:
            sys.meta_path.remove(finder)
            for name in sorted(finder.created, key=len, reverse=True):
                sys.modules.pop(name, None)
