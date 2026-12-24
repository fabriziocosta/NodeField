"""Shared path and local-workspace resolution helpers."""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime
from pathlib import Path


def _resolve_start_path(start: str | Path | None = None) -> Path:
    return Path.cwd().resolve() if start is None else Path(start).expanduser().resolve()


def resolve_repo_root(start: str | Path | None = None) -> Path:
    """Locate the NodeField repo root from the provided starting path."""
    start_path = _resolve_start_path(start)
    search_roots = [start_path, *start_path.parents] if start_path.is_dir() else [start_path.parent, *start_path.parent.parents]
    for root in search_roots:
        if (root / "src" / "nodefield").exists():
            return root.resolve()
    raise ModuleNotFoundError(
        "Could not locate the NodeField repo root from the provided path."
    )


def resolve_artifact_root(
    artifact_root: str | Path | None = None,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    if artifact_root is not None:
        root = Path(artifact_root).expanduser()
        if not root.is_absolute():
            root = resolve_repo_root(repo_root) / root
        root = root.resolve()
    else:
        root = resolve_repo_root(repo_root) / ".artifacts"
    root.mkdir(parents=True, exist_ok=True)
    return root


def make_timestamped_run_dir(
    root: str | Path,
    prefix: str,
    *,
    now: datetime | None = None,
    short_id: str | None = None,
    create: bool = True,
) -> Path:
    """Create ``<root>/<prefix>_YYYYMMDD_HHMMSS_<shortid>`` and return it."""
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    token = short_id or uuid.uuid4().hex[:6]
    run_dir = Path(root).expanduser().resolve() / f"{prefix}_{timestamp}_{token}"
    if create:
        run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def resolve_data_root(repo_root: str | Path | None = None) -> Path:
    return resolve_repo_root(repo_root) / ".artifacts" / "datasets"


def resolve_checkpoint_root(
    checkpoint_root: str | Path | None = None,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    if checkpoint_root is not None:
        root = Path(checkpoint_root).expanduser().resolve()
    else:
        root = resolve_artifact_root(repo_root=repo_root) / "checkpoints" / "node_field"
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_saved_generator_dir(
    model_dir: str | Path | None = None,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    if model_dir is not None:
        root = Path(model_dir).expanduser().resolve()
    else:
        root = resolve_artifact_root(repo_root=repo_root) / "saved_generators"
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_pubchem_data_root(
    pubchem_dir: str | Path | None = None,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    if pubchem_dir is not None:
        return Path(pubchem_dir).expanduser().resolve()
    env_path = os.environ.get("PUBCHEM_DATA_DIR")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return resolve_data_root(repo_root=repo_root) / "PUBCHEM"


def resolve_zinc_data_root(
    dataset_dir: str | Path | None = None,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    if dataset_dir is not None:
        return Path(dataset_dir).expanduser().resolve()
    return resolve_data_root(repo_root=repo_root) / "zinc"
