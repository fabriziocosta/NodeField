"""Shared path and local-workspace resolution helpers."""

from __future__ import annotations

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


def resolve_data_root(repo_root: str | Path | None = None) -> Path:
    return resolve_repo_root(repo_root) / ".artifacts" / "datasets"
