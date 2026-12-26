"""Notebook bootstrap helpers."""

from __future__ import annotations

import warnings
from pathlib import Path

from nodefield.utils.highs_output import filter_highs_output
from .paths import (
    resolve_repo_root, resolve_artifact_root, resolve_data_root,
)


def select_device(device: str = "auto") -> str:
    """Select CUDA or Apple Metal when available, otherwise CPU.

    An explicit device is respected; unavailable accelerators raise rather
    than silently changing the requested execution mode.
    """
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    selected = torch.device(device)
    if selected.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple Metal (MPS) is not available")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    return str(selected)


def configure_notebook(*, require_nsppk: bool = False, print_torch: bool = True) -> dict[str, Path]:
    """Resolve local paths, silence noisy warnings, and optionally expose NSPPK."""
    warnings.filterwarnings(
        "ignore",
        message=r"`isinstance\(treespec, LeafSpec\)` is deprecated.*",
        category=Warning,
    )

    repo_root = resolve_repo_root()
    if require_nsppk:
        try:
            from nsppk import NSPPK, NodeNSPPK  # validate installed research kernel
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Install the research dependencies from requirements/research.txt."
            ) from exc

    if print_torch:
        import torch

        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        print(f"Metal (MPS) available: {torch.backends.mps.is_available()}")

    artifact_root = resolve_artifact_root(repo_root=repo_root)
    context: dict[str, Path] = {
        "REPO_ROOT": repo_root,
        "ARTIFACT_ROOT": artifact_root,
        "DATA_ROOT": resolve_data_root(repo_root=repo_root),
        "RUN_ROOT": artifact_root / "runs",
    }
    return context
