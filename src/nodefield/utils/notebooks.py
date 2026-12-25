"""Notebook bootstrap helpers exposed through the installed package."""

from __future__ import annotations

from contextlib import contextmanager
import sys
import warnings
from pathlib import Path

try:
    from abstractgraph_graphicalizer.chem import download_zinc_dataset as _chem_download_zinc_dataset
except ModuleNotFoundError:  # pragma: no cover - depends on optional chemistry extra
    _chem_download_zinc_dataset = None

from nodefield.utils.runtime_paths import (
    resolve_repo_root, resolve_artifact_root, resolve_data_root,
)


def find_repo_root() -> Path:
    return resolve_repo_root()


def import_nsppk():
    """Use the installed, pinned research kernel."""
    import nsppk
    return nsppk.NSPPK,nsppk.NodeNSPPK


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

    repo_root = find_repo_root()
    if require_nsppk:
        try:
            import_nsppk()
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


def download_zinc_dataset(dataset_dir: str | Path, filename: str | None = None) -> Path:
    """Return a ZINC CSV path, defaulting to the external downloader for the canonical file.

    When ``filename`` is provided, this helper returns ``dataset_dir / filename`` and requires
    that the file already exists. This keeps notebook workflows repo-local while still allowing
    alternate filtered copies such as ``zinc_18.csv``.
    """
    dataset_path = Path(dataset_dir).expanduser()
    dataset_path.mkdir(parents=True, exist_ok=True)
    if filename is None:
        if _chem_download_zinc_dataset is None:
            raise ModuleNotFoundError(
                "download_zinc_dataset requires the optional chemistry extra. "
                "Install nodefield[chem] or nodefield[full]."
            )
        return Path(_chem_download_zinc_dataset(dataset_path))
    requested_path = dataset_path / str(filename)
    if not requested_path.is_file():
        raise FileNotFoundError(f"Requested ZINC dataset file does not exist: {requested_path}")
    return requested_path


__all__ = [
    "configure_notebook",
    "select_device",
    "download_zinc_dataset",
    "find_repo_root",
    "import_nsppk",
]


@contextmanager
def filter_highs_output():
    """Hide the native HiGHS debug print during a notebook generation call."""
    import ctypes
    import os
    import tempfile

    # HiGHS writes directly to C stdout, bypassing Python's warning filters.
    flush = ctypes.CDLL(None).fflush
    noise = b"HighsMipSolverData::transformNewIntegerFeasibleSolution tmpSolver.run();"
    with tempfile.TemporaryFile() as output:
        flush(None)
        saved = os.dup(1)
        try:
            os.dup2(output.fileno(), 1)
            yield
        finally:
            flush(None)
            os.dup2(saved, 1)
            os.close(saved)
            output.seek(0)
            for line in output:
                if line.strip() != noise:
                    os.write(1, line)
