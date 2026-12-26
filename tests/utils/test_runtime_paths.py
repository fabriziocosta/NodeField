from pathlib import Path

from nodefield_notebooks.paths import (
    resolve_artifact_root,
    resolve_data_root,
    resolve_repo_root,
)


def test_runtime_paths_resolve_repo_and_artifact_roots_from_nested_start():
    start = Path(__file__).resolve().parent

    repo_root = resolve_repo_root(start)
    artifact_root = resolve_artifact_root(repo_root=repo_root)

    assert repo_root == Path(__file__).resolve().parents[2]
    assert artifact_root == repo_root / ".artifacts"
    assert resolve_data_root(repo_root=repo_root) == repo_root / ".artifacts" / "datasets"
