import ast
import json

import pytest
from pathlib import Path

from nodefield.utils.notebooks import configure_notebook


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_ROOT = PROJECT_ROOT / "notebooks"
SCRIPT_ROOT = PROJECT_ROOT / "src" / "nodefield" / "experiments" / "molecular"
MAINTAINED_NOTEBOOKS = [
    NOTEBOOK_ROOT / "artificial/01_train.ipynb",
    NOTEBOOK_ROOT / "artificial/04_reconstruct.ipynb",
    NOTEBOOK_ROOT / "artificial/03_evaluate_conditioning.ipynb",
    NOTEBOOK_ROOT / "molecular/04_generate.ipynb",
    NOTEBOOK_ROOT / "experiments/molecular/11_target_similarity.ipynb",
    NOTEBOOK_ROOT / "molecular/02_train_zinc.ipynb",
    NOTEBOOK_ROOT / "molecular/03_train_zinc_streaming.ipynb",
    NOTEBOOK_ROOT / "experiments/molecular/10_guidance_cycles.ipynb",
    NOTEBOOK_ROOT / "molecular/05_evaluate_feasibility.ipynb",
    NOTEBOOK_ROOT / "molecular/06_needle_in_haystack.ipynb",
    NOTEBOOK_ROOT / "experiments/molecular/22_tune_zinc.ipynb",
    NOTEBOOK_ROOT / "experiments/molecular/09_zinc_generation.ipynb",
    NOTEBOOK_ROOT / "artificial/02_generate.ipynb",
    NOTEBOOK_ROOT / "experiments/shared/01_node_order_equivariance.ipynb",
    NOTEBOOK_ROOT / "molecular/01_prepare_zinc.ipynb",
]


@pytest.mark.parametrize("folder", ["", "artificial", "molecular", "experiments/shared", "experiments/molecular"])
def test_configure_notebook_resolves_paths_from_notebooks_cwd(monkeypatch, folder):
    monkeypatch.chdir(NOTEBOOK_ROOT / folder)

    context = configure_notebook(require_nsppk=False, print_torch=False)

    assert context["REPO_ROOT"] == PROJECT_ROOT
    assert context["ARTIFACT_ROOT"] == PROJECT_ROOT / ".artifacts"
    assert context["DATA_ROOT"] == PROJECT_ROOT / ".artifacts" / "datasets"
    assert context["CHECKPOINT_ROOT"] == PROJECT_ROOT / ".artifacts" / "checkpoints" / "node_field"
    assert context["SAVED_GENERATOR_ROOT"] == PROJECT_ROOT / ".artifacts" / "saved_generators"


def test_maintained_notebooks_use_standardized_bootstrap_and_no_inline_path_probes():
    for notebook_path in MAINTAINED_NOTEBOOKS:
        notebook = json.loads(notebook_path.read_text())
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )
        assert "for _root in [Path.cwd(), *Path.cwd().parents]:" not in source
        assert "next(\n    candidate.resolve()" not in source
        assert "_repo_root = Path.cwd().resolve()" not in source
        assert "sys.path.insert(0" not in source
        assert "_notebook_bootstrap" not in source
        assert "from nodefield.utils.notebooks import configure_notebook" in source


def test_molecule_script_uses_same_config_and_helper_as_notebook():
    notebook = json.loads((NOTEBOOK_ROOT / "experiments/molecular/22_tune_zinc.ipynb").read_text())
    notebook_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    script_source = (SCRIPT_ROOT / "run_molecule_hyperparameter_optimization.py").read_text()

    assert "zinc_molecule_hyperparameter_optimization.yaml" in notebook_source
    assert "zinc_molecule_hyperparameter_optimization.yaml" in script_source
    assert "run_zinc_hyperparameter_optimization" in notebook_source
    assert "run_zinc_hyperparameter_optimization" in script_source


def test_maintained_notebooks_are_thin_and_use_named_feasibility_policies():
    legacy_terms = (
        "apply_feasibility_filtering",
        "use_feasibility_oracle",
        "feasibility_oracle_candidates_per_attempt",
    )
    for notebook_path in MAINTAINED_NOTEBOOKS:
        notebook = json.loads(notebook_path.read_text())
        code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
        source = "\n".join("".join(cell.get("source", [])) for cell in code_cells)
        assert all(term not in source for term in legacy_terms), notebook_path
        assert "from nodefield.utils.notebooks import configure_notebook" in source


def test_notebook_cells_have_valid_python_and_well_formed_saved_outputs():
    import nbformat
    for path in [NOTEBOOK_ROOT / "00_setup.ipynb", *MAINTAINED_NOTEBOOKS]:
        notebook = json.loads(path.read_text())
        nbformat.validate(nbformat.read(path, as_version=4))
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            # Validate the timed cell body too, rather than only IPython's wrapper string.
            python_source = "\n".join(
                line for line in source.splitlines() if not line.startswith(("%", "!"))
            )
            ast.parse(python_source, filename=f"{path}:cell-{index}")
            assert cell["execution_count"] is None or isinstance(cell["execution_count"], int)
            if notebook.get("metadata", {}).get("nodefield_run"):
                assert all(o.get("output_type") != "error" for o in cell["outputs"])


def test_notebook_filenames_follow_reading_order():
    for folder in [NOTEBOOK_ROOT, *(p for p in NOTEBOOK_ROOT.iterdir() if p.is_dir() and p.name != "datasets")]:
        paths=sorted(folder.glob("*.ipynb"))
        if not paths:
            continue
        start=0 if folder == NOTEBOOK_ROOT else 1
        assert [p.name[:3] for p in paths] == [f"{i:02d}_" for i in range(start,start+len(paths))]


def test_shared_molecule_summary_handles_empty_and_labeled_graphs(capsys):
    import networkx as nx
    from nodefield.experiments.molecular.inspection import label_counter, summarize_graphs

    graph = nx.Graph()
    graph.add_node(0, label="C")
    graph.add_node(1, label="O")
    graph.add_edge(0, 1, label="single")
    assert label_counter([graph]) == {"C": 1, "O": 1}
    assert label_counter([graph], "edge") == {"single": 1}
    summarize_graphs([graph], targets=[1], prefix="example")
    assert "2/2/2" in capsys.readouterr().out
    summarize_graphs([], prefix="empty")
    assert "empty: 0 graphs" in capsys.readouterr().out


def test_primary_molecular_training_keeps_validation_and_best_restoration():
    notebook = json.loads((NOTEBOOK_ROOT / "molecular/02_train_zinc.ipynb").read_text())
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"]=="code")
    tree = ast.parse(source)
    def names(call_name):
        return [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and (isinstance(node.func, ast.Name) and node.func.id == call_name
                     or isinstance(node.func, ast.Attribute) and node.func.attr == call_name)]
    def keys(call):
        return {kw.arg for kw in call.keywords}
    assert any({"validation_count", "validation_fraction"} <= keys(call)
               for call in names("molecular_corpus"))
    assert any({"patience", "validation_interval", "restore_best"} <= keys(call)
               for call in names("TrainingSettings"))
    assert any("validation_batches" in keys(call) for call in names("fit"))
    assert names("prepare_validation_batches")
    assert len(names("save")) == 1


def test_molecular_notebooks_enable_optional_boolean_feasibility():
    for name in ("02_train_zinc.ipynb", "04_generate.ipynb"):
        path = NOTEBOOK_ROOT/"molecular"/name
        notebook = json.loads(path.read_text())
        source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code")
        assert "USE_FEASIBILITY = True" in source
        if name.startswith("02"):
            assert "feasibility_examples=corpus.train() if USE_FEASIBILITY else None" in source
            assert "model.fit(" in source
            assert "use_feasibility=USE_FEASIBILITY" in source
            assert "study.fit_feasibility(" not in source
            assert "model.save(" in source
        else:
            assert "model.generate_samples(" in source
            assert "max_attempts=MAX_ATTEMPTS" in source
            assert "use_feasibility=USE_FEASIBILITY" in source
            assert "DEDUPLICATE = True" in source
            assert "deduplicate=DEDUPLICATE" in source
            assert "model.domain_adapter.ensure_feasibility" not in source


def test_select_device_prefers_available_accelerator(monkeypatch):
    import torch
    from nodefield.utils.notebooks import select_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert select_device() == "cpu"
    assert select_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="Metal"):
        select_device("mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert select_device() == "mps"
    assert select_device("mps") == "mps"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device() == "cuda"
    assert select_device("cpu") == "cpu"
