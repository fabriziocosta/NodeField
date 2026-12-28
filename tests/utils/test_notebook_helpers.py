import ast
import json

import pytest
from pathlib import Path

from nodefield_notebooks.bootstrap import configure_notebook


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_ROOT = PROJECT_ROOT / "notebooks"
MAINTAINED_NOTEBOOKS = [
    NOTEBOOK_ROOT / "01_train_mol.ipynb",
    NOTEBOOK_ROOT / "02_generate_mol.ipynb",
    NOTEBOOK_ROOT / "03_train_artificial.ipynb",
    NOTEBOOK_ROOT / "04_generate_artificial.ipynb",
    NOTEBOOK_ROOT / "05_needle_in_haystack.ipynb",
]
EXPERIMENT_NOTEBOOKS = [NOTEBOOK_ROOT / "experiments" / "01_error_sources.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "02_reconstruction_supervision.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "03_conditional_flow.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "04_conditional_flow_prior.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "05_flow_refinements.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "06_anchored_flow.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "07_flow_temperature.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "08_flow_condition_disjoint.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "09_flow_head_adaptation.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "10_flow_sampling.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "11_embedding_dimension.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "12_feasibility_representation.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "13_abstract_graph_anchors.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "14_learning_curve.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "15_shortest_path_unions.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "16_conditioning_fidelity.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "17_graph_condition_quality.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "18_quality_scaling.ipynb",
                        NOTEBOOK_ROOT / "experiments" / "19_component_ablation.ipynb"]


@pytest.mark.parametrize("folder", ["", "src", "src/nodefield_notebooks", "experiments"])
def test_configure_notebook_resolves_paths_from_notebooks_cwd(monkeypatch, folder):
    monkeypatch.chdir(NOTEBOOK_ROOT / folder)

    context = configure_notebook(require_nsppk=False, print_torch=False)

    assert context["REPO_ROOT"] == PROJECT_ROOT
    assert context["ARTIFACT_ROOT"] == PROJECT_ROOT / ".artifacts"
    assert context["DATA_ROOT"] == PROJECT_ROOT / ".artifacts" / "datasets"
    assert context["RUN_ROOT"] == PROJECT_ROOT / ".artifacts" / "runs"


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
        assert source.count("sys.path.insert(0") == 1
        assert "_notebook_bootstrap" not in source
        assert "from nodefield_notebooks.bootstrap import configure_notebook" in source


def test_retired_generator_notebooks_are_absent():
    assert sorted((NOTEBOOK_ROOT / "experiments").rglob("*.ipynb")) == EXPERIMENT_NOTEBOOKS
    assert not (NOTEBOOK_ROOT / "archive").exists()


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
        assert "from nodefield_notebooks.bootstrap import configure_notebook" in source


def test_notebook_cells_have_valid_python_and_well_formed_saved_outputs():
    import nbformat
    for path in MAINTAINED_NOTEBOOKS + EXPERIMENT_NOTEBOOKS:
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
    active = sorted(p for p in NOTEBOOK_ROOT.rglob("*.ipynb")
                    if "archive" not in p.relative_to(NOTEBOOK_ROOT).parts)
    assert active == MAINTAINED_NOTEBOOKS + EXPERIMENT_NOTEBOOKS
    assert [p.name[:3] for p in MAINTAINED_NOTEBOOKS] == [f"{i:02d}_" for i in range(1, 6)]
    assert not (NOTEBOOK_ROOT / "archive").exists()


def test_primary_molecular_training_keeps_validation_and_best_restoration():
    notebook = json.loads((NOTEBOOK_ROOT / "01_train_mol.ipynb").read_text())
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
    for name in ("01_train_mol.ipynb", "02_generate_mol.ipynb"):
        path = NOTEBOOK_ROOT/name
        notebook = json.loads(path.read_text())
        source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code")
        assert "USE_FEASIBILITY = True" in source
        if name.startswith("01"):
            assert "feasibility_examples=positive_corpus.train() if fit_support and model.feasibility_estimator is None else None" in source
            assert "augment_training=AUGMENT_TRAINING" in source
            assert "positive_corpus = corpus" in source
            assert "LEARN_FEASIBILITY = True" in source
            assert "feasibility_learning=FeasibilityLearningSettings(" in source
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
    from nodefield_notebooks.bootstrap import select_device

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


def test_artificial_training_enables_interleaved_feasibility_without_hiding_failures():
    notebook = json.loads((NOTEBOOK_ROOT/"03_train_artificial.ipynb").read_text())
    source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code")
    assert "LEARN_FEASIBILITY = True" in source
    assert "feasibility_learning=FeasibilityLearningSettings(" in source
    assert "feasibility_examples=positive_corpus.train() if fit_support and model.feasibility_estimator is None else None" in source
    assert "augment_training=AUGMENT_TRAINING" in source
    assert "positive_corpus = real_corpus" in source
    assert "augmented_artificial_corpus(real_corpus" in source
    # Training and generation are separate notebooks. Preserve the unfiltered
    # training/validation setting without requiring a demonstration generation
    # cell (which may be removed or moved to notebook 02).
    tree = ast.parse(source)
    assert any(isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "USE_FEASIBILITY"
                       for target in node.targets)
               and isinstance(node.value, ast.Constant) and node.value.value is False
               for node in ast.walk(tree))
    fits = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr == "fit"
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "model"]
    assert fits and any(kw.arg == "validation_batches" for call in fits for kw in call.keywords)
    for call in ast.walk(tree):
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "generate" and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "model"):
            flag = next((kw.value for kw in call.keywords if kw.arg == "use_feasibility"), None)
            assert flag is None or (isinstance(flag, ast.Constant) and flag.value is False)


def test_molecular_training_notebooks_preview_training_before_fit():
    for name in ("01_train_mol.ipynb",):
        notebook = json.loads((NOTEBOOK_ROOT/name).read_text())
        sources = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"]
        # The display size is an editable notebook parameter, not an API invariant.
        def previews_training(source):
            for call in ast.walk(ast.parse(source)):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id in ("show_molecular_training", "PREVIEW") and call.args):
                    if ast.unparse(call.args[0]) == "corpus.train()":
                        return True
            return False
        previews = [i for i, source in enumerate(sources) if previews_training(source)]
        assert previews, f"Missing actual training graph preview in {name}"
        preview = previews[0]
        setup = next(i for i,s in enumerate(sources) if "corpus = molecular_corpus(" in s)
        fit = next(i for i,s in enumerate(sources) if "model.fit(" in s or "run_experiment(study" in s)
        assert setup < preview < fit


def test_molecular_preview_draws_two_rows_without_materializing_corpus():
    pytest.importorskip("rdkit")
    from io import BytesIO
    from PIL import Image
    from rdkit import Chem
    from nodefield.domains.molecular.adapter import case_from_mol
    from nodefield_notebooks.reporting import show_molecular_training

    case = case_from_mol(Chem.MolFromSmiles("CCCCCO"))
    seen = []
    def stream():
        for i in range(30):
            seen.append(i)
            yield case
    grid = show_molecular_training(stream())
    if isinstance(grid, bytes):
        grid = Image.open(BytesIO(grid))
    elif hasattr(grid, "data"):
        grid = Image.open(BytesIO(grid.data))
    assert grid.size == (7 * 230, 2 * 175)
    assert len(seen) == 14
    assert show_molecular_training(iter([])) is None


@pytest.mark.parametrize("n_cols, size", [(1, (260, 4 * 210)), (2, (2 * 260, 2 * 210)), (7, (4 * 260, 210))])
def test_conditioned_molecule_grid_columns(n_cols, size):
    pytest.importorskip("rdkit")
    from io import BytesIO
    from PIL import Image
    from nodefield_notebooks.reporting import show_conditioned_molecules

    metrics = {"reference_smiles": "CCO", "reference_nodes": 3, "rows": [
        {"smiles": "CCC", "query": 0, "relative_l2": 0.25, "valid": True},
        {"smiles": "CCN", "query": 1, "relative_l2": 0.30, "valid": True},
        {"smiles": None, "query": 2, "valid": False},
    ]}
    grid = show_conditioned_molecules(metrics, n_cols=n_cols)
    if isinstance(grid, bytes):
        grid = Image.open(BytesIO(grid))
    elif hasattr(grid, "data"):
        grid = Image.open(BytesIO(grid.data))
    assert grid.size == size
    with pytest.raises(ValueError, match="n_cols"):
        show_conditioned_molecules(metrics, n_cols=0)


def test_generation_notebooks_expose_optional_local_repair():
    for name in ("04_generate_artificial.ipynb", "02_generate_mol.ipynb"):
        notebook = json.loads((NOTEBOOK_ROOT/name).read_text())
        source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
        tree = ast.parse(source)
        # A notebook is an interactive configuration: either Boolean setting
        # is valid. Check that the choice reaches generation and gates repair.
        assert any(isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "USE_FEASIBILITY" for t in node.targets)
                   and isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool)
                   for node in ast.walk(tree))
        assert any(isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "FEASIBILITY_REPAIR_BUDGET" for t in node.targets)
                   and isinstance(node.value, ast.Constant) and node.value.value > 0
                   for node in ast.walk(tree))
        assert any(isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "CONDITIONING_REFINEMENT_BUDGET" for t in node.targets)
                   and isinstance(node.value, ast.Constant) and node.value.value > 0
                   for node in ast.walk(tree))
        if name == "02_generate_mol.ipynb":
            assert "model.use_generic_decoder()" not in source
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and ast.unparse(node.func) == "model.generate_samples"]
        assert calls
        for call in calls:
            kwargs = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
            assert kwargs["use_feasibility"] == "USE_FEASIBILITY"
            assert kwargs["feasibility_repair_budget"] == (
                "FEASIBILITY_REPAIR_BUDGET if USE_FEASIBILITY else 0"
            )
            assert kwargs["conditioning_refinement_budget"] == (
                "CONDITIONING_REFINEMENT_BUDGET if REFINE_CONDITIONING else 0"
            )


def test_report_draws_invalid_graph_with_independent_feasibility_status():
    pytest.importorskip("rdkit")
    from nodefield_notebooks.reporting import _molecule_for_report, show_conditioned_molecules
    row = {"query": 0, "valid": False, "smiles": None, "relative_l2": .3,
           "violations": 0, "nodes": [[0, {"label": "O"}],
           *[[i, {"label": "C"}] for i in range(1, 4)]],
           "edges": [[0, i, {"label": "single"}] for i in range(1, 4)]}
    assert _molecule_for_report(row).GetNumAtoms() == 4
    assert show_conditioned_molecules({"reference_smiles": "CCO", "reference_nodes": 3,
                                       "rows": [row]}, n_cols=2) is not None


def test_shared_notebooks_differ_only_in_config_and_data_cells():
    def cells(name):
        return ["".join(c["source"]) for c in json.loads((NOTEBOOK_ROOT/name).read_text())["cells"]
                if c["cell_type"] == "code"]
    a, m = cells("03_train_artificial.ipynb"), cells("01_train_mol.ipynb")
    assert len(a) == len(m) == 8
    # bootstrap, data preview, construction, fitting and saving are identical
    for i in (0, 2, 5, 6, 7):
        assert a[i] == m[i]
    for source in (a[3], m[3]):
        for name in ("CONDITION_PROVIDER", "NODE_REPRESENTATION", "CONTEXT_RECONSTRUCTION",
                     "NODE_DECOMPOSITION", "FEASIBILITY_DECOMPOSITIONS", "SUPPLIED_COUNTS"):
            assert name in source
    a, m = cells("04_generate_artificial.ipynb"), cells("02_generate_mol.ipynb")
    assert len(a) == len(m) == 6
    for i in (0, 2, 5):
        assert a[i] == m[i]


def test_needle_notebook_uses_public_oracle_api():
    notebook = json.loads((NOTEBOOK_ROOT / "05_needle_in_haystack.ipynb").read_text())
    source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    assert "NodeField.load(" in source
    assert "model.optimize(" in source
    assert "seed_scores=" in source
    assert "budget=NEEDLE_BUDGET" in source
    assert "problem.removed[0].distance" in source
    assert "nx.is_isomorphic(" in source


def test_artificial_generation_resamples_condition_without_fixed_seed():
    from nodefield_notebooks.artificial_data import sample_artificial_condition
    import numpy as np
    manifest = {"dataset": {"heldout_classes": [[3, 2, 2, 1], [4, 2, 2, 1]]}}
    _, previous = sample_artificial_condition(None, manifest, seed=17)
    _, following = sample_artificial_condition(None, manifest, previous_condition=previous)
    assert not np.array_equal(previous, following)
    _, fixed = sample_artificial_condition(None, manifest, seed=17, previous_condition=previous)
    np.testing.assert_array_equal(fixed, previous)


def test_artificial_preview_separates_pristine_and_perturbed(monkeypatch):
    from nodefield_notebooks import reporting
    from nodefield_notebooks.artificial_data import artificial_corpus
    from nodefield_notebooks.artificial_quality import augmented_artificial_corpus

    original=artificial_corpus("custom",train_per_class=20,split="instance-disjoint",
        cycle_sizes=[3,4],path_lengths=[2],branching_factors=[3],branch_lengths=[2],num_cycles=[1])
    mixed=augmented_artificial_corpus(original,degraded_to_pristine=3,seed=19)
    read=[]
    def stream():
        for graph in mixed.train():
            read.append(graph)
            yield graph
    monkeypatch.setattr(reporting,"_render_artificial",lambda graphs,titles,**kwargs:(graphs,titles,kwargs))
    graphs,titles,kwargs=reporting.show_artificial_training(stream(),limit=14,n_cols=7,separate_degraded=True)
    assert len(graphs)==28
    assert all("training_condition" in graph.graph for graph in graphs[:14])
    assert all("training_condition" not in graph.graph for graph in graphs[14:])
    assert all("Pristine" in title for title in titles[:14])
    assert all("Shape quality" in title for title in titles[14:])
    assert kwargs["n_cols"]==7 and len(read)<=56
