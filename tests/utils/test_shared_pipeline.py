"""Cross-domain joint-field API and current-checkpoint loading contracts."""

import io
import pickle
import numpy as np
from nodefield.utils.artifact_io import load_trusted_artifact
from nodefield.study.smoke import run_smoke
from nodefield.domains.molecular.adapter import MoleculeCase


def test_public_fit_generate_in_both_domains_without_artifacts():
    result = run_smoke()
    assert len(result["artificial"]) == len(result["molecular"]) == 2
    assert all(
        np.isfinite(r["loss"])
        for key in ("artificial_losses", "molecular_losses")
        for r in result[key]
    )


def test_current_joint_checkpoint_feasibility_relocation():
    from nodefield.domains.molecular.feasibility import MolecularFeasibilityEstimator
    payload = b"cnodefield.experiments.shared.workflows\nFeasibilityEstimator\n."
    assert load_trusted_artifact(io.BytesIO(payload)) is MolecularFeasibilityEstimator


def test_trusted_archive_new_pickle_roundtrip():
    value = MoleculeCase("C", np.array([0]), np.zeros((1, 1)))
    restored = load_trusted_artifact(io.BytesIO(pickle.dumps(value)))
    assert type(restored) is MoleculeCase and restored.smiles == "C"


def test_retired_generator_is_not_loaded():
    import pytest
    payload=b"cnodefield.generation.mixture_initialized_field\nMixtureInitializedField\n."
    with pytest.raises(ModuleNotFoundError):
        load_trusted_artifact(io.BytesIO(payload))


def test_experimental_result_cache_relocation():
    from nodefield import ExperimentalLearningSettings, ExperimentalExample, ExperimentalRound, ExperimentalLearningResult

    for old, new in (
        ("ReflectionSettings", ExperimentalLearningSettings),
        ("ReflectionExample", ExperimentalExample),
        ("ReflectionRound", ExperimentalRound),
        ("ReflectionResult", ExperimentalLearningResult),
    ):
        payload = f"cnodefield.training.reflection_types\n{old}\n.".encode()
        assert load_trusted_artifact(io.BytesIO(payload)) is new
    cached = ExperimentalLearningResult((), (), ())
    assert load_trusted_artifact(io.BytesIO(pickle.dumps(cached))) == cached


def test_trusted_legacy_domain_decoder_and_planner_relocations():
    from nodefield.compat.molecular_decoder import MolecularDecoder
    from nodefield.compat.artificial_planner import ArtificialRequestPlanner
    from nodefield.compat.molecular_study import MolecularStudy
    from nodefield.compat.artificial_study import ArtificialStudy
    from nodefield.study.graph_study import GraphStudy
    from nodefield.settings import PipelineSettings

    for module, name, implementation in (
        ("nodefield.domains.molecular.adapter", "MolecularDecoder", MolecularDecoder),
        ("nodefield.domains.artificial.adapter", "ArtificialRequestPlanner", ArtificialRequestPlanner),
        ("nodefield.domains.molecular.study", "MolecularStudy", MolecularStudy),
        ("nodefield.domains.artificial.study", "ArtificialStudy", ArtificialStudy),
        ("nodefield.experiments.graph_study", "GraphStudy", GraphStudy),
        ("nodefield.pipeline", "PipelineSettings", PipelineSettings),
    ):
        payload = f"c{module}\n{name}\n.".encode()
        assert load_trusted_artifact(io.BytesIO(payload)) is implementation
