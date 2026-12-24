"""Cross-domain installed API and trusted archive migration contracts."""

import io
import pickle
import numpy as np
from nodefield.utils.artifact_io import (
    load_trusted_artifact,
    load_trusted_joblib,
    load_trusted_dill,
)
from nodefield.experiments.shared.shared_pipeline_smoke import run_smoke
from nodefield.domains.molecular.adapter import MoleculeCase


def test_public_fit_generate_in_both_domains_without_artifacts():
    result = run_smoke()
    assert len(result["artificial"]) == len(result["molecular"]) == 2
    assert all(
        np.isfinite(r["loss"])
        for key in ("artificial_losses", "molecular_losses")
        for r in result[key]
    )


def test_trusted_archive_uses_canonical_domain_even_for_old_script_pickle():
    # GLOBAL opcode explicitly names the old fully qualified class.
    payload = b"cscripts.run_molecular_nsppk_conditioning\nMoleculeCase\n."
    assert load_trusted_artifact(io.BytesIO(payload)) is MoleculeCase


def test_trusted_archive_new_pickle_roundtrip():
    value = MoleculeCase("C", np.array([0]), np.zeros((1, 1)))
    restored = load_trusted_artifact(io.BytesIO(pickle.dumps(value)))
    assert type(restored) is MoleculeCase and restored.smiles == "C"


def test_historical_artifacts_resolve_in_dill_and_joblib_without_runtime_aliases():
    import sys

    payload = b"cconditional_node_field_graph_generator.domains.molecular\nMoleculeCase\n."
    assert load_trusted_dill(io.BytesIO(payload)) is MoleculeCase
    assert load_trusted_joblib(io.BytesIO(payload)) is MoleculeCase
    assert "conditional_node_field_graph_generator.domains.molecular" not in sys.modules
