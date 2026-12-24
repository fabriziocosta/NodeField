"""Cross-domain installed API and trusted archive migration contracts."""

import io
import pickle
import numpy as np
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact
from conditional_node_field_graph_generator.experiments.shared_pipeline_smoke import run_smoke
from conditional_node_field_graph_generator.domains.molecular import MoleculeCase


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
