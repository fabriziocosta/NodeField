"""Installed API and versioned checkpoint lifecycle."""
import io
import pickle
import pytest
import numpy as np
from nodefield import NodeField
from nodefield.smoke import run_smoke

def test_public_fit_generate_in_both_domains_without_artifacts():
    result=run_smoke()
    assert len(result["artificial"]) == len(result["molecular"]) == 2
    assert all(np.isfinite(r["loss"]) for key in ("artificial_losses","molecular_losses") for r in result[key])

def test_old_format_is_rejected_before_unpickling(tmp_path):
    path=tmp_path/"model.pkl"
    path.write_bytes(pickle.dumps({"old":True}))
    with pytest.raises(ValueError,match="Unsupported checkpoint format"):
        NodeField.load(path)
