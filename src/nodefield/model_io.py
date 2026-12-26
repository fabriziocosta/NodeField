"""Portable serialization and trusted checkpoint loading."""
from pathlib import Path
import hashlib
import json
import uuid

def save(self, path):
    """Save the complete fitted model on CPU for accelerator-independent loading."""
    import cloudpickle
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    original_device = self.device
    try:
        if original_device.type != "cpu":
            self.to("cpu")
        with pending.open("wb") as stream:
            cloudpickle.dump(self, stream)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
        if original_device.type != "cpu":
            self.to(original_device)
    return path



def load(cls, path, *, device=None):
    """Load a trusted model, verify its manifest, and optionally move its neural modules."""
    from nodefield.utils.artifact_io import load_trusted_artifact
    path = Path(path)
    if path.is_dir():
        if (path / "latest.json").exists():
            path = path / json.loads((path / "latest.json").read_text())["run"]
        path = path / "model.pkl"
    manifest = path.parent / "manifest.json"
    metadata = json.loads(manifest.read_text()) if manifest.exists() else None
    if metadata is not None:
        expected = metadata["model_sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Saved model checksum does not match")
    with path.open("rb") as stream:
        model = load_trusted_artifact(stream)
    if not isinstance(model, cls):
        # Existing trusted research archives stored the NodeField alongside
        # its fitted domain in the old experiment container.
        field = getattr(model, "field", None)
        if not isinstance(field, cls):
            raise TypeError("Archive does not contain a NodeField model")
        field.domain_adapter = model.domain
        model = field
    # The manifest provides the original training split for older models
    # that predate saved feasibility estimators.
    model._loaded_run = path.parent.resolve() if metadata is not None else None
    model._loaded_provenance = metadata.get("dataset") if metadata is not None else None
    return model if device is None else model.to(device)

