"""Versioned portable checkpoints for the current NodeField model only."""
from pathlib import Path
import hashlib
import json
import uuid
import pickle

CHECKPOINT_MAGIC = b"NODEFIELD-V5\n"


def save(self, path):
    """Save the fitted model on CPU, atomically."""
    import cloudpickle
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    original_device = self.device
    try:
        if original_device.type != "cpu":
            self.to("cpu")
        with pending.open("wb") as stream:
            stream.write(CHECKPOINT_MAGIC)
            cloudpickle.dump(self, stream)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
        if original_device.type != "cpu":
            self.to(original_device)
    return path


def load(cls, path, *, device=None):
    """Load a trusted current-format checkpoint; no historical migration."""
    path = Path(path)
    if path.is_dir():
        latest = path / "latest.json"
        if latest.exists():
            path = path / json.loads(latest.read_text())["run"]
        path = path / "model.pkl"
    manifest = path.parent / "manifest.json"
    metadata = json.loads(manifest.read_text()) if manifest.exists() else None
    if metadata is not None and hashlib.sha256(path.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Saved model checksum does not match")
    with path.open("rb") as stream:
        if stream.read(len(CHECKPOINT_MAGIC)) != CHECKPOINT_MAGIC:
            raise ValueError("Unsupported checkpoint format; train a new NodeField model")
        model = pickle.load(stream)
    if not isinstance(model, cls):
        raise TypeError("Checkpoint does not contain a NodeField model")
    model._loaded_provenance = metadata.get("dataset") if metadata is not None else None
    return model if device is None else model.to(device)
