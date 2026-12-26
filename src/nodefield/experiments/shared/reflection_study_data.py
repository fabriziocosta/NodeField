"""Recover training, validation and test partitions from fitted checkpoints.

No domain representation is refitted: all encoded replay and evaluation
conditions use the original fitted transforms. Keep held-out data outside the
teacher call.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import json
import numpy as np

from nodefield import NodeField
from nodefield.experiments.runner import ExperimentConfig, _batch, _chunks
from nodefield.pipeline import GenerationSettings, TrainingSettings

PINNED_RUNS = {
    "artificial": "artificial/20261224T234143-2e6314",
    "molecular": "molecular-memory/20261225T013706-48e207",
}
REPORT_FOLDER = "docs/experiments/shared/reflective_learning"


@dataclass(frozen=True)
class ReflectionStudySettings:
    seed: int = 251225
    replay_count: int = 3072
    teacher_count: int = 384
    validation_count: int = 24
    test_count: int | None = None
    teacher_draws: int = 3
    search_budget: int = 12
    steps: int = 160
    batch_size: int = 64
    replay_fraction: float = .75
    learning_rate: float = 1e-4
    min_gain: float = 1e-6
    validation_draws: int = 4
    evaluation_draws: int = 8
    evaluation_workers: int = 1
    validation_seed: int = 7431
    test_seeds: tuple[int, ...] = (7467, 7468)
    rounds: int = 1
    device: str = "mps"
    generation_device: str = "cpu"
    use_feasibility: bool | None = None

    def __post_init__(self):
        if min(self.replay_count, self.teacher_count, self.validation_count,
               self.teacher_draws, self.steps, self.batch_size, self.validation_draws,
               self.evaluation_draws, self.evaluation_workers, self.rounds) < 1:
            raise ValueError("Positive sample, draw, training and round counts required")
        if self.search_budget < 0 or not 0 < self.replay_fraction < 1:
            raise ValueError("Invalid search budget or replay fraction")
        if self.test_count is not None and self.test_count < 1:
            raise ValueError("test_count must be positive or None")
        if not self.test_seeds or len(set(self.test_seeds)) != len(self.test_seeds) or min(self.test_seeds) < 0:
            raise ValueError("Use distinct held-out draw seeds")


@dataclass
class StudyData:
    """Original-checkpoint training/validation/test groups, prepared without refitting."""
    domain: str
    model_path: Path
    manifest: dict
    config: ExperimentConfig
    replay: list
    teacher_conditions: np.ndarray
    teacher_ids: list
    validation_examples: list
    test_examples: list
    validation_conditions: np.ndarray
    test_conditions: np.ndarray
    training_identities: set

    def batches(self, model, *, validation=False, batch_size=64, seed=0):
        """Return a repeatable shuffled batch factory in the fitted coordinates."""
        records = self.validation_encoded if validation else self.replay
        cfg = replace(self.config, device=str(model.device), batch_size=batch_size)
        rng = np.random.default_rng(seed)
        batches = [_batch(model.domain_adapter, None, cfg,
                         raw=[records[i] for i in ids])
                   for ids in _chunks(rng.permutation(len(records)), batch_size)]
        return lambda: iter(batches)

    validation_encoded: list | None = None


def _config(manifest):
    values = dict(manifest["config"])
    values["training"] = TrainingSettings(**values["training"])
    values["generation"] = GenerationSettings(**values["generation"])
    return ExperimentConfig(**values)


def _sample(values, count, rng):
    if count is None or len(values) <= count:
        return list(values)
    return [values[i] for i in rng.choice(len(values), size=count, replace=False)]


def _class_keys(classes):
    return {tuple(map(int, c)) for c in classes}


def _prepare_artificial(model, provenance, settings, rng):
    from nodefield.domains.artificial.corpus import training_graph
    from nodefield.domains.artificial.grammar import ArtificialCondition

    train_classes = list(provenance["train_classes"])
    validation_classes = list(provenance["validation_classes"])
    test_classes = list(provenance["heldout_classes"])
    if (_class_keys(train_classes) & _class_keys(validation_classes)
            or _class_keys(train_classes) & _class_keys(test_classes)
            or _class_keys(validation_classes) & _class_keys(test_classes)):
        raise ValueError("Artificial class partitions overlap")

    def balanced(count):
        indices = []
        while len(indices) < count:
            indices.extend(rng.permutation(len(train_classes)))
        return [train_classes[i] for i in indices[:count]]

    def graphs(classes):
        return [training_graph(ArtificialCondition.from_vector(c), rng, condition_width=len(c)) for c in classes]

    # Draw new labelled instances only within original training classes.
    # No graph from validation/test participates in replay or the teacher.
    teacher = balanced(settings.teacher_count)
    replay_examples = graphs(balanced(settings.replay_count))
    valid = graphs(_sample(validation_classes, settings.validation_count, rng))
    held = graphs(_sample(test_classes, settings.test_count, rng))
    return replay_examples, np.asarray(teacher, np.float32), [list(q) for q in teacher], valid, held, set()


def _prepare_molecular(model, provenance, settings, rng, *, csv_path=None):
    from nodefield.domains.molecular.study import molecular_corpus

    corpus = molecular_corpus(provenance["path"] if csv_path is None else csv_path,
        train_count=provenance["train_count"],
        heldout_count=provenance["heldout_count"],
        seed=provenance["seed"], min_size=provenance["min_size"],
        max_size=provenance["max_size"], streaming=True,
        validation_count=provenance["validation_count"],
        validation_fraction=provenance["validation_fraction"])
    train = list(corpus.train())
    valid = list(corpus.validation())
    held = list(corpus.heldout())
    train_ids = {c.smiles for c in train}
    valid_ids = {c.smiles for c in valid}
    test_ids = {c.smiles for c in held}
    if train_ids & valid_ids or train_ids & test_ids or valid_ids & test_ids:
        raise ValueError("Molecular canonical identity partitions overlap")
    if len(train) != provenance["train_count"]:
        raise ValueError("Cannot recover the original training partition; check the dataset and RDKit version")
    replay = _sample(train, settings.replay_count, rng)
    teacher = _sample(train, settings.teacher_count, rng)
    valid = _sample(valid, settings.validation_count, rng)
    held = _sample(held, settings.test_count, rng)
    return replay, model.domain_adapter.conditions(teacher), [c.smiles for c in teacher], valid, held, train_ids


def prepare_data(model_path, *, settings=ReflectionStudySettings(), csv_path=None, encode=True):
    """Load trusted fitted checkpoint and recover only its documented partitions."""
    path = Path(model_path)
    if (path / "latest.json").exists():
        path /= json.loads((path / "latest.json").read_text())["run"]
    model = NodeField.load(path, device="cpu")
    manifest = json.loads((path / "manifest.json").read_text())
    provenance = manifest["dataset"]
    domain = provenance["domain"]
    rng = np.random.default_rng(settings.seed)
    if domain == "artificial":
        replay, teacher, ids, validation, heldout, known = _prepare_artificial(model, provenance, settings, rng)
    elif domain == "molecular":
        replay, teacher, ids, validation, heldout, known = _prepare_molecular(
            model, provenance, settings, rng, csv_path=csv_path)
    else:
        raise ValueError(f"Unknown experiment domain: {domain}")
    config = _config(manifest)
    domain_adapter = model.domain_adapter
    if encode:
        print(f"{domain}: encoding {len(replay)} real replay examples", flush=True)
        replay_encoded = [record for chunk in _chunks(replay, 128)
                          for record in domain_adapter.encode(chunk)]
        validation_encoded = domain_adapter.encode(validation)
    else:
        replay_encoded, validation_encoded = [], None
    # Keep queries and references outside the teacher and fitted objects.
    data = StudyData(domain, path, manifest, config, replay_encoded, teacher, ids,
                     validation, heldout, domain_adapter.conditions(validation),
                     domain_adapter.conditions(heldout), known, validation_encoded)
    return data
