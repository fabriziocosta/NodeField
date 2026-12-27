"""Artificial graph corpus construction and deterministic data splitting."""
from functools import partial
from itertools import islice
import numpy as np
from nodefield.training.prepare import Corpus
from nodefield.domains.artificial.grammar import ArtificialCondition
from .artificial_grid import conditions, training_graph, parameter_grid, split_parameter_grid


class _SizedExamples:
    """Lazy, single-pass graph stream with the exact remaining sample count."""

    def __init__(self, iterator, count):
        self._iterator = iter(iterator)
        self._remaining = count

    def __iter__(self):
        return self

    def __next__(self):
        graph = next(self._iterator)
        self._remaining -= 1
        return graph

    def __len__(self):
        return self._remaining


def _examples(classes, per_class, seed, condition_width=4, *, limit=None):
    count = len(classes) * per_class
    if limit is not None:
        count = min(count, limit)

    def generate():
        rng = np.random.default_rng(seed)
        for _ in range(per_class):
            for i in rng.permutation(len(classes)):
                yield training_graph(classes[i], rng, condition_width=condition_width)

    return _SizedExamples(islice(generate(), count), count)


def artificial_corpus(protocol="wide", train_per_class=64, heldout_per_class=None, seed=211, *,
                      validation_per_class=None, cycle_sizes=None, path_lengths=None,
                      branching_factors=None, branch_lengths=None, num_cycles=None, max_train_count=None,
                      split="condition-disjoint", evaluation_target=None):
    """Hold out entire conditions or draw independent instances of each condition.

    Independent draws can produce equivalent labeled graphs by chance.
    By default use zero validation and four test examples per class.
    Alternatively, evaluation_target enables both splits and rounds each
    target up to a whole number of balanced passes through its classes.
    Supplying num_cycles adds that axis to the four original coordinates.
    """
    if evaluation_target is not None:
        if type(evaluation_target) is not int or evaluation_target < 1:
            raise ValueError("evaluation_target must be a positive integer")
        if validation_per_class is not None or heldout_per_class is not None:
            raise ValueError("Use evaluation_target or explicit evaluation counts, not both")
    if validation_per_class is None:
        validation_per_class = 0
    if heldout_per_class is None:
        heldout_per_class = 4
    use_validation = bool(validation_per_class or evaluation_target)
    if split not in ("condition-disjoint", "instance-disjoint"):
        raise ValueError("split must be 'condition-disjoint' or 'instance-disjoint'")
    if validation_per_class < 0 or min(train_per_class, heldout_per_class) < 1:
        raise ValueError("Class sample counts must be positive (validation may be zero)")
    if max_train_count is not None and (type(max_train_count) is not int or max_train_count < 1):
        raise ValueError("max_train_count must be a positive integer or None")
    axes = (cycle_sizes, path_lengths, branching_factors, branch_lengths)
    custom = protocol == "custom" or num_cycles is not None or any(axis is not None for axis in axes)
    parameters = None
    condition_width = 5 if num_cycles is not None else 4
    if custom:
        if any(axis is None for axis in axes):
            raise ValueError("Specify all four structural parameter axes")
        protocol = "custom"
        classes, parameters = parameter_grid(*axes, num_cycles=num_cycles)
    else:
        classes, held = conditions(protocol)

    if split == "instance-disjoint":
        train = test = classes
        validation = classes if use_validation else []
    elif custom:
        train, validation, test = split_parameter_grid(
            classes, seed=seed, validation=use_validation)
    else:
        train = [c for c in classes if c not in held]
        test = [c for c in classes if c in held]
        validation = []
        if use_validation:
            rng = np.random.default_rng(seed + 2)
            keep = set(train)
            for index in rng.permutation(len(train)):
                if len(validation) >= max(1, len(train)//5) or len(keep) <= 2:
                    break
                candidate = train[index]
                remaining = keep - {candidate}
                if protocol != "simple" and not all(
                    any((o.node_count,o.edge_count)==(t.node_count,t.edge_count) for o in remaining)
                    for t in test
                ):
                    continue
                validation.append(candidate)
                keep.remove(candidate)
            if not validation:
                raise ValueError("No available independent validation class")
            train = [c for c in train if c in keep]
    if evaluation_target is not None:
        validation_per_class = (evaluation_target + len(validation) - 1) // len(validation)
        heldout_per_class = (evaluation_target + len(test) - 1) // len(test)
    train_sizes = {(c.node_count, c.edge_count) for c in train}
    metadata = dict(domain="artificial", split=split, seed=seed,
                    protocol=protocol, condition_width=condition_width,
                    train_classes=[c.vector[:condition_width] for c in train],
                    heldout_classes=[c.vector[:condition_width] for c in test],
                    train_count=len(train)*train_per_class,
                    heldout_count=len(test)*heldout_per_class,
                    validation_classes=[c.vector[:condition_width] for c in validation],
                    validation_count=len(validation)*validation_per_class,
                    min_nodes=min(c.node_count for c in classes),
                    max_nodes=max(c.node_count for c in classes),
                    condition_class_count=len(classes),
                    size_matched_heldout_classes=sum(
                        (t.node_count, t.edge_count) in train_sizes for t in test))
    if parameters is not None:
        metadata["parameter_values"] = parameters
    if max_train_count is not None:
        metadata["max_train_count"] = max_train_count
        metadata["train_count"] = min(metadata["train_count"], max_train_count)
    train_examples = partial(_examples, train, train_per_class, seed, condition_width,
                             limit=metadata["train_count"])

    return Corpus(train_examples,
                  partial(_examples, test, heldout_per_class, seed + 1, condition_width),
                  metadata,
                  partial(_examples, validation, validation_per_class, seed+3, condition_width) if validation else None)


def sample_artificial_condition(model, manifest, *, condition=None, seed=None,
                                previous_reference=None, previous_condition=None):
    """Resolve a fixed or freshly sampled artificial conditioning request."""
    quality = manifest["dataset"].get("quality_conditioning", False)
    from nodefield.domains.artificial.component_quality import ideal_artificial_condition,ideal_parameter_quality
    ideal = ideal_parameter_quality if manifest["dataset"].get("quality_mode")=="support" else ideal_artificial_condition
    if condition is not None:
        q = np.asarray(condition, dtype=np.float32)
        if quality and len(q) == manifest["dataset"]["condition_width"]:
            q = ideal(q)
        return None, q
    pool = manifest["dataset"]["heldout_classes"]
    if quality:
        pool = [ideal(row) for row in pool]
    if seed is None and previous_condition is not None:
        alternatives = [row for row in pool if not np.array_equal(row, previous_condition)]
        if alternatives:
            pool = alternatives
    rng = np.random.default_rng(seed)
    return None, np.asarray(pool[int(rng.integers(len(pool)))], dtype=np.float32)
