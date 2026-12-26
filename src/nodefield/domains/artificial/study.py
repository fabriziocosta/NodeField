"""Artificial graph adapter for the common train/generate/evaluate protocol."""
from functools import partial
from itertools import islice
import numpy as np
from scipy.sparse import vstack
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from nsppk import NodeNSPPK
from nodefield.context.condition_feedback import ConditionFeedback
from nodefield.reconstruction.pipeline_feedback import ReembeddingScorer
from nodefield.experiments.runner import Corpus, EncodedGraph
from .adapter import ArtificialRequestPlanner, GenericTypedDecoder
from .corpus import conditions, training_graph, parameter_grid, split_parameter_grid
from .grammar import ArtificialGrammar, ArtificialCondition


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


class ArtificialStudy:
    condition_dim = 4
    n_labels = 9
    n_edge_types = 3

    def __init__(self, *, motif_inventory=False, node_transformer=None,
                 learned_planner=False, condition_getter=None, condition_evaluator=None,
                 learn_node_inventory=False, learn_edge_inventory=False,
                 enforce_node_inventory=None, enforce_edge_inventory=None,
                 feasibility_workers=1, feasibility_decomposition=None):
        self.plan = None if learned_planner else ArtificialRequestPlanner(motif_inventory)
        self.decoder = GenericTypedDecoder()
        self.learn_node_inventory = learn_node_inventory
        self.learn_edge_inventory = learn_edge_inventory
        self.enforce_node_inventory = enforce_node_inventory
        self.enforce_edge_inventory = enforce_edge_inventory
        self.node_transformer = node_transformer
        self.learned_planner = learned_planner
        self.condition_getter = condition_getter
        self.condition_evaluator = condition_evaluator
        self.feasibility_workers = feasibility_workers
        self.feasibility_decomposition = feasibility_decomposition
        if condition_getter is not None and not learned_planner:
            raise ValueError("Custom opaque conditions require a learned request planner")
        if learned_planner and motif_inventory:
            raise ValueError("Learn opaque graph counts without requiring known motif inventories")
        if (learn_node_inventory or learn_edge_inventory) and not learned_planner:
            raise ValueError("Learned label inventories require the learned request planner")
        if enforce_node_inventory and not learn_node_inventory:
            raise ValueError("Cannot enforce an unfitted node label inventory")
        if enforce_edge_inventory and not learn_edge_inventory:
            raise ValueError("Cannot enforce an unfitted edge label inventory")

    def optimization_space(self, model, seeds, settings):
        from .optimization import ArtificialOptimizationSpace
        return ArtificialOptimizationSpace(model, seeds, settings)

    def fit(self, examples, config):
        transformer = getattr(self, "node_transformer", None)
        if transformer is None:
            self.kernel = NodeNSPPK(radius=1, distance=2, connector=0, nbits=10,
                                    dense=False, parallel=False).fit(examples[:1])
            rows = self.kernel.transform(examples)
        else:
            # A domain expert supplies a node-level feature transform. The
            # joint generator, reverse map and decoder training stay unchanged.
            from scipy.sparse import csr_matrix
            self.kernel = transformer.fit(examples)
            rows = [csr_matrix(r) for r in self.kernel.transform(examples)]
            if len(rows) != len(examples) or any(r.shape[0] != len(g)
                                                 for r, g in zip(rows, examples)):
                raise ValueError("Custom transformer must return one row per actual base node")
        self.svd = TruncatedSVD(n_components=config.embedding_dim, random_state=config.seed).fit(vstack(rows))
        self.scaler = MinMaxScaler().fit(np.vstack([self.svd.transform(r) for r in rows]
                                                    + [np.zeros((1, config.embedding_dim))]))
        self.node_dim = self.local_dim = config.embedding_dim
        q = self.conditions(examples)
        self.condition_dim = q.shape[1]
        self.condition_lower, self.condition_upper = q.min(0), q.max(0)
        self.q_scale = np.maximum(1, np.max(np.abs(q), axis=0)).astype(np.float32)
        if getattr(self,"learned_planner",False):
            if config.context_mode == "sum":
                raise ValueError("Opaque conditions use a learned linear/nonlinear reverse mapping")
            self.fit_request_planner(examples, config)
        return self

    def fit_request_planner(self, examples, config, *, verbose=0):
        """Fit counts from observed graphs and opaque vectors, not grammar formulas."""
        from operator import length_hint
        from tqdm.auto import tqdm
        from nodefield.generation.learned_request import LearnedRequestPlanner

        rows, sizes, edges, node_types, edge_types = [], [], [], [], []
        use_nodes = getattr(self, "learn_node_inventory", False)
        use_edges = getattr(self, "learn_edge_inventory", False)
        stream = iter(examples)
        with tqdm(total=length_hint(stream) or None, desc="Fit learned graph inventory",
                  unit="graph", disable=not verbose) as progress:
            while batch := list(islice(stream, 256)):
                rows.append(self.conditions(batch))
                for graph in batch:
                    sizes.append(len(graph))
                    edges.append(graph.number_of_edges())
                    if use_nodes:
                        node_types.append(np.bincount(
                            [d["label"] for _, d in graph.nodes(data=True)], minlength=self.n_labels))
                    if use_edges:
                        edge_types.append(np.bincount(
                            [d["label"] for _, _, d in graph.edges(data=True)], minlength=self.n_edge_types))
                progress.update(len(batch))
        q = np.concatenate(rows)
        self.condition_dim = q.shape[1]
        self.condition_lower, self.condition_upper = q.min(0), q.max(0)
        self.q_scale = np.maximum(1, np.max(np.abs(q), axis=0)).astype(np.float32)
        self.plan = LearnedRequestPlanner(config.capacity).fit(
            q, sizes, edges, inventory=np.asarray(node_types) if use_nodes else None,
            edge_inventory=np.asarray(edge_types) if use_edges else None)
        self.plan.training_count = len(q)
        requested_nodes = getattr(self, "enforce_node_inventory", None)
        requested_edges = getattr(self, "enforce_edge_inventory", None)
        # Automatic policy: enforce only counts shown to be fixed by repeated
        # observations at the same opaque q. Never constrain stochastic labels
        # to their mean merely because their expected inventory is predictable.
        self.decoder = GenericTypedDecoder(
            time_limit=getattr(self.decoder, "time_limit", 2.0),
            enforce_node_inventory=use_nodes and (
                self.plan.stable_node_inventory if requested_nodes is None else requested_nodes),
            enforce_edge_inventory=use_edges and (
                self.plan.stable_edge_inventory if requested_edges is None else requested_edges))
        return self.plan

    def make_deduplicator(self):
        from nodefield.optimization.spaces import IsomorphicGraphDeduplicator
        return IsomorphicGraphDeduplicator()

    def fit_feasibility(self, examples, *, batch_size=2048, verbose=0):
        """Fit positive structural support, independent of conditioning semantics."""
        from .feasibility import fit_artificial_feasibility
        self.feasibility_estimator = fit_artificial_feasibility(
            examples, workers=getattr(self, "feasibility_workers", 1),
            decomposition=getattr(self, "feasibility_decomposition", None),
            batch_size=batch_size, verbose=verbose)
        return self.feasibility_estimator

    def feasibility_validation_score(self, q, candidate):
        """Independent grammar fidelity for standard artificial conditions only."""
        if getattr(self, "learned_planner", False) or getattr(self, "condition_getter", None) is not None:
            return None  # The opaque condition must use the caller's generic scorer.
        score = self.evaluate(q, candidate).get("structural_error")
        return None if score is None else float(score) / max(1, len(candidate.graph))

    def conditions(self, examples):
        getter = getattr(self,"condition_getter",None)
        if getter is not None:
            rows = np.asarray([getter(g) for g in examples],dtype=np.float32)
            if rows.ndim != 2 or not np.isfinite(rows).all():
                raise ValueError("A custom condition getter must return finite vector rows")
            return rows
        examples = list(examples)
        explicit = {g.graph["condition_width"] for g in examples if "condition_width" in g.graph}
        if len(explicit) > 1:
            raise ValueError("Artificial examples must use the same conditioning coordinates")
        if getattr(self, "learned_planner", False):
            # The corpus supplies numeric condition rows and their width. Do
            # not parse or interpret any coordinate in the learned pipeline.
            raw = [g.graph["training_condition"] for g in examples]
            width = next(iter(explicit)) if explicit else (
                self.__dict__.get("condition_dim", len(raw[0]) if raw else self.condition_dim))
            q = np.asarray([v[:width] for v in raw], dtype=np.float32).reshape(-1, width)
            if len(q) != len(examples) or not np.isfinite(q).all():
                raise ValueError("Expected finite opaque conditioning vectors")
            return q
        values = [ArtificialCondition.from_vector(g.graph["training_condition"]) for g in examples]
        inferred = max([self.condition_dim, *[
            6 if c.n_iterations != 1 else 5 if c.num_cycles != 1 else 4 for c in values]])
        width = next(iter(explicit)) if explicit else inferred
        if any(ArtificialCondition.from_vector(c.vector[:width]) != c for c in values):
            raise ValueError("Conditioning coordinates omit active structural parameters")
        return np.asarray([c.vector[:width] for c in values], dtype=np.float32).reshape(-1, width)

    def embeddings(self, graphs):
        return [self.scaler.transform(self.svd.transform(r)).astype(np.float32)
                for r in self.kernel.transform(list(graphs))]

    def encode(self, examples):
        out = []
        for g, q, rows in zip(examples, self.conditions(examples), self.embeddings(examples)):
            a = np.zeros((len(g), len(g)), dtype=np.int64)
            for u, v, d in g.edges(data=True):
                a[u, v] = a[v, u] = 1 + d["label"]
            out.append(EncodedGraph(q, rows, np.array([d["label"] for _, d in g.nodes(data=True)]), a))
        return out

    def encode_generated(self, graphs, conditions):
        """Encode actual graph labels/edges, never latent training metadata."""
        import networkx as nx
        if len(graphs) != len(conditions):
            raise ValueError("Generated graphs and conditioning rows must align")
        normalized = [nx.convert_node_labels_to_integers(g, ordering="default") for g in graphs]
        records = []
        for g, q, rows in zip(normalized, conditions, self.embeddings(normalized)):
            adjacency = np.zeros((len(g), len(g)), dtype=np.int64)
            for u, v, d in g.edges(data=True):
                adjacency[u, v] = adjacency[v, u] = 1 + d["label"]
            labels = np.array([g.nodes[i]["label"] for i in range(len(g))], dtype=np.int64)
            records.append(EncodedGraph(np.asarray(q, dtype=np.float32), rows, labels, adjacency))
        return records

    def scorer(self, context):
        return ReembeddingScorer(lambda q, n: ConditionFeedback([context.feedback_term(q)]),
                                 embeddings=self.embeddings)

    def evaluate(self, q, candidate):
        evaluator=getattr(self,"condition_evaluator",None)
        if evaluator is not None:
            return evaluator(q,candidate)
        if getattr(self,"condition_getter",None) is not None:
            return dict(decoded=candidate is not None)
        error = ArtificialGrammar(ArtificialCondition.from_vector(q)).error(
            None if candidate is None else candidate.graph)
        return dict(exact=error.valid, structural_error=error.total, error_vector=list(error.vector))
