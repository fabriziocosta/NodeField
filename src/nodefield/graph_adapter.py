"""Adapt connected labeled graphs and arbitrary conditions to NodeField."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from itertools import islice
from operator import length_hint

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from nodefield.context.condition_feedback import ConditionFeedback, DirectDescriptorFeedback, PredictedConditionFeedback
from nodefield.context.graph_condition import GraphConditionRegressor
from nodefield.training.prepare import EncodedGraph
from nodefield.generation.learned_request import LearnedRequestPlanner
from nodefield.optimization.spaces import IsomorphicGraphDeduplicator, LabelledGraphSpace
from nodefield.optimization.types import GraphDescription
from nodefield.reconstruction.pipeline_feedback import ReembeddingScorer
from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
from nodefield.representation.graph_support import fit_graph_support, unlabeled_graph
from nodefield.representation.rooted_nsppk import StructuralRootKernel, CombinedRootNodeKernel, GRAPH_KERNEL
from nodefield.representation.nsppk_features import fast_graph_transform


def identity_graph(graph):
    return graph


class MetadataCondition:
    """Externally computed vectors carried by examples; no inverse formula."""
    observed = False
    additive_nsppk = False

    def __init__(self, getter):
        self.getter = getter

    def fit(self, graphs):
        return self

    def transform(self, graphs):
        return np.asarray([self.getter(g) for g in graphs], dtype=np.float32)


class NSPPKCondition:
    """An observed graph descriptor with the verified rooted-sum identity."""
    observed = True
    additive_nsppk = True

    def fit(self, graphs):
        from nsppk import NSPPK
        self.kernel = NSPPK(**GRAPH_KERNEL).fit(graphs[:1])
        return self

    def transform(self, graphs):
        return fast_graph_transform(list(graphs), self.kernel).toarray().astype(np.float32)


class NodeSumCondition:
    """Observed conditioning obtained by summing an arbitrary node transformer.

    Share the transformer with GraphAdapter(node_representation="abstract")
    to preserve the same raw features on both sides of exact-sum feedback.
    """
    observed = True
    additive_nsppk = False
    additive_nodes = True

    def __init__(self, node_transformer):
        self.node_transformer = node_transformer

    def fit(self, graphs):
        self.node_transformer.fit(graphs)
        return self

    def transform(self, graphs):
        return vstack([csr_matrix(r.sum(axis=0)) for r in
                       self.node_transformer.transform(list(graphs))]).toarray().astype(np.float32)


class GraphRequestPlanner:
    """One learned planner, with optional externally supplied exact counts and sum map."""

    def __init__(self, learned, supplied_counts=None, additive_goal=None):
        self.learned = learned
        self.supplied_counts = supplied_counts
        self.additive_goal = additive_goal
        self.minimum_nodes = learned.minimum_nodes
        self.training_count = learned.training_count
        self.stable_node_inventory = learned.stable_node_inventory
        self.stable_edge_inventory = learned.stable_edge_inventory

    def _goal(self, q, plan):
        if self.additive_goal is None:
            return plan
        return replace(plan, additive_goal=self.additive_goal(q, plan.node_counts))

    def __call__(self, conditions):
        q = np.atleast_2d(np.asarray(conditions, dtype=np.float32))
        if self.supplied_counts is None:
            p = self.learned(q)
        else:
            n, e = self.supplied_counts(q)[:2]
            p = self.learned.training_plan(q, n, e)
        return self._goal(q, p)

    def training_plan(self, conditions, node_counts, edge_counts):
        q = np.atleast_2d(np.asarray(conditions, dtype=np.float32))
        return self._goal(q, self.learned.training_plan(q, node_counts, edge_counts))


class GraphAdapter:
    """Representation, conditioning, inventory and feasibility for connected graphs.

    `to_graph` converts a source example to a labeled NetworkX graph. A condition
    provider supplies numeric training targets, optionally computable on generated
    graphs. Node features, reverse context mode, inventory and support are independent.
    """

    learned_planner = True

    def __init__(self, *, condition_provider, node_labels, edge_labels,
                 to_graph=identity_graph, node_representation="nsppk", node_transformer=None,
                 node_scaling="standard", supplied_counts=None, feedback="auto",
                 node_inventory="auto", edge_inventory="auto",
                 inventory_fit_limit=None, inventory_alpha=1e-5, inventory_degree=2,
                 feasibility_decompositions=(), feasibility_unlabeled=False,
                 feasibility_cache_unlabeled=False, workers=1,
                 evaluator=None, condition_repair=None, projection_factory=None,
                 graph_condition_regressor=None, graph_condition_fit_limit=4096,
                 decoder_strategy="milp", decoder_degree_weight=.5, decoder_edge_screening=True,
                 decoder_typed_odds=True):
        if node_representation not in ("nsppk", "abstract"):
            raise ValueError("Choose node_representation='nsppk' or 'abstract'")
        if node_representation == "abstract" and node_transformer is None:
            raise ValueError("Specify an AbstractGraph node transformer")
        if node_scaling not in ("standard", "minmax"):
            raise ValueError("Choose standard or minmax node scaling")
        if feedback not in ("auto", "direct", "learned", "hybrid", "graph", "graph_hybrid"):
            raise ValueError("Invalid feedback selection")
        self.condition_provider, self.to_graph = condition_provider, to_graph
        self.node_labels, self.edge_labels = tuple(node_labels), tuple(edge_labels)
        self.n_labels, self.n_edge_types = len(self.node_labels), len(self.edge_labels)
        if not self.n_labels or not self.n_edge_types:
            raise ValueError("Explicit node and edge vocabularies are required")
        self.node_map = {v: i for i, v in enumerate(self.node_labels)}
        self.edge_map = {v: i+1 for i, v in enumerate(self.edge_labels)}
        self.node_representation, self.node_transformer = node_representation, node_transformer
        self.node_scaling, self.supplied_counts, self.feedback = node_scaling, supplied_counts, feedback
        policies = {"off": (False, False), "learn": (True, False),
                    "enforce": (True, True), "auto": (True, None)}
        if node_inventory not in policies or edge_inventory not in policies:
            raise ValueError("Inventory policy must be off, learn, enforce, or auto")
        self.learn_node_inventory, self.enforce_node_inventory = policies[node_inventory]
        self.learn_edge_inventory, self.enforce_edge_inventory = policies[edge_inventory]
        self.inventory_fit_limit, self.inventory_alpha, self.inventory_degree = inventory_fit_limit, inventory_alpha, inventory_degree
        self.feasibility_decompositions = tuple(feasibility_decompositions)
        self.feasibility_unlabeled, self.feasibility_cache_unlabeled = feasibility_unlabeled, feasibility_cache_unlabeled
        self.workers, self.evaluator = workers, evaluator
        self.condition_repair = condition_repair
        self.projection_factory = projection_factory
        if graph_condition_fit_limit is not None and (type(graph_condition_fit_limit) is not int or graph_condition_fit_limit < 2):
            raise ValueError("graph_condition_fit_limit must be at least two or None")
        self.graph_condition_fit_limit = graph_condition_fit_limit
        if graph_condition_regressor is None and feedback in ("graph", "graph_hybrid"):
            if node_representation != "abstract":
                raise ValueError("Specify graph_condition_regressor for a non-AbstractGraph node representation")
            graph_condition_regressor = GraphConditionRegressor.from_node_transformer(node_transformer, workers=workers)
        self.graph_condition_regressor = graph_condition_regressor
        self.feasibility_estimator = None
        self.decoder = GenericTypedDecoder(node_labels=self.node_labels, edge_labels=self.edge_labels,
            strategy=decoder_strategy, degree_weight=decoder_degree_weight,
            edge_screening=decoder_edge_screening, typed_odds=decoder_typed_odds)

    def graphs(self, examples):
        return [self.to_graph(x) for x in examples]

    @contextmanager
    def preparation_progress(self, verbose=0):
        from contextlib import nullcontext
        self._verbose = verbose
        scope = getattr(self.node_transformer, "preparation_progress", None)
        with (scope(verbose) if callable(scope) else nullcontext()):
            yield
        self._verbose = 0

    def _condition_rows(self, graphs):
        q = np.asarray(self.condition_provider.transform(graphs), dtype=np.float32)
        if q.ndim != 2 or len(q) != len(graphs) or not np.isfinite(q).all():
            raise ValueError("Condition provider must return one finite vector per graph")
        return q

    def conditions(self, examples):
        return self._condition_rows(self.graphs(examples))

    def descriptor(self, graphs):
        if not self.condition_provider.observed:
            raise ValueError("This condition has no external graph observer")
        return self._condition_rows(list(graphs))

    def fit(self, examples, config):
        from tqdm.auto import tqdm
        graphs = self.graphs(examples)
        self.condition_provider.fit(graphs)
        self.context_mode = config.context_mode
        shared_sum = (self.node_representation == "abstract"
                      and getattr(self.condition_provider, "additive_nodes", False)
                      and self.condition_provider.node_transformer is self.node_transformer)
        compatible_sum = ((self.node_representation == "nsppk"
                           and getattr(self.condition_provider, "additive_nsppk", False)) or shared_sum)
        if self.context_mode == "sum" and (not compatible_sum or self.node_scaling != "standard"):
            raise ValueError("Exact sum requires compatible additive node features and standard scaling")
        dim = config.embedding_dim
        projection_factory=getattr(self,"projection_factory",None) or TruncatedSVD
        def fit_projection(matrix):
            return projection_factory(n_components=min(dim,matrix.shape[0],matrix.shape[1]),
                                      random_state=config.seed).fit(matrix)
        if self.node_representation == "nsppk":
            root = StructuralRootKernel()
            # Raw features are identical for both projections. Fit one on nodes,
            # another on sums, preserving the established exact additive identity.
            chunks = [graphs[i:i+64] for i in range(0, len(graphs), 64)]
            from joblib import Parallel, delayed, parallel_config
            rows = []
            with parallel_config(backend="loky", inner_max_num_threads=1), tqdm(
                    total=len(graphs), desc="Embed rooted graph nodes", unit="graph",
                    disable=not getattr(self, "_verbose", 0)) as progress:
                for chunk in Parallel(n_jobs=min(self.workers, len(chunks)), return_as="generator")(
                        delayed(root.transform)(batch) for batch in chunks):
                    rows.extend(chunk)
                    progress.update(len(chunk))
        else:
            root = self.node_transformer if shared_sum else self.node_transformer.fit(graphs)
            rows = [csr_matrix(r) for r in root.transform(graphs)]
            if len(rows) != len(graphs) or any(r.shape[0] != len(g) for r, g in zip(rows, graphs)):
                raise ValueError("Node transformer must retain one row per base node")
        stack = vstack(rows)
        if self.node_representation == "nsppk" or (shared_sum and self.context_mode == "sum"):
            # Fit one projection on node rows and another on graph sums from
            # the identical raw feature space. The linear sum identity holds.
            totals = vstack([csr_matrix(r.sum(0)) for r in rows])
            if self.context_mode == "sum":
                idx = np.linspace(0, len(graphs)-1, min(32, len(graphs)), dtype=int)
                if not np.allclose(totals[idx].toarray(), self._condition_rows([graphs[i] for i in idx])):
                    raise ValueError("The node-root sum does not reproduce the supplied conditioning")
            local = fit_projection(stack)
            graph = fit_projection(totals)
            if self.context_mode == "sum" and getattr(self,"projection_factory",None) is not None:
                # Custom projections in an exact-sum model must themselves
                # be additive, not merely reconstruct the raw features.
                for i in idx[:8]:
                    if not np.allclose(graph.transform(rows[i]).sum(axis=0),
                                       graph.transform(totals[i])[0],atol=2e-4,rtol=2e-4):
                        raise ValueError("Exact sum requires an additive linear projection")
            self.kernel = CombinedRootNodeKernel(root, root, local, graph)
            self.svd = None
            projected = [self.kernel.project(a, a).toarray() for a in rows]
            self.local_dim = projected[0].shape[1] - graph.components_.shape[0]
        else:
            self.kernel = root
            self.svd = fit_projection(stack)
            projected = [self.svd.transform(r) for r in rows]
            self.local_dim = projected[0].shape[1]
        self.node_dim = projected[0].shape[1]
        if self.context_mode != "sum":
            # Two projections are still useful, but no coordinates are constrained
            # by an exact sum when the chosen context readout is learned.
            self.local_dim = self.node_dim
        stack = np.vstack(projected)
        self.scaler = (StandardScaler().fit(stack) if self.node_scaling == "standard"
                       else MinMaxScaler().fit(np.vstack([stack, np.zeros((1, self.node_dim))])))
        self._warm_embeddings = [self.scaler.transform(x).astype(np.float32) for x in projected]
        self._warm_examples = tuple(id(x) for x in examples)
        self._warm_conditions = (totals.toarray().astype(np.float32)
                                 if shared_sum and self.context_mode=="sum" else self._condition_rows(graphs))
        return self

    def _sum_goal(self, q, n):
        return ((self.kernel.graph_projection(q) - n[:, None]*self.scaler.mean_[self.local_dim:])
                / self.scaler.scale_[self.local_dim:]).astype(np.float32)

    def fit_request_planner(self, examples, config, *, verbose=0, total=None):
        from tqdm.auto import tqdm
        source = iter(examples)
        limit = self.inventory_fit_limit
        if total is None:
            total = length_hint(examples) or length_hint(source) or None
        if limit is not None:
            if limit < 2:
                raise ValueError("Inventory fit limit must be at least two")
            source = islice(source, limit)
            total = min(limit, total) if total is not None else None
        qs, sizes, edges, nodes, bonds = [], [], [], [], []
        with tqdm(total=total, desc="Fit learned graph inventory", unit="graph", disable=not verbose) as progress:
            while batch := list(islice(source, 256)):
                graphs = self.graphs(batch)
                qs.append(self._condition_rows(graphs))
                for g in graphs:
                    sizes.append(len(g)); edges.append(g.number_of_edges())
                    if self.learn_node_inventory:
                        nodes.append(np.bincount([self.node_map[d["label"]] for _,d in g.nodes(data=True)], minlength=self.n_labels))
                    if self.learn_edge_inventory:
                        bonds.append(np.bincount([self.edge_map[d["label"]]-1 for _,_,d in g.edges(data=True)], minlength=self.n_edge_types))
                progress.update(len(graphs))
        q = np.concatenate(qs)
        self.condition_dim = q.shape[1]
        self.condition_lower, self.condition_upper = q.min(0), q.max(0)
        self.q_scale = np.maximum(1, np.max(np.abs(q), axis=0)).astype(np.float32)
        fitted = LearnedRequestPlanner(config.capacity, degree=self.inventory_degree, alpha=self.inventory_alpha).fit(
            q, sizes, edges, inventory=np.asarray(nodes) if self.learn_node_inventory else None,
            edge_inventory=np.asarray(bonds) if self.learn_edge_inventory else None)
        fitted.training_count = len(q)
        self.plan = GraphRequestPlanner(fitted, self.supplied_counts,
                                        self._sum_goal if self.context_mode == "sum" else None)
        self.decoder = replace(self.decoder,
            enforce_node_inventory=self.learn_node_inventory and (fitted.stable_node_inventory if self.enforce_node_inventory is None else self.enforce_node_inventory),
            enforce_edge_inventory=self.learn_edge_inventory and (fitted.stable_edge_inventory if self.enforce_edge_inventory is None else self.enforce_edge_inventory))
        return self.plan

    def embeddings(self, graphs):
        graphs = list(graphs)
        rows = self.kernel.transform(graphs)
        x = [self.svd.transform(r) if self.svd is not None else csr_matrix(r).toarray() for r in rows]
        return [self.scaler.transform(r).astype(np.float32) for r in x]

    def _record(self, g, q, x):
        ids = {u: i for i,u in enumerate(g)}
        labels = np.array([self.node_map[d["label"]] for _,d in g.nodes(data=True)])
        adj = np.zeros((len(g),len(g)),np.int64)
        for u,v,d in g.edges(data=True):
            i,j = ids[u],ids[v]
            adj[i,j] = adj[j,i] = self.edge_map[d["label"]]
        return EncodedGraph(q, x, labels, adj)

    def encode(self, examples):
        graphs = self.graphs(examples)
        if getattr(self, "_warm_examples", None) == tuple(id(x) for x in examples):
            q, rows = self._warm_conditions, self._warm_embeddings
            self._warm_examples = self._warm_conditions = self._warm_embeddings = None
        elif (self.context_mode=="sum" and getattr(self.condition_provider,"additive_nodes",False)
              and self.condition_provider.node_transformer is self.node_transformer):
            projected, raw = self.kernel.transform_with_graph(graphs)
            q = raw.toarray().astype(np.float32)
            rows = [self.scaler.transform(r.toarray()).astype(np.float32) for r in projected]
        else:
            q, rows = self._condition_rows(graphs), self.embeddings(graphs)
        return [self._record(g,q,x) for g,q,x in zip(graphs,q,rows)]

    def encode_generated(self, graphs, conditions):
        graphs = list(graphs)
        if len(graphs) != len(conditions):
            raise ValueError("Generated graphs and conditions must align")
        return [self._record(g,q,x) for g,q,x in zip(graphs, conditions, self.embeddings(graphs))]

    def fit_graph_condition(self, examples, *, verbose=0):
        """Fit the graph observer on training-only real graph/condition pairs."""
        observer = getattr(self, "graph_condition_regressor", None)
        if observer is None:
            return None
        from tqdm.auto import tqdm
        limit = self.graph_condition_fit_limit
        source = iter(examples)
        total = length_hint(examples) or None
        if limit is not None:
            source = islice(source, limit)
            total = min(limit, total) if total is not None else limit
        graphs = [self.to_graph(x) for x in tqdm(source, total=total,
                  desc="Collect graph observer training examples", unit="graph", disable=not verbose)]
        conditions = self._condition_rows(graphs)
        if verbose:
            tqdm.write(f"Fit AbstractGraph graph-to-condition regressor on {len(graphs):,} graphs")
        observer.fit(graphs, conditions, verbose=verbose)
        return observer

    def graph_condition_prediction(self, graphs):
        return self.graph_condition_regressor.predict(graphs)

    def scorer(self, context):
        direct = self.feedback in ("direct","hybrid","graph_hybrid") or (self.feedback == "auto" and self.condition_provider.observed)
        learned = self.feedback in ("learned","hybrid") or (self.feedback == "auto" and not direct)
        graph = self.feedback in ("graph","graph_hybrid")
        if direct and not self.condition_provider.observed:
            raise ValueError("Direct feedback requires an observed condition transformer")
        if learned and context.mode == "sum":
            raise ValueError("Learned feedback requires linear or nonlinear context reconstruction")
        observer = getattr(self, "graph_condition_regressor", None)
        if graph and (observer is None or observer.model is None):
            raise ValueError("Fit the graph-to-condition observer first")
        def feedback(q,n):
            terms = []
            if direct:
                scale = getattr(self.condition_provider, "feedback_scale", None)
                if callable(scale):
                    terms.append(PredictedConditionFeedback(q,lambda batch: batch.actual_descriptor,
                        scale(q),name="measured_condition"))
                else:
                    terms.append(DirectDescriptorFeedback(q))
            if learned:
                terms.append(context.feedback_term(q))
            if graph:
                terms.append(PredictedConditionFeedback(q, lambda batch: batch.extras["graph_prediction"],
                    observer.scale, name="graph_condition"))
            return ConditionFeedback(terms)
        return ReembeddingScorer(feedback, descriptor=self.descriptor if direct else None,
                                 embeddings=self.embeddings if learned else None,
                                 graph_prediction=self.graph_condition_prediction if graph else None)

    def fit_feasibility(self, examples, *, batch_size=2048, verbose=0):
        self.feasibility_estimator = fit_graph_support(
            (self.to_graph(x) for x in examples), self.feasibility_decompositions,
            graph_transform=unlabeled_graph if self.feasibility_unlabeled else None,
            deduplicate_unlabeled=self.feasibility_cache_unlabeled,
            workers=self.workers, batch_size=batch_size, verbose=verbose,
            total=length_hint(examples) or None)
        return self.feasibility_estimator



    def make_deduplicator(self):
        return IsomorphicGraphDeduplicator()

    def optimization_space(self, model, seeds, settings):
        return GraphAdapterSearchSpace(model, seeds, settings)

    def evaluate(self, q, candidate):
        if self.evaluator is None:
            return {}
        return self.evaluator(self, q, candidate)


class GraphAdapterSearchSpace(LabelledGraphSpace):
    """Shared persistent edits, identity and condition-space proposals."""
    supports_global = True

    def __init__(self, model, seeds, settings):
        study = model.domain_adapter
        super().__init__(model, seeds, settings, node_labels=study.node_labels, edge_labels=study.edge_labels)
        self.supports_global = (study.condition_provider.observed or
            getattr(study, "graph_condition_regressor", None) is not None or
            (model.context is not None and model.context.mode != "sum"))

    def describe(self, graphs):
        import torch
        study = self.model.domain_adapter
        q = None
        if study.condition_provider.observed:
            q = study.descriptor(graphs)
        elif getattr(study, "graph_condition_regressor", None) is not None:
            q = study.graph_condition_prediction(graphs)
        elif self.supports_global:
            rows = study.embeddings(graphs)
            x = np.zeros((len(rows), max(map(len, rows)), study.node_dim), np.float32)
            mask = np.zeros(x.shape[:2],bool)
            for i,r in enumerate(rows):
                x[i,:len(r)] = r; mask[i,:len(r)] = True
            with torch.no_grad():
                q = self.model.context.predict(torch.as_tensor(x,device=self.model.device),
                    torch.as_tensor(mask,device=self.model.device),target_dim=study.condition_dim).cpu().numpy()
        if q is not None and self.settings.surrogate != "generic":
            return GraphDescription(q, q)
        structure = self.structural_features(graphs)
        if q is None:
            return GraphDescription(structure)
        # Balance the topology and condition blocks.
        scale = np.linalg.norm(q, axis=1, keepdims=True) / np.maximum(
            np.linalg.norm(structure, axis=1, keepdims=True), 1e-12)
        return GraphDescription(np.column_stack((q, .7 * scale * structure)), q)

    def cosine_prior(self, features):
        study = self.model.domain_adapter
        return self.repair_condition(np.asarray(features)[:study.condition_dim])

    def perturb_condition(self, condition, rng):
        study = self.model.domain_adapter
        q = np.asarray(condition, dtype=np.float32).copy()
        i = int(rng.integers(len(q)))
        q[i] += rng.normal(0., .05 * max(study.condition_upper[i] - study.condition_lower[i], 1e-6))
        return q

    def repair_condition(self, condition):
        study = self.model.domain_adapter
        q = np.clip(np.asarray(condition,dtype=np.float32),study.condition_lower,study.condition_upper)
        if study.condition_repair is not None:
            q = study.condition_repair(q, self.min_nodes, self.max_nodes)
            if q is None:
                return None
        try:
            p = study.plan(q[None])
            return q if self.min_nodes <= p.node_counts[0] <= self.max_nodes else None
        except ValueError:
            return None
