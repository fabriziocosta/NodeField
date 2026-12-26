"""Legacy molecular fitted adapter, retained only for trusted checkpoints."""
from contextlib import contextmanager
import numpy as np
from rdkit import Chem
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from nodefield.context.condition_feedback import ConditionFeedback, DirectDescriptorFeedback
from nodefield.reconstruction.pipeline_feedback import ReembeddingScorer
from nodefield.study.runner import EncodedGraph
from nodefield.contracts import RequestPlan
from nodefield.representation.nsppk_features import fast_graph_transform
from nodefield.domains.molecular.adapter import molecule_from_graph, make_generic_molecular_decoder
from nodefield.domains.molecular.features import typed_graph, ELEMENTS
from nodefield.domains.molecular.representation import AdditiveRawFeatures, exact_graph_counts
from nodefield.domains.molecular.study import project_integer_counts


class MolecularStudy:
    """Molecular adapter: one raw rooted kernel, two projections by default."""
    n_labels = len(ELEMENTS)
    n_edge_types = 3

    def __init__(self, *, workers=1, hybrid_feedback=False, root_only=False,
                 local_from_root=True, root_graph_weight=1., root_projection_steps=0,
                 node_transformer=None):
        self.workers = workers
        self.node_transformer = node_transformer
        self.feasibility_estimator = None
        self.hybrid_feedback = hybrid_feedback
        self.root_only = root_only
        self.local_from_root = local_from_root
        if not 0 <= root_graph_weight <= 1:
            raise ValueError('root_graph_weight must lie in [0, 1]')
        self.root_graph_weight = root_graph_weight
        if root_projection_steps < 0 or (root_projection_steps and not root_only):
            raise ValueError("Task-aware projection requires root_only and nonnegative steps")
        self.root_projection_steps = root_projection_steps
        if node_transformer is not None and (root_only or root_projection_steps or root_graph_weight != 1.):
            raise ValueError("Custom node representation and root-projection options are mutually exclusive")

    def make_generic_decoder(self):
        """Supply only label vocabularies to the unrestricted shared decoder."""
        return make_generic_molecular_decoder()

    def optimization_space(self, model, seeds, settings):
        from nodefield.domains.molecular.optimization import MolecularOptimizationSpace
        return MolecularOptimizationSpace(model, seeds, settings)

    @contextmanager
    def preparation_progress(self, verbose=0):
        """Expose progress and reuse exact fitted root features during warm-up."""
        previous = getattr(self, "_preparation_verbose", 0)
        self._preparation_verbose = verbose
        self._preparing = True
        try:
            yield
        finally:
            self._preparing = False
            self._preparation_verbose = previous
            if getattr(self, "raw", None) is not None:
                self.raw.cache.clear()

    def fit(self, examples, config):
        if getattr(self, "node_transformer", None) is not None:
            return self._fit_custom_nodes(examples, config)
        block_dim = min(config.embedding_dim, len(examples))
        self.local_dim = 0 if self.root_only else block_dim
        self.node_dim = min(2 * block_dim, len(examples)) if self.root_only else 2 * block_dim
        self.raw = AdditiveRawFeatures(examples, self.workers, local_dim=self.local_dim,
                                       root_dim=self.node_dim - self.local_dim, seed=config.seed,
                                       local_from_root=self.local_from_root, root_graph_weight=self.root_graph_weight,
                                       keep_roots=bool(self.root_projection_steps),
                                       verbose=getattr(self, "_preparation_verbose", 0))
        if self.root_projection_steps:
            import torch
            from nodefield.representation.task_aware_projection import refine_joint_projection
            # Keep backbone initialization independent of projection pretraining.
            with torch.random.fork_rng(devices=[]):
                basis = refine_joint_projection(self.raw.root_bank, examples,
                    self.raw.node_kernel.root_svd.components_, config, n_labels=self.n_labels,
                    n_edge_types=self.n_edge_types, graph_weight=self.root_graph_weight,
                    steps=self.root_projection_steps)
            self.raw.reproject_root_only(examples, basis)
        q = self.raw.graph_rows(examples).toarray().astype(np.float32)
        self.condition_dim = q.shape[1]
        rows = self.raw.node_rows(examples)
        self.scaler = StandardScaler().fit(np.vstack([r.toarray() for r in rows]))
        self._fit_inventory(examples, q)
        if not getattr(self, "_preparing", False):
            self.raw.cache.clear()
        return self

    def _fit_inventory(self, examples, q):
        self.q_scale = np.maximum(1, np.max(np.abs(q), axis=0)).astype(np.float32)
        inventory = np.stack([np.r_[np.bincount(c.atoms, minlength=self.n_labels),
                    np.bincount(c.adjacency[np.triu_indices(len(c.atoms), 1)], minlength=4)[1:]]
                    for c in examples])
        self.inventory = Ridge(alpha=1.).fit(q/self.q_scale, inventory)
        self.decoder = self.make_generic_decoder()

    def _fit_custom_nodes(self, examples, config):
        """Keep raw NSPPK as the request, but learn a general inverse node map."""
        from scipy.sparse import csr_matrix, vstack
        from sklearn.decomposition import TruncatedSVD
        from nsppk import NSPPK
        from nodefield.domains.molecular.features import GRAPH_KERNEL

        if config.context_mode == "sum":
            raise ValueError("A custom node transformer requires linear or nonlinear context reconstruction")
        graphs = [typed_graph(c.atoms, c.adjacency) for c in examples]
        # The target graph descriptor is independent of the node transformer.
        self.graph_kernel = NSPPK(**GRAPH_KERNEL).fit(graphs[:1])
        q = fast_graph_transform(graphs, self.graph_kernel).toarray().astype(np.float32)
        self.condition_dim = q.shape[1]
        self.custom_kernel = self.node_transformer.fit(graphs)
        from tqdm.auto import tqdm
        rows = []
        with tqdm(total=len(graphs), desc="Embed molecular nodes (AbstractGraph)",
                  unit="graph", disable=not getattr(self, "_preparation_verbose", 0)) as progress:
            for offset in range(0, len(graphs), 128):
                chunk = graphs[offset:offset + 128]
                rows.extend(csr_matrix(r) for r in self.custom_kernel.transform(chunk))
                progress.update(len(chunk))
        if len(rows) != len(graphs) or any(r.shape[0] != len(g) for r, g in zip(rows, graphs)):
            raise ValueError("Custom transformer must return one row per actual base node")
        self.node_dim = min(2 * config.embedding_dim, rows[0].shape[1], sum(r.shape[0] for r in rows))
        self.local_dim = self.node_dim  # No additive root block is assumed.
        self.custom_projection = TruncatedSVD(n_components=self.node_dim,
                                              random_state=config.seed).fit(vstack(rows))
        self.scaler = StandardScaler().fit(np.vstack([self.custom_projection.transform(r) for r in rows]))
        self._fit_inventory(examples, q)
        return self

    def fit_feasibility(self, examples, *, batch_size=2048, verbose=0):
        """Fit the optional exact Boolean support filter on training graphs."""
        from nodefield.domains.molecular.feasibility import fit_molecular_feasibility
        self.feasibility_estimator = fit_molecular_feasibility(
            examples, workers=self.workers, batch_size=batch_size, verbose=verbose)
        return self.feasibility_estimator

    def feasibility_is_current(self, estimator):
        from nodefield.domains.molecular.feasibility import PATH_LEVEL
        return PATH_LEVEL in estimator.estimator_names

    def ensure_feasibility(self, run, provenance, *, workers=None, verbose=0):
        """Load the saved filter or fit it on the original training split."""
        from nodefield.domains.molecular.feasibility import load_or_fit_feasibility
        return load_or_fit_feasibility(self, run, provenance,
                                       workers=self.workers if workers is None else workers,
                                       verbose=verbose)

    def make_deduplicator(self):
        """Fresh exact typed-graph duplicate index; no chemistry validation."""
        from nodefield.domains.molecular.feasibility import make_molecular_deduplicator
        return make_molecular_deduplicator()

    def descriptor(self, graphs):
        kernel = getattr(self, "graph_kernel", None)
        if kernel is None:
            kernel = self.raw.graph_kernel
        return fast_graph_transform(list(graphs), kernel).toarray().astype(np.float32)

    def embeddings(self, graphs):
        if getattr(self, "custom_kernel", None) is not None:
            rows = self.custom_kernel.transform(list(graphs))
            return [self.scaler.transform(self.custom_projection.transform(r)).astype(np.float32)
                    for r in rows]
        return [self.scaler.transform(r.toarray()).astype(np.float32)
                for r in self.raw.node_kernel.transform(list(graphs))]

    def conditions(self, examples):
        return self.descriptor([typed_graph(c.atoms, c.adjacency) for c in examples])

    def encode(self, examples):
        graphs = [typed_graph(c.atoms, c.adjacency) for c in examples]
        if getattr(self, "custom_kernel", None) is not None:
            return [EncodedGraph(q, x, c.atoms, c.adjacency)
                    for c, q, x in zip(examples, self.descriptor(graphs), self.embeddings(graphs))]
        if getattr(self, "_preparing", False) and all(
                c.smiles in self.raw.cache and self.raw.cache[c.smiles][1] is not None for c in examples):
            rows, raw = self.raw.node_rows(examples), self.raw.graph_rows(examples)
        else:
            rows, raw = self.raw.node_kernel.transform_with_graph(graphs)
        return [EncodedGraph(q, self.scaler.transform(r.toarray()).astype(np.float32),
                             c.atoms, c.adjacency) for c, r, q in zip(examples, rows, raw.toarray())]

    def encode_generated(self, graphs, conditions):
        """Re-embed actual molecules for learning under their original request."""
        from nodefield.domains.molecular.mutation import graph_arrays
        if len(graphs) != len(conditions):
            raise ValueError("Generated graphs and conditioning rows must align")
        embeddings = self.embeddings(graphs)
        return [EncodedGraph(np.asarray(q, dtype=np.float32), x, *graph_arrays(g))
                for g, q, x in zip(graphs, conditions, embeddings)]

    def plan(self, q, *, inventory_noise=0., rng=None):
        """Plan exact N/E and optionally sample nearby inferred atom inventories.

        Noise is applied to the fractional count estimate before integer
        projection, not to graph size or the raw requested descriptor. The
        ordinary deterministic planner remains the training/inference default.
        """
        if not np.isfinite(inventory_noise) or inventory_noise<0:
            raise ValueError("Inventory noise must be finite and nonnegative")
        if inventory_noise and rng is None:
            raise ValueError("Supply a seeded random generator for stochastic inventory")
        q = np.atleast_2d(q)
        n, e, _ = exact_graph_counts(q)
        y = self.inventory.predict(q/self.q_scale)[:, :self.n_labels]
        if inventory_noise:
            y = y + rng.normal(0.,inventory_noise,size=y.shape)
        inventory = np.stack([project_integer_counts(v, k) for v,k in zip(y,n)])
        if getattr(self, "custom_kernel", None) is not None:
            return RequestPlan(n, e, inventory, None, q)
        goal = (self.raw.root_projection(q) - n[:,None]*self.scaler.mean_[self.local_dim:]) / self.scaler.scale_[self.local_dim:]
        return RequestPlan(n, e, inventory, goal.astype(np.float32), q)

    def bond_inventory(self, q):
        q = np.atleast_2d(q)
        _, e, _ = exact_graph_counts(q)
        y = self.inventory.predict(q/self.q_scale)[0, self.n_labels:]
        return project_integer_counts(y, e[0])

    def scorer(self, context):
        def feedback(q, n):
            terms = [DirectDescriptorFeedback(q)]
            if self.hybrid_feedback and context.mode != "sum":
                terms.append(context.feedback_term(q))
            return ConditionFeedback(terms)
        return ReembeddingScorer(feedback, descriptor=self.descriptor,
                                 embeddings=self.embeddings if self.hybrid_feedback else None)

    def evaluate(self, q, candidate):
        if candidate is None:
            return dict(valid=False, relative_l2=None, cosine=None, smiles=None)
        graph = candidate.graph
        actual = self.descriptor([graph])[0]
        mol = molecule_from_graph(graph)
        return dict(valid=mol is not None, relative_l2=float(np.linalg.norm(actual-q)/np.linalg.norm(q)),
                    cosine=float(actual@q/(np.linalg.norm(q)*np.linalg.norm(actual))),
                    smiles=None if mol is None else Chem.MolToSmiles(mol, isomericSmiles=False))

