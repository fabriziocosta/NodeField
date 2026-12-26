"""Scaffold-held-out molecular data, NSPPK representation and domain adapter."""
from functools import partial
from contextlib import contextmanager
from pathlib import Path
import csv
import hashlib
import numpy as np
from nodefield.utils.graph_hashing import topology_hash
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from nodefield.context.condition_feedback import ConditionFeedback, DirectDescriptorFeedback
from nodefield.reconstruction.pipeline_feedback import ReembeddingScorer
from nodefield.experiments.runner import Corpus, EncodedGraph
from nodefield.pipeline import RequestPlan
from nodefield.representation.nsppk_features import fast_graph_transform
from .adapter import case_from_mol, molecule_from_graph, make_generic_molecular_decoder
from .features import typed_graph, ELEMENTS
from .representation import AdditiveRawFeatures, exact_graph_counts


def project_integer_counts(values, total):
    """Nearest nonnegative integer count vector with a prescribed sum."""
    v = np.asarray(values, dtype=float)
    if total < 0 or not len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid count projection")
    counts = np.zeros(len(v), dtype=int)
    for _ in range(int(total)):
        counts[np.argmax(v - counts)] += 1
    return counts


def _cases(path, count, heldout, seed, min_size, max_size, *, validation=False, validation_fraction=0.):
    seen = set()
    accepted = 0
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(row["smiles"].strip())
                case = case_from_mol(mol, min_size, max_size)
            if case is None or case.smiles in seen:
                continue
            # Some otherwise valid ZINC molecules trigger an RDKit bond-stereo
            # precondition failure during scaffold canonicalization. Exclude
            # these records from both partitions rather than invent a scaffold.
            try:
                with rdBase.BlockLogs():
                    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            except RuntimeError:
                continue
            if not scaffold:
                scaffold = topology_hash(typed_graph(case.atoms, case.adjacency))
            key = hashlib.blake2b(f"{seed}:{scaffold}".encode(), digest_size=8).digest()
            if (int.from_bytes(key, "little") % 5 == 0) != heldout:
                continue
            # Keep the original held-out partition unchanged. Draw validation
            # groups only from the remaining scaffold groups, never by molecule.
            if not heldout and validation_fraction:
                val_key = hashlib.blake2b(f"{seed}:validation:{scaffold}".encode(), digest_size=8).digest()
                is_validation = int.from_bytes(val_key, "little") / 2**64 < validation_fraction
                if is_validation != validation:
                    continue
            seen.add(case.smiles)
            yield case
            accepted += 1
            if accepted == count:
                return
    # The count is a cap, not a quota: exhaustion is normal for narrow size ranges.


def molecular_corpus(path, *, train_count=10000, heldout_count=100, seed=914,
                     min_size=6, max_size=20, streaming=True,
                     validation_count=0, validation_fraction=.15):
    if not 1 <= min_size <= max_size:
        raise ValueError("Require 1 <= min_size <= max_size")
    if min(train_count, heldout_count) < 1:
        raise ValueError("Training and held-out counts must be positive")
    if validation_count < 0 or (validation_count and not 0 < validation_fraction < 1):
        raise ValueError("Invalid validation count or fraction")
    args = dict(path=Path(path).resolve(), seed=seed, min_size=min_size, max_size=max_size)
    fraction = validation_fraction if validation_count else 0.
    train = partial(_cases, count=train_count, heldout=False, validation_fraction=fraction, **args)
    heldout = partial(_cases, count=heldout_count, heldout=True, **args)
    validation = (partial(_cases, count=validation_count, heldout=False,
                          validation=True, validation_fraction=fraction, **args)
                  if validation_count else None)
    provenance = dict(domain="molecular", path=str(args["path"]),
                      split="scaffold-disjoint; unlabeled connectivity hash for acyclic molecules",
                      seed=seed, train_count=train_count, heldout_count=heldout_count,
                      requested_train_count=train_count, requested_heldout_count=heldout_count,
                      validation_count=validation_count, requested_validation_count=validation_count,
                      validation_fraction=fraction,
                      min_size=min_size, max_size=max_size, streaming=streaming)
    if not streaming:
        training_cases, heldout_cases = list(train()), list(heldout())
        if len(training_cases) < 2:
            raise ValueError("Fewer than two eligible training molecules; widen the size range")
        if not heldout_cases:
            raise ValueError("No eligible held-out molecules; widen the size range")
        provenance.update(train_count=len(training_cases), heldout_count=len(heldout_cases))
        train = partial(iter, training_cases)
        heldout = partial(iter, heldout_cases)
        if validation is not None:
            validation_cases = list(validation())
            if not validation_cases:
                raise ValueError("No eligible validation molecules; widen the size range or adjust validation_fraction")
            provenance["validation_count"] = len(validation_cases)
            validation = partial(iter, validation_cases)
    return Corpus(train, heldout, provenance, validation)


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
        from .optimization import MolecularOptimizationSpace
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
        from .features import GRAPH_KERNEL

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
        from .feasibility import fit_molecular_feasibility
        self.feasibility_estimator = fit_molecular_feasibility(
            examples, workers=self.workers, batch_size=batch_size, verbose=verbose)
        return self.feasibility_estimator

    def feasibility_is_current(self, estimator):
        from .feasibility import PATH_LEVEL
        return PATH_LEVEL in estimator.estimator_names

    def ensure_feasibility(self, run, provenance, *, workers=None, verbose=0):
        """Load the saved filter or fit it on the original training split."""
        from .feasibility import load_or_fit_feasibility
        return load_or_fit_feasibility(self, run, provenance,
                                       workers=self.workers if workers is None else workers,
                                       verbose=verbose)

    def make_deduplicator(self):
        """Fresh exact typed-graph duplicate index; no chemistry validation."""
        from .feasibility import make_molecular_deduplicator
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
        from .mutation import graph_arrays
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


def prepare_zinc(csv_path, output_dir, *, maximum_size=20, max_rows=None):
    """Write size-filtered CSVs and return the actual size distribution."""
    import pandas as pd
    path = Path(csv_path)
    output = Path(output_dir)
    frame = pd.read_csv(path, nrows=max_rows)
    choices = ("smiles", "SMILES", "canonical_smiles", "mol", "molecule")
    column = next((c for c in choices if c in frame), None)
    if column is None:
        raise ValueError(f"Missing SMILES column in {path.name}")
    def node_count(smiles):
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(str(smiles))
        return -1 if mol is None else mol.GetNumAtoms()
    frame["graph_node_count"] = frame[column].map(node_count)
    valid = frame[frame.graph_node_count >= 0]
    subsets = {"max": valid[valid.graph_node_count <= maximum_size],
               "exact": valid[valid.graph_node_count == maximum_size]}
    output.mkdir(parents=True, exist_ok=True)
    for name, subset in subsets.items():
        target = output / f"{path.stem}-{name}-nodes-{maximum_size}.csv"
        subset.to_csv(target, index=False)
        print(f"{len(subset):,} rows → {target}")
    print(f"{len(valid):,} valid / {len(frame):,} input rows")
    return valid.graph_node_count.value_counts().sort_index().rename("rows").to_frame()



def heldout_molecules(provenance, *, pool_size=None, csv_path=None):
    """Recover the eligible held-out pool described in a model manifest."""
    if provenance.get("domain") != "molecular":
        raise ValueError("Expected a molecular experiment manifest")
    pool_size = provenance["heldout_count"] if pool_size is None else pool_size
    if pool_size < 1:
        raise ValueError("Reference pool must be positive")
    path = provenance["path"] if csv_path is None else csv_path
    return list(_cases(path, pool_size, True, provenance["seed"],
                       provenance["min_size"], provenance["max_size"]))


def sample_heldout_reference(provenance, *, seed=None, pool_size=None, csv_path=None):
    """Choose uniformly from the saved model's eligible held-out pool."""
    pool = heldout_molecules(provenance, pool_size=pool_size, csv_path=csv_path)
    if not pool:
        raise ValueError("No eligible held-out reference molecules in the selected size range")
    rng = np.random.default_rng(seed)
    return pool[int(rng.integers(len(pool)))]


def generate_from_reference(fit, reference, *, samples=4, seed=None):
    """Embed the reference once; every generated graph sees exactly that vector."""
    if samples < 1:
        raise ValueError("Request at least one generated molecule")
    q = fit.domain.conditions([reference])
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 2**31 - 1))
    metrics, candidates = fit.evaluate_conditions(np.repeat(q, samples, axis=0), seed=seed)
    return q[0], reference_metrics(reference, metrics, seed), candidates


def reference_metrics(reference, metrics, seed):
    metrics["reference_smiles"] = reference.smiles
    metrics["reference_nodes"] = len(reference.atoms)
    metrics["seed"] = int(seed)
    for row in metrics["rows"]:
        row["exact_smiles"] = row["valid"] and row["smiles"] == reference.smiles
    return metrics
