"""Scaffold-held-out molecular corpus construction and data preparation."""
from functools import partial
from pathlib import Path
import csv
import hashlib
import numpy as np
from nodefield.utils.graph_hashing import topology_hash
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
from nodefield.study.runner import Corpus
from .adapter import case_from_mol
from .features import typed_graph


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


def __getattr__(name):
    if name == "MolecularStudy":
        from nodefield.compat.molecular_study import MolecularStudy
        return MolecularStudy
    raise AttributeError(name)
