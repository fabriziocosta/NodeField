"""Train-only component swaps using the molecular scaffold partition."""
import hashlib
from nodefield import augment_graphs
from nodefield.domains.molecular.adapter import molecule_from_graph
from nodefield.domains.molecular.study import molecular_graph
from nodefield.utils.graph_hashing import topology_hash

def component_decomposition():
    """The existing AbstractGraph molecular generative example's decomposition."""
    from abstractgraph.operators import add, compose, cycle, intersection_edges, name, tree
    return compose(intersection_edges(),add(compose(name("cycle"),cycle()),compose(name("tree"),tree())))


class TrainingScaffoldGate:
    """The original split rule, applied without consulting held-out examples."""

    def __init__(self, provenance):
        self.seed=provenance["seed"]
        self.validation_fraction=provenance["validation_fraction"]
        self.unmeasurable=0
        self.heldout_partition=0
        self.validation_partition=0

    def __call__(self, graph):
        from rdkit import rdBase
        from rdkit.Chem.Scaffolds import MurckoScaffold
        # This is ONLY split assignment, not a chemistry repair rule. If an
        # independent scaffold cannot be measured, disjointness is unproven.
        mol=molecule_from_graph(graph)
        if mol is None:
            self.unmeasurable+=1
            return False
        try:
            with rdBase.BlockLogs():
                scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except RuntimeError:
            self.unmeasurable+=1
            return False
        if not scaffold:
            scaffold=topology_hash(graph)
        key=hashlib.blake2b(f"{self.seed}:{scaffold}".encode(),digest_size=8).digest()
        if int.from_bytes(key,"little")%5==0:
            self.heldout_partition+=1
            return False
        val_key=hashlib.blake2b(f"{self.seed}:validation:{scaffold}".encode(),digest_size=8).digest()
        if int.from_bytes(val_key,"little")/2**64<self.validation_fraction:
            self.validation_partition+=1
            return False
        return True



def augment_molecular_training(model, corpus, *, settings, decomposition_function, verbose=0):
    """Return additional graph examples with observed conditions, never donor labels."""
    if settings.augmentation_factor == 0:
        return []
    if not model.domain_adapter.condition_provider.observed:
        raise ValueError("Molecular augmentation requires an observed conditioning provider")
    original = list(corpus.train())
    model.fit_feasibility(original, verbose=verbose)
    gate = TrainingScaffoldGate(corpus.provenance)
    result = augment_graphs(
        [molecular_graph(case) for case in original],
        decomposition_function=decomposition_function,
        condition_provider=model.domain_adapter.condition_provider,
        feasibility_estimator=model.feasibility_estimator,
        settings=settings,
        partition_accepts=gate,
        verbose=verbose,
    )
    # The batch encoder independently re-measures these actual graphs with
    # the fitted training-only condition provider. No inherited descriptors.
    stats = {k: v for k, v in vars(result).items() if k not in {"graphs", "conditions"}}
    stats.update(accepted=result.accepted, achieved_factor=result.achieved_factor,
                 split_rejections=vars(gate))
    corpus.provenance.update(augmentation=stats, augmentation_factor=settings.augmentation_factor)
    if verbose:
        print(f"Augmentation: {result.accepted:,}/{result.requested:,} additional graphs "
              f"(achieved factor {result.achieved_factor:.2f}); "
              f"real corpus retained: {result.real_count:,}")
    return result.graphs
