"""Runtime condition and independent evaluation callbacks for artificial graphs."""
import numpy as np
from .grammar import ArtificialCondition, ArtificialGrammar
from .component_quality import (observe_artificial_components, graded_artificial_error,
                                component_quality_against_request, ArtificialParameterQualityCondition)


def artificial_condition(graph):
    q = graph.graph["training_condition"]
    return np.asarray(q[:graph.graph.get("condition_width", len(q))], dtype=np.float32)


def artificial_measurements(study, q, candidate):
    """Independent grammar evaluation, never a repair or training objective."""
    q = np.asarray(q)
    graph = None if candidate is None else candidate.graph
    provider = getattr(study,"condition_provider",None)
    per_parameter = isinstance(provider,ArtificialParameterQualityCondition)
    augmented = per_parameter or len(q) in (7, 8)
    base = q[:provider.parameter_width] if per_parameter else q[:-3] if augmented else q
    if augmented:
        if per_parameter:
            observed = provider.transform([graph])[0]
            discrepancy = provider.error(q[None],[graph])[0]
        else:
            observed = observe_artificial_components(graph).vector(len(base))
            discrepancy = graded_artificial_error(q[None],[graph])[0]
        quality = dict(observed_condition=observed.tolist(),quality_error=float(discrepancy))
        if not np.equal(base, np.rint(base)).all():
            return dict(exact=False, structural_error=quality["quality_error"], **quality)
        quality["component_quality"] = component_quality_against_request(graph, base).tolist()
    else:
        quality = {}
    error = ArtificialGrammar(ArtificialCondition.from_vector(base)).error(graph)
    return dict(exact=error.valid, structural_error=error.total, error_vector=list(error.vector), **quality)

def artificial_condition_error(conditions, graphs):
    """Independent lower-is-better experimental score of realized grammar.

    No metadata, reference graphs, or learned readout is used.
    """
    conditions = np.asarray(conditions)
    if conditions.ndim == 2 and conditions.shape[1] in (7, 8):
        return graded_artificial_error(conditions, graphs)
    return np.asarray([
        ArtificialGrammar(ArtificialCondition.from_vector(q)).error(g).total
        for q, g in zip(conditions, graphs, strict=True)
    ], dtype=float)
