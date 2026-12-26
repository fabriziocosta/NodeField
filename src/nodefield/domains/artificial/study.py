"""Runtime condition and independent evaluation callbacks for artificial graphs."""
import numpy as np
from .grammar import ArtificialCondition, ArtificialGrammar


def artificial_condition(graph):
    q = graph.graph["training_condition"]
    return np.asarray(q[:graph.graph.get("condition_width", len(q))], dtype=np.float32)


def artificial_measurements(study, q, candidate):
    """Independent grammar evaluation, never a repair or training objective."""
    error = ArtificialGrammar(ArtificialCondition.from_vector(q)).error(
        None if candidate is None else candidate.graph)
    return dict(exact=error.valid, structural_error=error.total, error_vector=list(error.vector))
