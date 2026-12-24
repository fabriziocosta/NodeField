"""Public, lazily imported NodeField interfaces.

New joint-generation code uses NodeField; older score-field components remain
available for archived studies. Every exported name has one owning module.
"""
from importlib import import_module

_EXPORT_GROUPS = {
    "condition_feedback": (
        "CandidateFeedbackBatch",
        "ConditionFeedback",
        "FeedbackTerm",
        "DirectDescriptorFeedback",
        "ScalarErrorFeedback",
        "PredictedConditionFeedback",
    ),
    "condition_guided_moves": (
        "ConditionGuidedMoves",
    ),
    "condition_projection": (
        "ConditionProjectionResult",
        "project_set_condition",
    ),
    "conditional_candidate_selection": (
        "rank_conditioned_candidates",
    ),
    "conditional_mixture_proposal": (
        "ConditionalMixtureProposal",
        "NodeMixtureProposal",
    ),
    "conditional_node_field_generator": (
        "ConditionalNodeFieldGenerator",
    ),
    "conditional_node_field_graph_decoder": (
        "ConditionalNodeFieldGraphDecoder",
    ),
    "conditional_node_field_graph_generator": (
        "ConditionalNodeFieldGraphGenerator",
    ),
    "context_reconstruction": (
        "ContextReconstruction",
        "ContextReconstructionSettings",
        "LinearContextEstimator",
        "load_context_estimator",
    ),
    "deepsets_cache": (
        "CachedDeepSetsInference",
    ),
    "direct_graph_decoder": (
        "connected_probability_initialization",
    ),
    "feasibility_effort": (
        "feasibility_effort_map",
        "resolve_feasibility_effort",
    ),
    "graph_denoiser": (
        "ConditionalGraphDenoiser",
    ),
    "graph_reencoding": (
        "reencode_graph",
        "GraphMatrixCodec",
    ),
    "inventory_joint_set": (
        "InventoryConditionalJointSet",
    ),
    "joint_generation": (
        "predict_joint_packets",
    ),
    "joint_set": (
        "ConditionalJointSet",
    ),
    "learned_inventory": (
        "LearnedLabelInventory",
    ),
    "node_set_codebook": (
        "NodeSetCodebook",
    ),
    "node_set_condition": (
        "NodeSetConditionEstimator",
        "PooledReverseEstimator",
        "refine_node_conditions",
    ),
    "node_set_flow": (
        "ConditionalNodeSetFlow",
    ),
    "node_set_support": (
        "NodeSetSupportEstimator",
    ),
    "pipeline": (
        "NodeField",
        "PipelineSettings",
        "TrainingSettings",
        "GenerationSettings",
        "RequestPlan",
        "EncodedBatch",
        "NodeProposal",
        "GraphCandidate",
    ),
    "pipeline_feedback": (
        "ReembeddingScorer",
        "DenoisingRefiner",
    ),
    "proposal_reconstruction": (
        "ProposalReconstructionHead",
        "refine_embedding_adjacency",
    ),
    "recurrent_diagnostics": (
        "RecurrentNodeFieldState",
        "RecurrentNodeFieldTrajectory",
    ),
    "recurrent_interventions": (
        "RecurrentIntervention",
    ),
    "reencoding": (
        "reencode_adjacency",
        "GraphReencoder",
        "GraphConstraints",
        "RewireMoves",
        "SearchConfig",
        "EmbeddingObjective",
        "FunctionalObjective",
        "ObjectiveEvaluation",
        "ScoredState",
        "EdgeMove",
        "MoveContext",
        "ReencodingResult",
        "ReencodingStats",
        "ReencodingTrace",
    ),
    "reencoding_cache": (
        "IsomorphicEncoderCache",
        "EncoderCacheInfo",
    ),
    "reverse_graph_condition": (
        "GraphConditionPredictor",
        "ReverseCompatibilitySupport",
    ),
    "typed_graph_head": (
        "TypedGraphHead",
    ),
}
_EXPORTS = {name: module for module, names in _EXPORT_GROUPS.items() for name in names}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
