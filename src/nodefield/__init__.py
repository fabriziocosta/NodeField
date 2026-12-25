"""Public, lazily imported NodeField interfaces.

New joint-generation code uses NodeField; older score-field components remain
available for archived studies. Every exported name has one owning module.
"""

from importlib import import_module

_EXPORT_GROUPS = {
    "context.condition_feedback": (
        "CandidateFeedbackBatch",
        "ConditionFeedback",
        "FeedbackTerm",
        "DirectDescriptorFeedback",
        "ScalarErrorFeedback",
        "PredictedConditionFeedback",
    ),
    "context.condition_guided_moves": ("ConditionGuidedMoves",),
    "context.condition_projection": (
        "ConditionProjectionResult",
        "project_set_condition",
    ),
    "context.conditional_candidate_selection": ("rank_conditioned_candidates",),
    "generation.conditional_mixture_proposal": (
        "ConditionalMixtureProposal",
        "NodeMixtureProposal",
    ),
    "generation.mixture_initialized_field": ("MixtureInitializedField",),
    "generation.score_field": ("ConditionalNodeFieldGenerator",),
    "reconstruction.score_field_decoder": ("ConditionalNodeFieldGraphDecoder",),
    "generation.score_field_graph": ("ConditionalNodeFieldGraphGenerator",),
    "context.context_reconstruction": (
        "ContextReconstruction",
        "ContextReconstructionSettings",
        "LinearContextEstimator",
        "load_context_estimator",
    ),
    "context.deepsets_cache": ("CachedDeepSetsInference",),
    "reconstruction.direct_graph_decoder": ("connected_probability_initialization",),
    "reconstruction.feasibility_effort": (
        "feasibility_effort_map",
        "resolve_feasibility_effort",
    ),
    "reconstruction.graph_denoiser": ("ConditionalGraphDenoiser",),
    "reconstruction.graph_reencoding": (
        "reencode_graph",
        "GraphMatrixCodec",
    ),
    "generation.inventory_joint_set": ("InventoryConditionalJointSet",),
    "generation.joint_generation": ("predict_joint_packets",),
    "generation.joint_set": ("ConditionalJointSet",),
    "generation.learned_inventory": ("LearnedLabelInventory",),
    "generation.learned_request": ("LearnedRequestPlanner",),
    "generation.node_set_codebook": ("NodeSetCodebook",),
    "context.node_set_condition": (
        "NodeSetConditionEstimator",
        "PooledReverseEstimator",
        "refine_node_conditions",
    ),
    "generation.node_set_flow": ("ConditionalNodeSetFlow",),
    "context.node_set_support": ("NodeSetSupportEstimator",),
    "representation.abstract_structure_nodes": ("AbstractStructureNodeEncoder",),
    "training.reflection": (
        "ReflectionSettings", "ReflectionResult", "ReflectionRound", "ReflectionExample",
    ),
    "optimization.types": (
        "OptimizationSettings", "OptimizationResult", "OptimizationStep", "GraphObservation",
        "GraphDescription", "SearchSpace",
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
    "reconstruction.pipeline_feedback": (
        "ReembeddingScorer",
        "DenoisingRefiner",
    ),
    "reconstruction.proposal_reconstruction": (
        "ProposalReconstructionHead",
        "refine_embedding_adjacency",
    ),
    "reconstruction.reencoding": (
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
    "reconstruction.reencoding_cache": (
        "IsomorphicEncoderCache",
        "EncoderCacheInfo",
    ),
    "context.reverse_graph_condition": (
        "GraphConditionPredictor",
        "ReverseCompatibilitySupport",
    ),
    "reconstruction.typed_graph_head": ("TypedGraphHead",),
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
