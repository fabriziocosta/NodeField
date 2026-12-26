"""Public, lazily imported NodeField interfaces.

The maintained graph generator is the joint NodeField pipeline.
Every exported name has one owning module.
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
    "context.context_reconstruction": (
        "ContextReconstruction",
        "ContextReconstructionSettings",
        "LinearContextEstimator",
        "load_context_estimator",
    ),
    "context.deepsets_cache": ("CachedDeepSetsInference",),
    "reconstruction.typed_reconstruction": ("GenericTypedDecoder",),
    "study.graph_study": ("GraphStudy", "NSPPKCondition", "MetadataCondition"),
    "representation.graph_support": ("FeasibilityDecomposition",),
    "reconstruction.direct_graph_decoder": ("connected_probability_initialization",),
    "reconstruction.graph_denoiser": ("ConditionalGraphDenoiser",),
    "reconstruction.graph_reencoding": (
        "reencode_graph",
        "GraphMatrixCodec",
    ),
    "generation.joint_generation": ("predict_joint_packets",),
    "generation.joint_set": ("ConditionalJointSet",),
    "generation.learned_inventory": ("LearnedLabelInventory",),
    "generation.learned_request": ("LearnedRequestPlanner",),
    "context.node_set_condition": (
        "NodeSetConditionEstimator",
        "PooledReverseEstimator",
        "refine_node_conditions",
    ),
    "representation.abstract_structure_nodes": ("AbstractStructureNodeEncoder",),
    "representation.structural_feasibility": ("StructuralFeasibilityEstimator",),
    "training.condition_exploration": ("ConditionHypothesis", "sample_nearby_interpolations", "ConditionDisplacement", "sample_neighbor_displacements"),
    "training.feasibility_exploration": ("FeasibilityGuidance",),
    "training.feasibility_learning": ("FeasibilityLearningSettings",),
    "training.experimental_learning": (
        "ExperimentalLearningSettings", "ExperimentalLearningResult", "ExperimentalRound", "ExperimentalExample",
    ),
    "optimization.types": (
        "OptimizationSettings", "OptimizationResult", "OptimizationStep", "GraphObservation",
        "GraphDescription", "SearchSpace",
    ),
    "pipeline": ("NodeField",),
    "settings": ("PipelineSettings", "TrainingSettings", "GenerationSettings"),
    "contracts": ("RequestPlan", "EncodedBatch", "NodeProposal", "GraphCandidate"),
    "reconstruction.pipeline_feedback": (
        "ReembeddingScorer",
        "DenoisingRefiner",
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
# The discoverable high-level API; advanced classes live in their owning
# modules. Explicit legacy imports remain resolvable for compatibility.
__all__ = [
    "NodeField", "GraphStudy", "NSPPKCondition", "MetadataCondition",
    "FeasibilityDecomposition", "AbstractStructureNodeEncoder",
    "PipelineSettings", "TrainingSettings", "GenerationSettings",
    "ContextReconstructionSettings", "ContextReconstruction",
    "ExperimentalLearningSettings", "FeasibilityLearningSettings",
    "OptimizationSettings", "OptimizationResult",
    "ConditionalJointSet", "TypedGraphHead", "GenericTypedDecoder",
    "LearnedRequestPlanner", "StructuralFeasibilityEstimator",
    "RequestPlan", "EncodedBatch", "NodeProposal", "GraphCandidate",
    "GraphReencoder",
]


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
